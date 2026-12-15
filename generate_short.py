import asyncio
import base64
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import quote
from dotenv import load_dotenv
import edge_tts
from google import genai
from google.genai import types
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from moviepy import (
    AudioFileClip,
    CompositeVideoClip,
    ImageClip,
    TextClip,
    concatenate_videoclips,
)
from pydantic import BaseModel, Field
import requests

load_dotenv(override=True)

STYLE_ANCHOR = (
    "Dark medieval fantasy digital oil painting, Westeros chronicle concept art, "
    "sharp detailed facial features, symmetrical eyes, realistic human proportions, "
    "dramatic chiaroscuro lighting, moody storm clouds, ember accents, "
    "vertical 9:16 portrait framing, centered single focal subject"
)
VOICE_NAME = "en-US-AndrewNeural"
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]

PRONUNCIATION_MAP: dict[str, str] = {
    "westeros": "Westerohs",
    "essos": "Essohs",
    "valyria": "Vuh-leeria",
    "valyrian": "Vuh-leerian",
    "valyrians": "Vuh-leerians",
    "targaryen": "Tar-gair-ee-un",
    "targaryens": "Tar-gair-ee-uns",
    "aegon": "Ay-gon",
    "balerion": "Buh-lair-ee-on",
    "harrenhal": "Hair-en-hall",
    "vhagar": "Vay-gar",
    "meraxes": "Muh-rax-eez",
    "rhaenyra": "Ruh-neer-uh",
    "daemon": "Day-mon",
    "aemond": "Ay-mond",
    "jaehaerys": "Juh-hair-iss",
    "visenya": "Vih-sen-yuh",
    "rhaenys": "Ray-neece",
    "dracarys": "Druh-kair-iss",
    "baratheon": "Buh-rath-ee-on",
    "lannister": "Lan-iss-ter",
    "daenerys": "Duh-nair-iss",
    "velaryon": "Vuh-lair-ee-on",
    "corlys": "Kor-liss",
    "lucerys": "Loo-sair-iss",
    "jacaerys": "Juh-kair-iss",
    "meleys": "Muh-lays",
    "caraxes": "Kuh-rax-eez",
    "syrax": "Sigh-rax",
}


class TopicBatch(BaseModel):
    topics: list[str] = Field(
        description="10 distinct, intriguing A Song of Ice and Fire / Fire & Blood vs TV show lore topics"
    )


class CharacterEntry(BaseModel):
    name: str = Field(
        description="Lowercase full character, dragon, or castle name, e.g. 'aegon targaryen'"
    )
    appearance: str = Field(
        description="Concise positive physical appearance description (no negative phrases)"
    )


class SceneBeat(BaseModel):
    narration: str = Field(
        description="1-2 calm spoken sentences (~15-22 words) for this beat"
    )
    image_prompt: str = Field(
        description=(
            "Close-up portrait or single-subject scene description (one face/bust portrait, "
            "one dragon, or one fortress) using full character names, without style boilerplate or negative words"
        )
    )
    new_characters: list[CharacterEntry] = Field(
        default_factory=list,
        description="Optional newly introduced recurring ASOIAF character, dragon, or place",
    )


class ShortScript(BaseModel):
    title: str = Field(description="Punchy Shorts title under 85 chars")
    description: str = Field(description="Short description with #Shorts and canon notes")
    tags: list[str] = Field(description="6-10 concise tags")
    beats: list[SceneBeat] = Field(description="6-7 beats totaling ~130-155 spoken words")


SYSTEM_PROMPT = """
You write scripts for 'Throne Chronicles', a YouTube Shorts channel covering
George R.R. Martin's A Song of Ice and Fire / Fire & Blood books and how they
compare to Game of Thrones and House of the Dragon.
- Hook the viewer calmly in beat 1.
- Keep total narration around 130-155 words across 6-7 beats (~45-55 seconds at a calm pace).
- Clearly distinguish book canon from TV adaptation changes when relevant.
- In image_prompt, frame human characters as dramatic close-up head-and-shoulders portraits
  (or dramatic rear silhouettes) so facial details render crisply; never place tiny distant faces
  in wide crowd shots.
- Keep each shot focused on ONE clear subject (one character, one dragon, or one fortress)
  using full names (e.g., 'Aegon Targaryen', 'Balerion', 'Harrenhal').
- Never use plural words like 'heads', 'dragons', or 'wings' when describing a dragon, and never use
  words like 'no', 'without', 'extra', or 'cross' in image_prompt or new_characters.
- Return strictly valid JSON matching the schema.
"""


def _resolve_caption_font() -> str | None:
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\calibrib.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return None


def _strip_code_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2:
            cleaned = "\n".join(lines[1:])
        if cleaned.endswith("```"):
            cleaned = cleaned.rsplit("```", 1)[0]
    return cleaned.strip()


def _apply_tts_pronunciation(text: str) -> str:
    def _replace(match: re.Match) -> str:
        word = match.group(0)
        return PRONUNCIATION_MAP.get(word.lower(), word)

    pattern = r"\b(" + "|".join(re.escape(k) for k in PRONUNCIATION_MAP) + r")\b"
    return re.sub(pattern, _replace, text, flags=re.IGNORECASE)


async def refill_topic_queue(
    topics_path: Path = Path("topics.json"),
    batch_size: int = 10,
    retries: int = 4,
) -> list[str]:
    """Automatically generates new ASOIAF lore topics when queue is empty, avoiding posted topics."""
    data = {"queue": [], "posted": []}
    if topics_path.exists():
        data = json.loads(topics_path.read_text(encoding="utf-8"))

    posted: list[str] = data.get("posted", [])
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing; cannot auto-refill topics.json.")

    already_covered = "\n".join(f"- {t}" for t in posted[-150:]) or "- none yet"
    schema_json = json.dumps(TopicBatch.model_json_schema(), indent=2)
    prompt = (
        f"Generate {batch_size} fresh, high-retention YouTube Shorts lore topic titles for 'Throne Chronicles', "
        "covering George R.R. Martin's A Song of Ice and Fire, Fire & Blood, and A Knight of the Seven Kingdoms "
        "(including book-vs-TV-show differences, dragon lore, Targaryen history, Stark/Lannister secrets, and prophecies).\n"
        "Format each title cleanly like:\n"
        "- 'Why Maegor the Cruel Built the Red Keep's Secret Tunnels'\n"
        "- 'Blood and Cheese: Book vs. House of the Dragon Differences'\n\n"
        f"Do NOT repeat or closely duplicate any of these already-posted topics:\n{already_covered}\n\n"
        f"Return ONLY valid JSON matching this schema:\n{schema_json}"
    )

    client = genai.Client(api_key=api_key)
    models_to_try = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
    posted_lower = {t.strip().lower() for t in posted}

    for attempt in range(1, retries + 1):
        model_name = models_to_try[(attempt - 1) % len(models_to_try)]
        try:
            print(f"Queue empty — generating {batch_size} new lore topics with {model_name}...")
            cfg = types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=TopicBatch,
            )
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    client.models.generate_content,
                    model=model_name,
                    contents=prompt,
                    config=cfg,
                ),
                timeout=60.0,
            )
            raw = _strip_code_fences(response.text or "")
            batch = TopicBatch.model_validate_json(raw)
            new_topics = [
                t.strip()
                for t in batch.topics
                if t.strip() and t.strip().lower() not in posted_lower
            ]
            if new_topics:
                data["queue"] = new_topics
                data["posted"] = posted
                topics_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
                print(f"Added {len(new_topics)} new topics to {topics_path}.")
                return new_topics
        except Exception as exc:
            print(f"Topic generation attempt {attempt}/{retries} failed: {exc}")
            if attempt < retries:
                await asyncio.sleep(3 * attempt)

    raise RuntimeError("Failed to auto-refill topics.json after multiple attempts.")


def load_character_bible(path: Path = Path("characters.json")) -> dict[str, str]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_character_bible(bible: dict[str, str], path: Path = Path("characters.json")) -> None:
    path.write_text(json.dumps(bible, indent=2), encoding="utf-8")


def _clean_positive_phrase(text: str) -> str:
    cleaned = re.sub(
        r"\b(no|without|never)\s+[a-z0-9\-]+(?:\s+[a-z0-9\-]+){0,2}",
        "",
        text,
        flags=re.I,
    )
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.")
    return cleaned


def inject_character_consistency(scene_prompt: str, bible: dict[str, str]) -> str:
    base_scene = _clean_positive_phrase(scene_prompt)
    matched_traits: list[str] = []
    lowered = base_scene.lower()

    for name, visual_desc in bible.items():
        first_token = name.split()[0]
        if re.search(rf"\b{re.escape(name)}\b", lowered) or (
            len(first_token) >= 5 and re.search(rf"\b{re.escape(first_token)}\b", lowered)
        ):
            clean_desc = _clean_positive_phrase(visual_desc)
            if clean_desc:
                matched_traits.append(clean_desc)

    if not matched_traits:
        return f"{base_scene}. {STYLE_ANCHOR}"

    traits_str = "; ".join(matched_traits[:2])
    return f"{base_scene}. {traits_str}. {STYLE_ANCHOR}"


def _fallback_script(topic: str) -> ShortScript:
    return ShortScript(
        title=f"{topic[:72]} #Shorts",
        description=(
            f"Book vs. show lore breakdown for {topic} in George R.R. Martin's "
            "A Song of Ice and Fire and Fire & Blood. #Shorts #GameOfThrones #HouseOfTheDragon"
        ),
        tags=[
            "Game of Thrones",
            "House of the Dragon",
            "Fire and Blood",
            "Aegon Targaryen",
            "Balerion",
            "Harrenhal",
            "Westeros Lore",
            "Shorts",
        ],
        beats=[
            SceneBeat(
                narration=(
                    "When Aegon Targaryen landed in Westeros, King Harren laughed "
                    "from inside Harrenhal's towering stone walls."
                ),
                image_prompt="Close-up portrait of Aegon Targaryen looking over dark storm clouds",
                new_characters=[
                    CharacterEntry(
                        name="aegon targaryen",
                        appearance="tall warrior with silver-gold hair, violet eyes, black scale armor, dark crimson cloak",
                    )
                ],
            ),
            SceneBeat(
                narration=(
                    "Harren believed no army could breach the largest fortress "
                    "ever built beside the God's Eye."
                ),
                image_prompt="Harrenhal massive dark stone fortress beside a misty lake under storm clouds",
                new_characters=[
                    CharacterEntry(
                        name="harrenhal",
                        appearance="colossal dark stone castle with tall towers beside a misty lake",
                    )
                ],
            ),
            SceneBeat(
                narration=(
                    "He forgot that Aegon rode Balerion the Black Dread, "
                    "whose shadow swallowed the sun."
                ),
                image_prompt="Balerion flying high through dark storm clouds above a lake",
                new_characters=[
                    CharacterEntry(
                        name="balerion",
                        appearance="solitary ancient black dragon with dark scales, wide wing, glowing ember eye",
                    )
                ],
            ),
            SceneBeat(
                narration=(
                    "Instead of storming the gates, dragonflame turned Harrenhal's "
                    "thick stone into molten ruin overnight."
                ),
                image_prompt="Balerion breathing dark pitch-black flame with glowing crimson-ember edges",
            ),
            SceneBeat(
                narration=(
                    "In the books, House Hoare's entire line ended in that "
                    "single night of fire, sealing the riverlands."
                ),
                image_prompt="charred blackened stone towers of Harrenhal smoking at dusk",
            ),
            SceneBeat(
                narration=(
                    "Unlike quick screen cuts, Fire & Blood lingers on the charred "
                    "ruins that still haunt Westeros generations later."
                ),
                image_prompt="ruined stone battlements of Harrenhal in twilight mist",
            ),
        ],
    )


async def make_script(
    topic: str,
    bible: dict[str, str],
    cache_path: Path | None = None,
    retries: int = 6,
) -> ShortScript:
    if cache_path and cache_path.exists():
        try:
            cached = ShortScript.model_validate_json(cache_path.read_text(encoding="utf-8"))
            if (
                topic.lower() in cached.title.lower()
                or topic.lower() in cached.description.lower()
            ):
                print(f"Reusing cached script from {cache_path}")
                return cached
        except Exception:
            pass

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Set it in .env or your environment variables."
        )

    known_names = ", ".join(sorted(bible.keys())) if bible else "none yet"
    schema_json = json.dumps(ShortScript.model_json_schema(), indent=2)
    prompt = (
        f"Topic: {topic}\n"
        f"Already-registered characters/places in characters.json: {known_names}\n"
        "Create a calm, engaging YouTube Short lore script following all instructions.\n"
        f"Return ONLY valid JSON matching this schema:\n{schema_json}"
    )

    client = genai.Client(api_key=api_key)
    models_to_try = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
    last_err: Exception | None = None

    for attempt in range(1, retries + 1):
        model_name = models_to_try[(attempt - 1) % len(models_to_try)]
        use_schema = attempt <= 2
        try:
            print(
                f"Calling {model_name} (attempt {attempt}/{retries}, "
                f"strict_schema={use_schema})..."
            )
            cfg = types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                **({"response_schema": ShortScript} if use_schema else {}),
            )
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    client.models.generate_content,
                    model=model_name,
                    contents=prompt,
                    config=cfg,
                ),
                timeout=90.0,
            )
            raw = _strip_code_fences(response.text or "")
            if not raw:
                raise RuntimeError("Empty response text returned by Gemini.")
            return ShortScript.model_validate_json(raw)
        except Exception as exc:
            last_err = exc
            err_msg = str(exc).strip() or type(exc).__name__
            print(f"{model_name} failed or timed out: {err_msg}")
            if attempt < retries:
                wait_sec = min(4 * attempt, 15)
                print(f"Waiting {wait_sec}s before next attempt...")
                await asyncio.sleep(wait_sec)

    print(f"All Gemini attempts failed ({last_err}); using fallback script for '{topic}'.")
    return _fallback_script(topic)


def _fetch_hf_image(prompt_str: str, out_path: Path, hf_token: str, retries: int = 3) -> Path:
    hf_base = "https://" + "router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell"
    headers = {
        "Authorization": f"Bearer {hf_token}",
        "Content-Type": "application/json",
    }
    payload = {
        "inputs": prompt_str,
        "parameters": {
            "width": 768,
            "height": 1344,
            "num_inference_steps": 4,
        },
    }
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(hf_base, headers=headers, json=payload, timeout=120)
            if resp.status_code == 503:
                time.sleep(8 * attempt)
                continue
            if not resp.ok:
                raise RuntimeError(f"HF HTTP {resp.status_code}: {resp.text[:250]}")
            if len(resp.content) < 5000:
                raise ValueError("Hugging Face returned an unexpectedly small payload.")
            out_path.write_bytes(resp.content)
            return out_path
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(3 * attempt)
    raise RuntimeError(f"Hugging Face image fetch failed after {retries} attempts: {last_err}")


def _fetch_pollinations_image(prompt_str: str, out_path: Path, retries: int = 5) -> Path:
    encoded = quote(prompt_str, safe="")
    pollinations_base = "https://" + "image.pollinations.ai/prompt/"
    poll_key = os.environ.get("POLLINATIONS_API_KEY", "").strip()
    key_param = f"&key={poll_key}" if poll_key else ""
    url = f"{pollinations_base}{encoded}?width=768&height=1344&model=flux&nologo=true{key_param}"
    headers = {"Authorization": f"Bearer {poll_key}"} if poll_key else {}
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers=headers, timeout=45)
            if resp.status_code == 402 or "FREE_LIMIT" in resp.text:
                match = re.search(r"Retry after (\d+)s", resp.text)
                wait_sec = (int(match.group(1)) + 3) if match else 47
                print(f"Pollinations rate limit — waiting {wait_sec}s...")
                time.sleep(wait_sec)
                continue
            if not resp.ok:
                raise RuntimeError(f"Pollinations HTTP {resp.status_code}: {resp.text[:200]}")
            if len(resp.content) < 5000:
                raise ValueError("Pollinations returned an unexpectedly small payload.")
            out_path.write_bytes(resp.content)
            return out_path
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(3 * attempt)
    raise RuntimeError(f"Pollinations fallback failed after {retries} attempts: {last_err}")


def fetch_beat_image(
    scene_prompt: str,
    out_path: Path,
    bible: dict[str, str],
    retries: int = 2,
    force_regen: bool = False,
) -> Path:
    if not force_regen and out_path.exists() and out_path.stat().st_size > 0:
        print(f"Reusing existing image {out_path}")
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_str = inject_character_consistency(scene_prompt, bible)
    account_id = os.environ.get("CF_ACCOUNT_ID", "").strip()
    api_token = os.environ.get("CF_API_TOKEN", "").strip()

    if account_id and api_token:
        base_url = "https://" + "api.cloudflare.com/client/v4/accounts"
        model_path = "ai/run/@cf/black-forest-labs/flux-1-schnell"
        url = f"{base_url}/{account_id}/{model_path}"
        headers = {
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        }
        payload = {"prompt": prompt_str, "steps": 4}

        for attempt in range(1, retries + 1):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=45)
                if resp.status_code == 429 or "4006" in resp.text:
                    print("Cloudflare daily neuron quota reached — switching to Pollinations...")
                    return _fetch_pollinations_image(prompt_str, out_path, retries=5)
                if not resp.ok:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                data = resp.json()
                b64_img = data.get("result", {}).get("image")
                if not b64_img:
                    raise ValueError(f"Unexpected Cloudflare AI response: {data}")
                out_path.write_bytes(base64.b64decode(b64_img))
                return out_path
            except Exception as exc:
                if "429" in str(exc) or "4006" in str(exc):
                    print("Cloudflare daily neuron quota reached — switching to Pollinations...")
                    return _fetch_pollinations_image(prompt_str, out_path, retries=5)
                if attempt < retries:
                    time.sleep(2 * attempt)

    return _fetch_pollinations_image(prompt_str, out_path, retries=5)
    if not force_regen and out_path.exists() and out_path.stat().st_size > 0:
        print(f"Reusing existing image {out_path}")
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_str = inject_character_consistency(scene_prompt, bible)
    account_id = os.environ.get("CF_ACCOUNT_ID", "").strip()
    api_token = os.environ.get("CF_API_TOKEN", "").strip()
    hf_token = os.environ.get("HF_TOKEN", "").strip()

    if account_id and api_token:
        base_url = "https://" + "api.cloudflare.com/client/v4/accounts"
        model_path = "ai/run/@cf/black-forest-labs/flux-1-schnell"
        url = f"{base_url}/{account_id}/{model_path}"
        headers = {
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        }
        payload = {"prompt": prompt_str, "steps": 4}

        for attempt in range(1, retries + 1):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=120)
                if resp.status_code == 429 or "4006" in resp.text:
                    print("Cloudflare daily neuron quota reached — switching to fallback...")
                    break
                if not resp.ok:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                data = resp.json()
                b64_img = data.get("result", {}).get("image")
                if not b64_img:
                    raise ValueError(f"Unexpected Cloudflare AI response: {data}")
                out_path.write_bytes(base64.b64decode(b64_img))
                return out_path
            except Exception as exc:
                if "429" in str(exc) or "4006" in str(exc):
                    print("Cloudflare daily neuron quota reached — switching to fallback...")
                    break
                if attempt < retries:
                    time.sleep(2 * attempt)

    if hf_token:
        try:
            print("Generating watermark-free image via Hugging Face FLUX.1-schnell...")
            return _fetch_hf_image(prompt_str, out_path, hf_token=hf_token, retries=retries)
        except Exception as exc:
            print(f"Hugging Face fallback failed ({exc}); trying Pollinations...")

    return _fetch_pollinations_image(prompt_str, out_path, retries=5)


async def make_audio_with_word_timings(
    text: str,
    mp3_path: Path,
    voice: str = VOICE_NAME,
    retries: int = 3,
) -> tuple[Path, list[dict]]:
    """Generates calm MP3 narration and returns word-level timing events in seconds."""
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    spoken_text = _apply_tts_pronunciation(text)
    last_err: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            comm = edge_tts.Communicate(
                text=spoken_text,
                voice=voice,
                rate="-14%",
                pitch="-5Hz",
            )
            word_events: list[dict] = []
            with open(mp3_path, "wb") as audio_file:
                async for chunk in comm.stream():
                    ctype = chunk.get("type")
                    if ctype == "audio":
                        audio_file.write(chunk["data"])
                    elif ctype == "WordBoundary":
                        start_sec = chunk["offset"] / 10_000_000.0
                        dur_sec = chunk["duration"] / 10_000_000.0
                        word_events.append(
                            {
                                "word": chunk["text"],
                                "start": start_sec,
                                "end": start_sec + max(dur_sec, 0.15),
                            }
                        )

            if mp3_path.exists() and mp3_path.stat().st_size > 0:
                return mp3_path, word_events
            raise ValueError("Generated MP3 file is empty.")
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                await asyncio.sleep(2 * attempt)

    raise RuntimeError(
        f"Failed to synthesize audio for {mp3_path} after {retries} attempts: {last_err}"
    )


def _split_long_token(token: str) -> list[str]:
    clean = re.sub(r"[^A-Za-z0-9'\-]", "", token)
    if not clean:
        return []
    if len(clean) <= 9:
        return [clean.upper()]
    return [clean[i : i + 8].upper() for i in range(0, len(clean), 8)]


def _group_words_into_phrases(
    word_events: list[dict],
    fallback_text: str,
    total_dur: float,
    max_words: int = 2,
) -> list[tuple[str, float, float]]:
    """Groups word timings into short, non-wrapping caption windows synced to speech."""
    slots: list[tuple[str, float, float]] = []
    if word_events:
        for ev in word_events:
            parts = _split_long_token(ev.get("word", ""))
            if not parts:
                continue
            s = float(ev["start"])
            e = max(float(ev["end"]), s + 0.14)
            sub_dur = (e - s) / len(parts)
            for idx, p in enumerate(parts):
                slots.append((p, s + idx * sub_dur, s + (idx + 1) * sub_dur))
    else:
        raw_parts: list[str] = []
        for w in fallback_text.split():
            raw_parts.extend(_split_long_token(w))
        if not raw_parts:
            return []
        step = total_dur / len(raw_parts)
        slots = [(p, i * step, (i + 1) * step) for i, p in enumerate(raw_parts)]

    if not slots:
        return []

    phrases: list[tuple[str, float, float]] = []
    buf: list[str] = []
    buf_start = slots[0][1]
    buf_end = slots[0][2]

    for i, (token, s, e) in enumerate(slots):
        if len(token) >= 8 and buf:
            next_s = slots[i][1]
            phrases.append((" ".join(buf), buf_start, max(buf_end, next_s)))
            buf = []
            buf_start = s

        if not buf:
            buf_start = s
        buf.append(token)
        buf_end = e

        total_chars = sum(len(x) for x in buf) + max(len(buf) - 1, 0)
        if len(buf) >= max_words or total_chars >= 14 or len(token) >= 8:
            end_t = slots[i + 1][1] if i + 1 < len(slots) else max(buf_end, total_dur)
            end_t = min(max(end_t, buf_start + 0.16), total_dur)
            phrases.append((" ".join(buf), buf_start, end_t))
            buf = []

    if buf:
        end_t = min(max(buf_end, total_dur), total_dur)
        phrases.append((" ".join(buf), buf_start, max(end_t, buf_start + 0.16)))

    return phrases


def _crop_to_9_16(clip: ImageClip) -> ImageClip:
    w, h = clip.size
    target_ratio = 1080 / 1920
    current_ratio = w / max(h, 1)
    if current_ratio > target_ratio:
        new_w = max(1, int(h * target_ratio))
        x1 = max(0, (w - new_w) // 2)
        return clip.cropped(x1=x1, y1=0, x2=x1 + new_w, y2=h)
    if current_ratio < target_ratio:
        new_h = max(1, int(w / target_ratio))
        y1 = max(0, (h - new_h) // 2)
        return clip.cropped(x1=0, y1=y1, x2=w, y2=y1 + new_h)
    return clip


def render_mp4(items: list[tuple[Path, Path, str, list[dict]]], out_mp4: Path) -> Path:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    font_path = _resolve_caption_font()
    beat_comps = []
    raw_clips = []
    final = None

    try:
        for img_path, mp3_path, narration_text, word_events in items:
            audio = AudioFileClip(str(mp3_path))
            dur = max(float(audio.duration or 0.0), 1.0)

            base_img = _crop_to_9_16(ImageClip(str(img_path)))
            img = (
                base_img.resized((1080, 1920))
                .resized(lambda t, d=dur: 1.0 + 0.03 * (t / d))
                .with_position("center")
                .with_duration(dur)
            )

            layers = [img]
            raw_clips.extend([img, base_img, audio])

            phrase_windows = _group_words_into_phrases(
                word_events, narration_text, dur, max_words=2
            )
            for phrase_text, start_t, end_t in phrase_windows:
                span = max(end_t - start_t, 0.14)
                text_kwargs = {
                    "text": phrase_text,
                    "font_size": 46,
                    "color": "white",
                    "stroke_color": "black",
                    "stroke_width": 2,
                    "method": "label",
                }
                if font_path:
                    text_kwargs["font"] = font_path

                txt = (
                    TextClip(**text_kwargs)
                    .with_start(start_t)
                    .with_duration(span)
                    .with_position(("center", 1120))
                )
                layers.append(txt)
                raw_clips.append(txt)

            comp = CompositeVideoClip(layers, size=(1080, 1920)).with_audio(audio)
            beat_comps.append(comp)
            raw_clips.append(comp)

        final = concatenate_videoclips(beat_comps, method="compose")
        final.write_videofile(
            str(out_mp4),
            fps=30,
            codec="libx264",
            audio_codec="aac",
            preset="fast",
        )
        return out_mp4
    finally:
        if final is not None:
            final.close()
        for clip in reversed(raw_clips):
            try:
                clip.close()
            except Exception:
                pass


def get_yt_service(
    token_file: Path = Path("token.json"),
    secret_file: Path = Path("client_secret.json"),
):
    creds = None

    env_token = os.environ.get("YT_TOKEN_JSON", "").strip()
    if env_token and not token_file.exists():
        token_file.write_text(env_token, encoding="utf-8")

    env_secret = os.environ.get("YT_CLIENT_SECRET_JSON", "").strip()
    if env_secret and not secret_file.exists():
        secret_file.write_text(env_secret, encoding="utf-8")

    if token_file.exists():
        creds = Credentials.from_authorized_user_file(str(token_file), SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not secret_file.exists():
                raise FileNotFoundError(
                    "client_secret.json not found. Download Desktop OAuth credentials "
                    "from Google Cloud Console."
                )
            flow = InstalledAppFlow.from_client_secrets_file(str(secret_file), SCOPES)
            creds = flow.run_local_server(port=0)
        token_file.write_text(creds.to_json(), encoding="utf-8")

    return build("youtube", "v3", credentials=creds)


def upload_short(
    video_path: Path,
    script: ShortScript,
    privacy_status: str = "public",
) -> str:
    yt = get_yt_service()
    title = script.title if "#Shorts" in script.title else f"{script.title} #Shorts"
    footer = (
        "\n\nSubscribe to Throne Chronicles for daily A Song of Ice and Fire & "
        "House of the Dragon lore.\n"
        "#Shorts #GameOfThrones #HouseOfTheDragon #ASOIAF #FireAndBlood"
    )
    full_description = f"{script.description.strip()}{footer}"

    body = {
        "snippet": {
            "title": title[:100],
            "description": full_description[:5000],
            "tags": script.tags[:15],
            "categoryId": "24",
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(str(video_path), chunksize=-1, resumable=True)
    try:
        req = yt.videos().insert(part="snippet,status", body=body, media_body=media)
        res = None
        while res is None:
            _, res = req.next_chunk()
        return res["id"]
    finally:
        media.stream().close()


def mark_topic_posted(topic: str, topics_path: Path = Path("topics.json")) -> None:
    data = json.loads(topics_path.read_text(encoding="utf-8"))
    queue = data.get("queue", [])
    posted = data.get("posted", [])
    if topic in queue:
        queue.remove(topic)
    if topic not in posted:
        posted.append(topic)
    data["queue"] = queue
    data["posted"] = posted
    topics_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


async def main(do_upload: bool = False):
    topics_file = Path("topics.json")
    bible_file = Path("characters.json")
    data = (
        json.loads(topics_file.read_text(encoding="utf-8"))
        if topics_file.exists()
        else {"queue": [], "posted": []}
    )
    queue = data.get("queue", [])
    if not queue:
        queue = await refill_topic_queue(topics_file, batch_size=10)

    topic = queue[0]
    bible = load_character_bible(bible_file)
    work_dir = Path("work")
    work_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating script for topic: {topic}")
    script = await make_script(topic, bible, cache_path=work_dir / "script.json")

    updated_bible = False
    for beat in script.beats:
        for entry in beat.new_characters:
            key = entry.name.strip().lower()
            clean_app = _clean_positive_phrase(entry.appearance)
            if key and key not in bible and clean_app:
                bible[key] = clean_app
                updated_bible = True
    if updated_bible:
        save_character_bible(bible, bible_file)
        print("Updated characters.json with new recurring character descriptions.")

    (work_dir / "script.json").write_text(script.model_dump_json(indent=2), encoding="utf-8")

    beat_items: list[tuple[Path, Path, str, list[dict]]] = []
    for idx, beat in enumerate(script.beats, start=1):
        print(f"Preparing beat {idx}/{len(script.beats)}...")
        img = fetch_beat_image(
            beat.image_prompt,
            work_dir / f"beat_{idx:02d}.png",
            bible=bible,
        )
        mp3, word_events = await make_audio_with_word_timings(
            beat.narration,
            work_dir / f"beat_{idx:02d}.mp3",
        )
        beat_items.append((img, mp3, beat.narration, word_events))

    out_mp4 = work_dir / "short_preview.mp4"
    print("Rendering MP4...")
    render_mp4(beat_items, out_mp4)
    print(f"Rendered {out_mp4}")

    if do_upload:
        vid_id = upload_short(out_mp4, script, privacy_status="public")
        yt_base = "https://" + "[youtube.com/shorts/](https://youtube.com/shorts/)"
        print(f"Uploaded public Short: {yt_base}{vid_id}")
        mark_topic_posted(topic, topics_file)
        print("Updated topics.json")


if __name__ == "__main__":
    asyncio.run(main(do_upload=False))