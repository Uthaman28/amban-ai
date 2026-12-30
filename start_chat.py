import asyncio
import base64
import hashlib
import os
import re
import sqlite3
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel
import httpx

try:
    import psycopg
    from psycopg.rows import dict_row
except Exception:
    psycopg = None
    dict_row = None

BASE_DIR = Path(__file__).parent
ENV_PATH = BASE_DIR / ".env"

if ENV_PATH.exists():
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
USE_PG = bool(DATABASE_URL and psycopg is not None)
DB_PATH = Path(os.getenv("DB_PATH", str(BASE_DIR / "bridgechat.db")))
RETENTION_DAYS = int(os.getenv("RETENTION_DAYS", "2"))
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
HF_IMAGE_MODEL = os.getenv("HF_IMAGE_MODEL", "black-forest-labs/FLUX.1-schnell").strip()
POLLINATIONS_KEY = os.getenv("POLLINATIONS_API_KEY", "").strip()
APP_NAME = "AMBAN.AI"

CACHED_GEMINI_MODELS: list[str] = []
CACHED_GEMINI_TS = 0.0
CACHED_GROQ_MODEL: str | None = None
LAST_CLEANUP_TS = 0.0
CLEANUP_INTERVAL_SEC = 6 * 3600

IMAGE_CACHE: dict[str, tuple[float, str, str]] = {}
IMAGE_CACHE_TTL_SEC = 1800
IMAGE_CACHE_MAX = 24
_SQLITE_LOCK = threading.Lock()
_SQLITE_CONN: sqlite3.Connection | None = None
HTTP_CLIENT: httpx.AsyncClient | None = None

ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
REPEAT_LOOP_RE = re.compile(r"(.{2,12})\1{4,}")
PIN_RE = re.compile(r"\b([1-9][0-9]{5})\b")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global HTTP_CLIENT
    HTTP_CLIENT = httpx.AsyncClient(
        timeout=httpx.Timeout(18.0, connect=4.0),
        limits=httpx.Limits(max_connections=30, max_keepalive_connections=15),
        follow_redirects=True,
    )
    try:
        yield
    finally:
        if HTTP_CLIENT is not None:
            await HTTP_CLIENT.aclose()
            HTTP_CLIENT = None


app = FastAPI(lifespan=lifespan)


def get_http() -> httpx.AsyncClient:
    if HTTP_CLIENT is None:
        return httpx.AsyncClient(timeout=httpx.Timeout(18.0, connect=4.0), follow_redirects=True)
    return HTTP_CLIENT


class DBConn:
    def __init__(self, conn, is_pg: bool):
        self.conn = conn
        self.is_pg = is_pg

    def _sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.is_pg else sql

    def execute(self, sql: str, params=()):
        if not self.is_pg:
            with _SQLITE_LOCK:
                cur = self.conn.cursor()
                cur.execute(self._sql(sql), params)
                return cur
        cur = self.conn.cursor()
        cur.execute(self._sql(sql), params)
        return cur

    def commit(self):
        if not self.is_pg:
            with _SQLITE_LOCK:
                self.conn.commit()
            return
        self.conn.commit()

    def close(self):
        if self.is_pg:
            try:
                self.conn.close()
            except Exception:
                pass


def db() -> DBConn:
    global _SQLITE_CONN
    if USE_PG:
        conn = psycopg.connect(DATABASE_URL, row_factory=dict_row, connect_timeout=4)
        return DBConn(conn, True)
    with _SQLITE_LOCK:
        if _SQLITE_CONN is None:
            conn = sqlite3.connect(DB_PATH, timeout=6, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            _SQLITE_CONN = conn
        return DBConn(_SQLITE_CONN, False)


def _row_val(row, key: str, default=""):
    if not row:
        return default
    if isinstance(row, dict):
        return row.get(key, default)
    try:
        return row[key]
    except Exception:
        return default


def init_db():
    conn = db()
    conn.execute("CREATE TABLE IF NOT EXISTS convs (id TEXT PRIMARY KEY, title TEXT, summary TEXT, created_at TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS msgs (id TEXT PRIMARY KEY, conv_id TEXT, role TEXT, content TEXT, provider TEXT, image_data TEXT, created_at TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS memories (id TEXT PRIMARY KEY, fact TEXT, updated_at TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, title TEXT, due_at TEXT, done INTEGER DEFAULT 0, created_at TEXT)")
    conn.commit()
    conn.close()


def cleanup_old_chats(force: bool = False):
    global LAST_CLEANUP_TS
    now_ts = time.monotonic()
    if not force and (now_ts - LAST_CLEANUP_TS) < CLEANUP_INTERVAL_SEC:
        return
    LAST_CLEANUP_TS = now_ts
    cutoff_iso = (datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS)).isoformat()
    conn = db()
    conn.execute("DELETE FROM msgs WHERE conv_id IN (SELECT id FROM convs WHERE created_at < ?)", (cutoff_iso,))
    conn.execute("DELETE FROM convs WHERE created_at < ?", (cutoff_iso,))
    conn.commit()
    conn.close()


init_db()
cleanup_old_chats(force=True)


class ChatIn(BaseModel):
    conv_id: str | None = None
    message: str = ""
    image_data: str | None = None


class EditMsgIn(BaseModel):
    message: str


class ImgIn(BaseModel):
    prompt: str


class TaskIn(BaseModel):
    title: str
    due_at: str = ""


def parse_data_url(data_url: str | None):
    if not data_url or "," not in data_url:
        return None, None
    header, b64 = data_url.split(",", 1)
    mime = "image/jpeg"
    if header.startswith("data:") and ";" in header:
        mime = header[5:].split(";", 1)[0] or "image/jpeg"
    try:
        raw = base64.b64decode(b64, validate=False)
        return mime, raw
    except Exception:
        return None, None


def looks_arabic_heavy(text: str) -> bool:
    if not text:
        return False
    arabic_chars = len(ARABIC_RE.findall(text))
    return arabic_chars >= 6 and arabic_chars > len(text) * 0.12


def has_repetition_loop(text: str) -> bool:
    if not text:
        return False
    if REPEAT_LOOP_RE.search(text):
        return True
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 4 and len(set(lines)) <= max(1, len(lines) // 3):
        return True
    chunks = [text[i:i + 24] for i in range(0, max(0, len(text) - 24), 24)]
    if len(chunks) >= 6 and (len(chunks) - len(set(chunks))) >= 3:
        return True
    words = text.split()
    if len(words) >= 20:
        trigrams = [" ".join(words[i:i + 3]) for i in range(len(words) - 2)]
        if len(trigrams) - len(set(trigrams)) >= 5:
            return True
    return False


def clean_ai_reply(text: str) -> str:
    s = (text or "").strip()
    s = re.sub(r"^(Assistant|AMBAN\.AI)\s*:\s*", "", s, flags=re.IGNORECASE).strip()
    return s


def sanitize_summary(summary: str | None) -> str:
    s = (summary or "").strip()
    if not s or looks_arabic_heavy(s) or has_repetition_loop(s):
        return ""
    return s


def wants_image_gen(text: str) -> str | None:
    t = (text or "").strip()
    if not t:
        return None
    low = t.lower()
    if low.startswith("/img "):
        return t[5:].strip()
    prefixes = (
        "generate image of ", "generate image ",
        "create image of ", "create image ",
        "draw a ", "draw an ", "draw ",
        "make a photo of ", "make an image of ",
        "photo of ", "image of ", "picture of ",
        "photo undakku ", "chithram undakku ", "padam varakku ",
    )
    for prefix in prefixes:
        if low.startswith(prefix):
            return t[len(prefix):].strip()
    img_verbs = ("generate", "draw", "paint", "render", "sketch", "varakku", "undakku")
    if any(v in low for v in img_verbs) and any(k in low for k in ("image", "photo", "pic", "chithram", "padam")):
        cleaned = re.sub(
            r"\b(please|generate|create|draw|paint|render|sketch|an?|image|photo|pic|of|for|me|oru|chithram|padam|varakku|undakku)\b",
            " ",
            low,
        )
        return " ".join(cleaned.split()).strip() or t
    return None


def enhance_image_prompt(prompt: str) -> str:
    base = " ".join((prompt or "").split()).strip()
    if not base:
        return "photorealistic landscape in Kerala at golden hour, crisp focus, natural lighting"
    low = base.lower()
    style_hint = "photorealistic, sharp focus, balanced composition, natural lighting, no text, no watermark"
    if any(k in low for k in ("logo", "icon", "ui", "poster", "vector")):
        style_hint = "clean vector graphic design, high contrast, centered composition, sharp edges, no messy text"
    elif any(k in low for k in ("anime", "manga", "cartoon", "sketch", "illustration")):
        style_hint = "detailed illustration, cohesive color palette, clean linework, no watermark"
    return f"{base}, {style_hint}"[:500]


def _cache_image(key: str, data_url: str, prov: str):
    now = time.monotonic()
    if len(IMAGE_CACHE) >= IMAGE_CACHE_MAX:
        oldest = min(IMAGE_CACHE.items(), key=lambda kv: kv[1][0])[0]
        IMAGE_CACHE.pop(oldest, None)
    IMAGE_CACHE[key] = (now, data_url, prov)


async def fetch_pincode_info(pin: str) -> str:
    client = get_http()
    try:
        r = await client.get(f"https://api.postalpincode.in/pincode/{pin}", timeout=4.5)
        r.raise_for_status()
        data = r.json() or []
        if not data or data[0].get("Status") != "Success":
            return f"India Post API: PIN {pin} not found."
        offices = data[0].get("PostOffice") or []
        names = ", ".join(o.get("Name", "") for o in offices[:6] if o.get("Name"))
        dist = offices[0].get("District", "")
        state = offices[0].get("State", "")
        return f"Verified India Post ({pin}): District={dist}, State={state}, PostOffices={names}"
    except Exception:
        return f"India Post API: unreachable for {pin}; do not guess."


async def fetch_postoffice_by_name(place: str) -> str:
    q = place.strip()
    if not q:
        return ""
    client = get_http()
    try:
        r = await client.get(f"https://api.postalpincode.in/postoffice/{quote(q)}", timeout=4.5)
        r.raise_for_status()
        data = r.json() or []
        if not data or data[0].get("Status") != "Success":
            return ""
        offices = data[0].get("PostOffice") or []
        items = [f"{o.get('Name')} ({o.get('District')}, {o.get('State')}) - PIN {o.get('Pincode')}" for o in offices[:6]]
        return "Verified India Post Offices: " + " | ".join(items)
    except Exception:
        return ""


def parse_route_query(text: str) -> tuple[str, str] | None:
    t = (text or "").strip()
    patterns = [
        r"(.+?)\s+(?:ninnu?|ninnum)\s+(.+?)\s+(?:povan|pokan|pokenda|ethra|route|vazhi)",
        r"(.+?)\s+(?:to|->|-)\s+(.+?)(?:\s+(?:distance|km|route|ethra|dhooram|dhoooram|travel|povan))?$",
    ]
    low = t.lower()
    if not any(k in low for k in ("distance", "km", "route", "dhooram", "dhoooram", "povan", "pokan", "vazhi", "travel", "to ", "->")):
        return None
    for pat in patterns:
        m = re.search(pat, t, re.IGNORECASE)
        if m:
            orig = re.sub(r"^(?:distance\s+(?:between|from)\s+|from\s+|route\s+from\s+)", "", m.group(1), flags=re.IGNORECASE).strip()
            dest = re.sub(r"\s+(?:distance|km|route|dhooram|dhoooram|povan|pokan|vazhi|travel).*$", "", m.group(2), flags=re.IGNORECASE).strip()
            if orig and dest and orig.lower() != dest.lower():
                return orig, dest
    return None


async def geocode_place(place: str) -> tuple[float, float, str] | None:
    q = place.strip()
    if not q:
        return None
    query = q if "kerala" in q.lower() or "india" in q.lower() else f"{q}, Kerala, India"
    client = get_http()
    try:
        r = await client.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": query, "format": "json", "limit": 1},
            headers={"User-Agent": "AMBAN-AI/1.0"},
            timeout=4.0,
        )
        r.raise_for_status()
        arr = r.json() or []
        if not arr:
            return None
        item = arr[0]
        return float(item["lat"]), float(item["lon"]), item.get("display_name", q).split(",")[0]
    except Exception:
        return None


async def fetch_route_info(orig: str, dest: str) -> str:
    g1, g2 = await asyncio.gather(geocode_place(orig), geocode_place(dest))
    if not g1 or not g2:
        maps_fallback = f"https://www.google.com/maps/dir/?api=1&origin={quote(orig)}&destination={quote(dest)}&travelmode=driving"
        return f"Verified Route: unavailable. Check Maps: {maps_fallback}"
    lat1, lon1, name1 = g1
    lat2, lon2, name2 = g2
    maps_url = f"https://www.google.com/maps/dir/?api=1&origin={quote(name1)}&destination={quote(name2)}&travelmode=driving"
    client = get_http()
    try:
        r = await client.get(
            f"https://router.project-osrm.org/route/v1/driving/{lon1},{lat1};{lon2},{lat2}",
            params={"overview": "false"},
            timeout=5.0,
        )
        r.raise_for_status()
        routes = r.json().get("routes") or []
        if not routes:
            return f"Verified Route: unavailable. Check Maps: {maps_url}"
        km = routes[0]["distance"] / 1000.0
        car_min = routes[0]["duration"] / 60.0
        return (
            f"Verified Route ({name1} -> {name2}): ~{km:.1f} km, driving ~{car_min:.0f} min. "
            f"Check Maps for KSRTC/bus/bike/train: {maps_url}"
        )
    except Exception:
        return f"Verified Route: unavailable. Check Maps: {maps_url}"


def parse_reminder_from_text(text: str) -> tuple[str, str] | None:
    t = (text or "").strip()
    low = t.lower()
    if not any(k in low for k in ("alarm", "remind", "reminder", "task", "ormippik", "set a timer")):
        return None
    m_time = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", low)
    now_ist = datetime.now(ZoneInfo("Asia/Kolkata"))
    due_iso = ""
    if m_time:
        hr = int(m_time.group(1))
        mn = int(m_time.group(2) or 0)
        mer = m_time.group(3)
        if mer == "pm" and hr != 12:
            hr += 12
        if mer == "am" and hr == 12:
            hr = 0
        target = now_ist.replace(hour=hr, minute=mn, second=0, microsecond=0)
        if target <= now_ist:
            target += timedelta(days=1)
        due_iso = target.isoformat()
    title = re.sub(r"\b(set|an?|alarm|remind\s+me(\s+to)?|reminder|task|at|for|please)\b", " ", t, flags=re.IGNORECASE)
    title = re.sub(r"\b\d{1,2}(?::\d{2})?\s*(am|pm)\b", " ", title, flags=re.IGNORECASE)
    title = " ".join(title.split()).strip() or "Alarm / Reminder"
    return title[:160], due_iso


def wants_web_search(text: str) -> bool:
    low = (text or "").lower()
    keys = (
        "search", "latest", "news", "price", "score", "weather", "today",
        "current", "who is", "what happened", "exam date", "notification", "syllabus",
    )
    return any(k in low for k in keys)


async def fetch_weather_tvm() -> str:
    client = get_http()
    try:
        r = await client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": 8.5241,
                "longitude": 76.9366,
                "current": "temperature_2m,weather_code,wind_speed_10m",
                "timezone": "Asia/Kolkata",
            },
            timeout=3.0,
        )
        r.raise_for_status()
        cur = r.json().get("current", {})
        return f"TVM Weather: {cur.get('temperature_2m')}C, wind {cur.get('wind_speed_10m')} km/h"
    except Exception:
        return ""


async def fetch_ddg_search(query: str) -> str:
    q = (query or "").strip()
    if not q:
        return ""
    client = get_http()
    try:
        r = await client.get(
            "https://api.duckduckgo.com/",
            params={"q": q, "format": "json", "no_html": 1, "skip_disambig": 1},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=3.5,
        )
        r.raise_for_status()
        d = r.json()
        parts = []
        if d.get("AbstractText"):
            parts.append(d["AbstractText"])
        for item in (d.get("RelatedTopics") or [])[:3]:
            if isinstance(item, dict) and item.get("Text"):
                parts.append(item["Text"])
        return "\n".join(parts)[:900]
    except Exception:
        return ""


async def get_gemini_candidates(key: str, force_refresh: bool = False) -> list[str]:
    global CACHED_GEMINI_MODELS, CACHED_GEMINI_TS
    now = time.monotonic()
    forced = os.getenv("GEMINI_MODEL", "").strip().removeprefix("models/")
    discovered: list[str] = []

    if force_refresh or not CACHED_GEMINI_MODELS or (now - CACHED_GEMINI_TS) > 1800:
        client = get_http()
        try:
            r = await client.get(f"https://generativelanguage.googleapis.com/v1beta/models?key={key}", timeout=5.0)
            r.raise_for_status()
            models = r.json().get("models", [])
            discovered = [
                m.get("name", "").removeprefix("models/")
                for m in models
                if m.get("name") and "generateContent" in m.get("supportedGenerationMethods", [])
            ]
        except Exception:
            discovered = []

        defaults = [
            "gemini-flash-latest",
            "gemini-2.0-flash-lite",
            "gemini-2.0-flash",
            "gemini-2.5-flash",
            "gemini-1.5-flash",
        ]
        ordered: list[str] = []
        if forced:
            ordered.append(forced)
        for p in defaults:
            if (not discovered or p in discovered) and p not in ordered:
                ordered.append(p)
        for d in discovered:
            if "flash" in d and d not in ordered:
                ordered.append(d)
        for d in discovered:
            if d not in ordered:
                ordered.append(d)
        if not ordered:
            ordered = [forced] if forced else defaults
        CACHED_GEMINI_MODELS = ordered[:5]
        CACHED_GEMINI_TS = now
    return CACHED_GEMINI_MODELS


async def pick_groq_model(key: str) -> str:
    global CACHED_GROQ_MODEL
    forced = os.getenv("GROQ_MODEL", "").strip()
    if forced:
        CACHED_GROQ_MODEL = forced
        return forced
    if CACHED_GROQ_MODEL:
        return CACHED_GROQ_MODEL
    client = get_http()
    r = await client.get(
        "https://api.groq.com/openai/v1/models",
        headers={"Authorization": f"Bearer {key}"},
        timeout=5.0,
    )
    r.raise_for_status()
    ids = [m.get("id", "") for m in r.json().get("data", []) if m.get("id")]
    skip = ("orpheus", "whisper", "playai", "guard", "tts", "safeguard", "audio", "arabic", "8b")
    for pref in ("llama-3.3-70b-versatile", "llama-4-scout-17b-16e-instruct", "qwen/qwen3-32b", "gemma2-9b-it"):
        if pref in ids:
            CACHED_GROQ_MODEL = pref
            return pref
    for mid in ids:
        if not any(s in mid.lower() for s in skip):
            CACHED_GROQ_MODEL = mid
            return mid
    raise RuntimeError("No Groq chat model found")


async def ask_gemini(prompt: str, system: str, image_data: str | None = None) -> tuple[str, str]:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing GEMINI_API_KEY")
    candidates = await get_gemini_candidates(key)
    parts = [{"text": prompt}]
    mime, raw = parse_data_url(image_data)
    if mime and raw:
        parts.append({
            "inline_data": {
                "mime_type": mime,
                "data": base64.b64encode(raw).decode("ascii"),
            }
        })
    payload = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"parts": parts}],
        "generationConfig": {"temperature": 0.35, "maxOutputTokens": 1200},
    }
    client = get_http()
    last_err = ""
    for idx, model in enumerate(candidates):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        try:
            r = await client.post(url, json=payload, timeout=13.0)
            if r.status_code in (400, 404, 429, 503):
                last_err = f"{model}: HTTP {r.status_code}"
                if r.status_code == 404 and idx == 0:
                    candidates = await get_gemini_candidates(key, force_refresh=True)
                continue
            r.raise_for_status()
            reply = clean_ai_reply(r.json()["candidates"][0]["content"]["parts"][0]["text"])
            if has_repetition_loop(reply):
                last_err = f"{model}: repetition loop"
                continue
            if model in CACHED_GEMINI_MODELS:
                CACHED_GEMINI_MODELS.remove(model)
                CACHED_GEMINI_MODELS.insert(0, model)
            return reply, f"gemini:{model}"
        except Exception as e:
            last_err = f"{model}: {type(e).__name__}: {e}"
            continue
    raise RuntimeError(last_err or "All Gemini models failed")


async def ask_groq(prompt: str, system: str, has_image: bool = False) -> tuple[str, str]:
    global CACHED_GROQ_MODEL
    if has_image:
        raise RuntimeError("Groq text fallback skipped for image input")
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing GROQ_API_KEY")
    model = await pick_groq_model(key)
    client = get_http()
    for attempt in range(2):
        r = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model,
                "temperature": 0.15,
                "frequency_penalty": 0.6,
                "max_tokens": 1100,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=10.0,
        )
        if r.status_code in (400, 404) and attempt == 0:
            CACHED_GROQ_MODEL = None
            model = await pick_groq_model(key)
            continue
        r.raise_for_status()
        reply = clean_ai_reply(r.json()["choices"][0]["message"]["content"])
        if looks_arabic_heavy(reply) or has_repetition_loop(reply):
            CACHED_GROQ_MODEL = None
            raise RuntimeError("Groq output failed quality/loop check")
        return reply, f"groq:{model}"
    raise RuntimeError("Groq retry exhausted")


async def generate(prompt: str, system: str, image_data: str | None = None):
    errors = []
    for name, fn in (
        ("gemini", lambda p, s: ask_gemini(p, s, image_data)),
        ("groq", lambda p, s: ask_groq(p, s, bool(image_data))),
    ):
        try:
            return await fn(prompt, system)
        except httpx.HTTPStatusError as e:
            errors.append(f"{name}: HTTP {e.response.status_code} - {e.response.text[:140]}")
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {e}")
    raise RuntimeError(" | ".join(errors))


async def generate_hf_image(prompt: str) -> tuple[str, str]:
    if not HF_TOKEN:
        raise RuntimeError("Missing HF_TOKEN")
    client = get_http()
    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Accept": "image/png"}
    urls = [
        f"https://router.huggingface.co/hf-inference/models/{HF_IMAGE_MODEL}",
        f"https://api-inference.huggingface.co/models/{HF_IMAGE_MODEL}",
    ]
    last_err = None
    for url in urls:
        try:
            r = await client.post(url, headers=headers, json={"inputs": prompt}, timeout=32.0)
            r.raise_for_status()
            ctype = (r.headers.get("content-type") or "image/png").split(";")[0]
            if not ctype.startswith("image/"):
                raise RuntimeError(f"Non-image response: {ctype}")
            b64 = base64.b64encode(r.content).decode("ascii")
            return f"data:{ctype};base64,{b64}", "hf-flux"
        except Exception as e:
            last_err = e
    raise RuntimeError(str(last_err))


async def generate_free_image(prompt: str) -> tuple[str, str]:
    refined = enhance_image_prompt(prompt)
    cache_key = hashlib.sha256(refined.encode("utf-8")).hexdigest()
    now = time.monotonic()
    cached = IMAGE_CACHE.get(cache_key)
    if cached and (now - cached[0]) < IMAGE_CACHE_TTL_SEC:
        return cached[1], f"{cached[2]}-cached"

    errors = []
    if HF_TOKEN:
        try:
            data_url, prov = await generate_hf_image(refined)
            _cache_image(cache_key, data_url, prov)
            return data_url, prov
        except Exception as e:
            errors.append(f"hf: {type(e).__name__}: {e}")

    encoded = quote(refined[:320])
    endpoints = [
        f"https://gen.pollinations.ai/image/{encoded}?model=flux&width=768&height=768&nologo=true",
        f"https://image.pollinations.ai/prompt/{encoded}?model=flux&width=768&height=768&nologo=true",
    ]
    headers = {"Authorization": f"Bearer {POLLINATIONS_KEY}"} if POLLINATIONS_KEY else {}
    client = get_http()
    for url in endpoints:
        try:
            r = await client.get(url, headers=headers, timeout=18.0)
            r.raise_for_status()
            ctype = (r.headers.get("content-type") or "image/jpeg").split(";")[0]
            if not ctype.startswith("image/"):
                raise RuntimeError(f"Non-image response: {ctype}")
            b64 = base64.b64encode(r.content).decode("ascii")
            data_url = f"data:{ctype};base64,{b64}"
            _cache_image(cache_key, data_url, "pollinations")
            return data_url, "pollinations"
        except Exception as e:
            errors.append(f"pollinations: {type(e).__name__}: {e}")
    raise RuntimeError(" | ".join(errors))


def save_memory_if_explicit(message: str):
    m = (message or "").strip()
    low = m.lower()
    if any(k in low for k in ("remember ", "ormikkuka ", "ente exam ", "my exam ", "i am preparing ")):
        conn = db()
        conn.execute(
            "INSERT INTO memories (id, fact, updated_at) VALUES (?, ?, ?)",
            (str(uuid.uuid4()), m[:240], datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
        conn.close()


def get_memories() -> str:
    conn = db()
    rows = conn.execute("SELECT fact FROM memories ORDER BY updated_at DESC LIMIT 6").fetchall()
    conn.close()
    return "\n".join(f"- {_row_val(r, 'fact')}" for r in rows)


def build_system_prompt() -> str:
    ist_now = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A, %d %B %Y, %I:%M %p IST")
    return (
        f"You are {APP_NAME}, a sharp, candid bridge-AI collaborator for Uthaman. "
        f"Current time: {ist_now}. Location: Thiruvananthapuram, Kerala, India. "
        "Strict accuracy rules: "
        "1) Never fabricate PIN codes, districts, sources, routes, prices, or live facts. "
        "2) If Verified India Post or Verified Route is in Live context, use it faithfully; if missing, say 'Unverified here' without fake citations. "
        "3) Challenge wrong premises (like bad detours) directly. "
        "4) Reply in natural Malayalam, Manglish, or English with zero filler or 'Assistant:' prefixes."
    )


async def run_chat_turn(conn: DBConn, conv_id: str, user_message: str, image_data: str | None) -> tuple[str, str]:
    row = conn.execute("SELECT summary FROM convs WHERE id = ?", (conv_id,)).fetchone()
    recent = conn.execute(
        "SELECT role, content FROM msgs WHERE conv_id = ? ORDER BY created_at DESC LIMIT 4",
        (conv_id,),
    ).fetchall()
    hist = "\n".join(
        f"{_row_val(r, 'role')}: {_row_val(r, 'content')[:450]}"
        for r in reversed(recent)
        if not looks_arabic_heavy(_row_val(r, "content") or "") and not has_repetition_loop(_row_val(r, "content") or "")
    )
    clean_summary = sanitize_summary(_row_val(row, "summary", ""))
    mem_text = get_memories()

    coros = []
    tags = []
    pin_match = PIN_RE.search(user_message or "")
    if pin_match:
        tags.append("pin")
        coros.append(fetch_pincode_info(pin_match.group(1)))
    elif "pin" in (user_message or "").lower() or "pincode" in (user_message or "").lower():
        words = [w.strip("?.,") for w in (user_message or "").split() if w.isalpha() and w.lower() not in ("pin", "pincode", "code", "etra", "evide", "enthu", "of", "the")]
        if words:
            tags.append("po")
            coros.append(fetch_postoffice_by_name(words[0]))

    route_pair = parse_route_query(user_message)
    if route_pair:
        tags.append("route")
        coros.append(fetch_route_info(*route_pair))

    if wants_web_search(user_message):
        tags.extend(["weather", "ddg"])
        coros.extend([fetch_weather_tvm(), fetch_ddg_search(user_message)])

    live_ctx = []
    if coros:
        results = await asyncio.gather(*coros, return_exceptions=True)
        for tag, res in zip(tags, results):
            if isinstance(res, str) and res:
                live_ctx.append(f"Web search:\n{res}" if tag == "ddg" else res)

    prompt = (
        (f"Memories:\n{mem_text}\n" if mem_text else "")
        + (f"Summary: {clean_summary}\n" if clean_summary else "")
        + (f"Live context:\n" + "\n".join(live_ctx) + "\n" if live_ctx else "")
        + f"Recent:\n{hist}\nUser: {user_message or 'Identify and search everything visible in this image.'}"
    )
    return await generate(prompt, build_system_prompt(), image_data)


@app.get("/healthz")
def healthz():
    db_ok = False
    try:
        conn = db()
        conn.execute("SELECT 1")
        conn.close()
        db_ok = True
    except Exception:
        db_ok = False
    return {
        "ok": True,
        "db_ok": db_ok,
        "storage": "postgres" if USE_PG else "sqlite",
        "retention_days": RETENTION_DAYS,
        "gemini_key_set": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "groq_key_set": bool(os.getenv("GROQ_API_KEY", "").strip()),
        "cached_gemini_models": CACHED_GEMINI_MODELS,
        "cached_groq_model": CACHED_GROQ_MODEL,
        "image_cache_items": len(IMAGE_CACHE),
    }


@app.get("/manifest.json")
def manifest_json():
    icon_svg = quote(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
        '<rect width="64" height="64" rx="16" fill="#0b0f17"/>'
        '<line x1="32" y1="8" x2="32" y2="18" stroke="#10b981" stroke-width="4" stroke-linecap="round"/>'
        '<circle cx="32" cy="8" r="4" fill="#34d399"/>'
        '<rect x="14" y="18" width="36" height="30" rx="10" fill="#1e293b" stroke="#10b981" stroke-width="3.5"/>'
        '<circle cx="25" cy="33" r="4" fill="#34d399"/>'
        '<circle cx="39" cy="33" r="4" fill="#34d399"/>'
        '<path d="M25 41C28 44 36 44 39 41" stroke="#94a3b8" stroke-width="3" stroke-linecap="round" fill="none"/>'
        '</svg>'
    )
    return {
        "name": APP_NAME,
        "short_name": APP_NAME,
        "start_url": "/",
        "display": "standalone",
        "background_color": "#0b0f17",
        "theme_color": "#0b0f17",
        "icons": [
            {
                "src": f"data:image/svg+xml,{icon_svg}",
                "sizes": "any",
                "type": "image/svg+xml",
                "purpose": "any maskable",
            }
        ],
    }


@app.get("/sw.js")
def service_worker():
    js = """
const CACHE = 'amban-shell-v1';
self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(['/']).catch(() => {})));
  self.skipWaiting();
});
self.addEventListener('activate', (e) => {
  e.waitUntil(caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k)))));
  self.clients.claim();
});
self.addEventListener('fetch', (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== 'GET' || url.pathname.startsWith('/api/')) return;
  if (url.pathname === '/') {
    e.respondWith(
      fetch(e.request).then((res) => {
        const clone = res.clone();
        caches.open(CACHE).then((c) => c.put('/', clone)).catch(() => {});
        return res;
      }).catch(() => caches.match('/'))
    );
  }
});
"""
    return Response(content=js.strip(), media_type="application/javascript")


@app.get("/api/tasks")
def list_tasks():
    conn = db()
    rows = conn.execute("SELECT id, title, due_at, done FROM tasks ORDER BY created_at DESC LIMIT 30").fetchall()
    conn.close()
    return [
        {
            "id": _row_val(r, "id"),
            "title": _row_val(r, "title"),
            "due_at": _row_val(r, "due_at"),
            "done": bool(_row_val(r, "done", 0)),
        }
        for r in rows
    ]


@app.delete("/api/tasks/{task_id}")
def delete_task(task_id: str):
    conn = db()
    conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
    conn.commit()
    conn.close()
    return {"ok": True}


@app.post("/api/generate-image")
async def api_generate_image(req: ImgIn):
    p = (req.prompt or "").strip()
    if not p:
        raise HTTPException(400, "Prompt required")
    try:
        data_url, provider = await generate_free_image(p)
        return {"image_data": data_url, "provider": provider}
    except Exception as e:
        raise HTTPException(502, f"Image gen failed: {e}")


@app.get("/", response_class=HTMLResponse)
def ui():
    return f"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
  <meta name="theme-color" content="#0b0f17">
  <meta name="apple-mobile-web-app-capable" content="yes">
  <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
  <link rel="manifest" href="/manifest.json">
  <title>{APP_NAME}</title>
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.11.1/styles/github-dark.min.css">
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.11.1/highlight.min.js"></script>
  <style>
    :root {{
      --bg: #0b0f17;
      --panel: rgba(17, 24, 39, 0.92);
      --panel-2: rgba(30, 41, 59, 0.72);
      --border: rgba(148, 163, 184, 0.16);
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #10b981;
      --accent-2: #06b6d4;
      --user-bg: linear-gradient(135deg, #2563eb, #1d4ed8);
    }}
    * {{ box-sizing: border-box; }}
    html, body {{ height: 100dvh; margin: 0; overflow: hidden; font-family: Inter, system-ui, -apple-system, sans-serif; background: radial-gradient(circle at 15% 0%, rgba(16,185,129,0.12), transparent 40%), radial-gradient(circle at 85% 10%, rgba(37,99,235,0.14), transparent 42%), var(--bg); color: var(--text); }}
    .app {{ display: flex; height: 100dvh; width: 100%; position: relative; }}
    aside {{ width: 290px; flex-shrink: 0; background: var(--panel); backdrop-filter: blur(14px); padding: 14px; border-right: 1px solid var(--border); display: flex; flex-direction: column; z-index: 30; gap: 10px; }}
    .side-top {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; }}
    .brand-badge {{ display: flex; align-items: center; gap: 8px; font-weight: 700; letter-spacing: 0.2px; }}
    .dot {{ width: 9px; height: 9px; border-radius: 999px; background: var(--accent); box-shadow: 0 0 10px var(--accent); }}
    .close-side {{ display: none; background: var(--panel-2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 4px 9px; cursor: pointer; }}
    #newChatBtn {{ display: none; width: 100%; }}
    #list {{ flex: 1; overflow-y: auto; padding-right: 2px; }}
    .section-lbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); font-weight: 700; margin: 4px 0; }}
    .task-box {{ border-top: 1px solid var(--border); padding-top: 10px; max-height: 185px; overflow-y: auto; }}
    .task-row {{ display: flex; align-items: center; gap: 6px; font-size: 12px; background: var(--panel-2); border: 1px solid var(--border); padding: 7px 9px; border-radius: 10px; margin-top: 6px; }}
    main {{ flex: 1; display: flex; flex-direction: column; min-width: 0; height: 100dvh; }}
    .topbar {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 11px 16px; border-bottom: 1px solid var(--border); background: rgba(11, 15, 23, 0.78); backdrop-filter: blur(12px); }}
    .topbar-left {{ display: flex; align-items: center; gap: 10px; }}
    .topbar-right {{ display: flex; align-items: center; gap: 8px; }}
    .mini-btn {{ background: var(--panel-2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 5px 10px; font-size: 12px; cursor: pointer; }}
    .mini-btn.install {{ background: rgba(16,185,129,0.18); border-color: rgba(16,185,129,0.45); color: #a7f3d0; font-weight: 700; }}
    .bot-wrap {{ display: inline-flex; align-items: center; gap: 9px; }}
    .bot-svg {{ width: 26px; height: 26px; flex-shrink: 0; animation: botFloat 2.6s ease-in-out infinite; }}
    .bot-eye {{ transform-box: fill-box; transform-origin: center; animation: botBlink 4.2s infinite; }}
    body.thinking .bot-svg {{ animation: botPulse 0.9s ease-in-out infinite; filter: drop-shadow(0 0 8px rgba(16,185,129,0.75)); }}
    @keyframes botFloat {{ 0%, 100% {{ transform: translateY(0px); }} 50% {{ transform: translateY(-2.5px); }} }}
    @keyframes botBlink {{ 0%, 92%, 100% {{ transform: scaleY(1); }} 96% {{ transform: scaleY(0.12); }} }}
    @keyframes botPulse {{ 0%, 100% {{ transform: scale(1); }} 50% {{ transform: scale(1.12); }} }}
    .mode-pill {{ font-size: 11px; color: #a7f3d0; background: rgba(16,185,129,0.14); border: 1px solid rgba(16,185,129,0.3); padding: 3px 9px; border-radius: 999px; font-weight: 600; }}
    .menu-btn {{ background: var(--panel-2); color: var(--text); border: 1px solid var(--border); border-radius: 9px; padding: 7px 11px; cursor: pointer; font-size: 14px; transition: 0.15s ease; }}
    .menu-btn:hover {{ border-color: rgba(16,185,129,0.5); }}
    #msgs {{ position: relative; flex: 1; padding: 18px 16px; overflow-y: auto; scroll-behavior: smooth; }}
    #msgs::before {{
      content: "OWNER • UTHU";
      position: fixed;
      inset: 0;
      display: grid;
      place-items: center;
      font-size: clamp(34px, 8vw, 88px);
      font-weight: 900;
      letter-spacing: 0.24em;
      color: rgba(148, 163, 184, 0.045);
      transform: rotate(-18deg);
      pointer-events: none;
      user-select: none;
      z-index: 0;
    }}
    #msgs > * {{ position: relative; z-index: 1; }}
    .empty-state {{ max-width: 620px; margin: 10vh auto; text-align: center; padding: 24px; border: 1px solid var(--border); border-radius: 18px; background: rgba(17, 24, 39, 0.65); }}
    .empty-state h2 {{ margin: 0 0 8px; font-size: 20px; }}
    .empty-state p {{ margin: 0 0 16px; color: var(--muted); font-size: 13px; }}
    .chips {{ display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; }}
    .chip {{ background: var(--panel-2); border: 1px solid var(--border); color: var(--text); border-radius: 999px; padding: 7px 13px; font-size: 12px; cursor: pointer; transition: 0.15s ease; }}
    .chip:hover {{ border-color: var(--accent); transform: translateY(-1px); }}
    .msg {{ margin: 12px 0; padding: 12px 15px; border-radius: 15px; max-width: min(84%, 780px); line-height: 1.6; overflow-wrap: anywhere; box-shadow: 0 6px 20px rgba(0,0,0,0.22); }}
    .user {{ background: var(--user-bg); margin-left: auto; white-space: pre-wrap; border-bottom-right-radius: 4px; }}
    .ai {{ background: rgba(17, 24, 39, 0.9); border: 1px solid var(--border); border-bottom-left-radius: 4px; }}
    .ai pre {{ background: #090d16; padding: 10px; border-radius: 10px; overflow-x: auto; border: 1px solid var(--border); }}
    .msg img {{ max-width: 100%; max-height: 360px; border-radius: 11px; display: block; margin: 10px 0; border: 1px solid var(--border); }}
    .ai-footer, .user-footer {{ margin-top: 9px; display: flex; align-items: center; flex-wrap: wrap; gap: 7px; font-size: 11px; color: var(--muted); }}
    .user-footer {{ justify-content: flex-end; color: #dbeafe; }}
    .speak-btn, .dl-btn, .edit-btn, .retry-btn {{ background: var(--panel-2); color: #e2e8f0; border: 1px solid var(--border); border-radius: 7px; padding: 4px 10px; font-size: 11px; cursor: pointer; text-decoration: none; display: inline-flex; align-items: center; gap: 4px; transition: 0.15s ease; }}
    .speak-btn:hover, .retry-btn:hover {{ border-color: var(--accent-2); }}
    .edit-btn {{ background: rgba(15,23,42,0.45); border-color: rgba(255,255,255,0.28); color: #fff; }}
    .dl-btn {{ background: linear-gradient(135deg, #10b981, #059669); color: #03110c; border: none; font-weight: 700; }}
    .edit-box {{ width: 100%; min-height: 68px; padding: 9px; border-radius: 10px; border: 1px solid #93c5fd; background: rgba(15,23,42,0.65); color: #fff; font: inherit; resize: vertical; }}
    .conv-row {{ display: flex; align-items: center; gap: 6px; margin-top: 6px; background: var(--panel-2); border: 1px solid transparent; border-radius: 10px; padding: 8px 9px; transition: 0.15s ease; }}
    .conv-row.active {{ border-color: rgba(16,185,129,0.55); background: rgba(16,185,129,0.12); }}
    .conv-title {{ flex: 1; cursor: pointer; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 13px; }}
    .del-btn {{ background: transparent; color: #f87171; border: 1px solid rgba(248,113,113,0.3); padding: 4px 8px; border-radius: 7px; cursor: pointer; font-size: 11px; }}
    #previewBar {{ display: none; align-items: center; gap: 10px; padding: 8px 14px; background: rgba(15,23,42,0.92); border-top: 1px solid var(--border); }}
    #previewBar img {{ height: 48px; border-radius: 8px; border: 1px solid var(--border); }}
    form {{ display: flex; gap: 7px; padding: 11px 14px; border-top: 1px solid var(--border); background: rgba(11,15,23,0.9); backdrop-filter: blur(12px); align-items: center; }}
    input[type="text"] {{ flex: 1; padding: 11px 14px; border-radius: 11px; border: 1px solid var(--border); background: var(--panel-2); color: var(--text); min-width: 0; font-size: 15px; outline: none; transition: 0.15s ease; }}
    input[type="text"]:focus {{ border-color: var(--accent); box-shadow: 0 0 0 3px rgba(16,185,129,0.14); }}
    .icon-btn {{ padding: 10px 11px; border-radius: 11px; border: 1px solid var(--border); background: var(--panel-2); color: var(--text); cursor: pointer; font-size: 14px; transition: 0.15s ease; }}
    .icon-btn:hover {{ border-color: var(--accent-2); }}
    button.primary {{ padding: 10px 15px; border-radius: 11px; border: none; background: linear-gradient(135deg, #10b981, #059669); color: #03110c; font-weight: 700; cursor: pointer; transition: 0.15s ease; }}
    button.primary:hover {{ filter: brightness(1.06); }}
    #backdrop {{ display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.62); z-index: 20; }}
    @media (max-width: 768px) {{
      aside {{ position: fixed; top: 0; left: 0; bottom: 0; width: 80vw; max-width: 305px; transform: translateX(-100%); transition: transform 0.2s ease; }}
      aside.open {{ transform: translateX(0); }}
      #backdrop.open {{ display: block; }}
      .close-side {{ display: inline-block; }}
      .mode-pill {{ display: none; }}
    }}
  </style>
</head>
<body>
  <div class="app">
    <div id="backdrop" onclick="closeSidebar()"></div>
    <aside id="sidebar">
      <div class="side-top">
        <div class="brand-badge"><span class="dot"></span><span>Chats (2d)</span></div>
        <button class="close-side" type="button" onclick="closeSidebar()">✕</button>
      </div>
      <button id="newChatBtn" class="primary" type="button" onclick="newChat()">+ New Chat</button>
      <div id="list"></div>
      <div class="task-box">
        <div class="section-lbl">Alarms & Tasks</div>
        <div id="taskList"></div>
      </div>
    </aside>
    <main>
      <div class="topbar">
        <div class="topbar-left">
          <button class="menu-btn" type="button" onclick="openSidebar()">☰</button>
          <div class="bot-wrap">
            <svg class="bot-svg" viewBox="0 0 36 36" fill="none" aria-hidden="true">
              <line x1="18" y1="3" x2="18" y2="9" stroke="#10b981" stroke-width="2.4" stroke-linecap="round"/>
              <circle cx="18" cy="3" r="2.4" fill="#34d399"/>
              <rect x="7" y="9" width="22" height="18" rx="6" fill="#1e293b" stroke="#10b981" stroke-width="2"/>
              <circle class="bot-eye" cx="14" cy="18" r="2.3" fill="#34d399"/>
              <circle class="bot-eye" cx="22" cy="18" r="2.3" fill="#34d399"/>
              <path d="M14 23.2C15.5 24.4 20.5 24.4 22 23.2" stroke="#94a3b8" stroke-width="1.8" stroke-linecap="round"/>
              <rect x="4" y="15" width="3" height="6" rx="1.5" fill="#06b6d4"/>
              <rect x="29" y="15" width="3" height="6" rx="1.5" fill="#06b6d4"/>
            </svg>
            <span style="font-weight:700;">{APP_NAME}</span>
          </div>
        </div>
        <div class="topbar-right">
          <div class="mode-pill">Bridge Mode • PWA</div>
          <button id="installBtn" class="mini-btn install" type="button" onclick="installApp()" style="display:none;">Install</button>
          <button class="mini-btn" type="button" onclick="copyAppLink()" title="Copy app link">🔗</button>
        </div>
      </div>
      <div id="msgs"></div>
      <div id="previewBar">
        <img id="previewImg" alt="preview" />
        <span style="font-size:12px;color:var(--muted);">Image attached</span>
        <button type="button" class="del-btn" onclick="clearImage()">Remove</button>
      </div>
      <form onsubmit="sendMsg(event)">
        <input id="fileInp" type="file" accept="image/*" style="display:none" onchange="onFilePick(event)" />
        <button type="button" class="icon-btn" onclick="document.getElementById('fileInp').click()" title="Attach photo">📎</button>
        <button type="button" class="icon-btn" onclick="quickGenImage()" title="Generate image">🎨</button>
        <button id="micBtn" type="button" class="icon-btn" onclick="toggleMic()" title="Voice input">🎤</button>
        <input id="inp" type="text" placeholder="Ask anything, photo, /img, PIN, route, alarm..." />
        <button id="sendBtn" class="primary" type="submit">Send</button>
      </form>
    </main>
  </div>
  <script>
    let currentConv = null, pendingImage = null, hasMsgsInCurrent = false, speakTimer = null, lastAttempt = null, recog = null, isListening = false, deferredInstall = null;
    const triggeredTasks = new Set();
    const REFRESH_MS = 48 * 60 * 60 * 1000;
    const nowTs = Date.now();
    const lastVisit = Number(localStorage.getItem('amban_last_visit') || 0);
    if (lastVisit && (nowTs - lastVisit) >= REFRESH_MS) {{ currentConv = null; }}
    localStorage.setItem('amban_last_visit', String(nowTs));

    window.addEventListener('beforeinstallprompt', (e) => {{
      e.preventDefault();
      deferredInstall = e;
      const btn = document.getElementById('installBtn');
      if (btn) btn.style.display = 'inline-block';
    }});
    async function installApp() {{
      if (deferredInstall) {{
        deferredInstall.prompt();
        await deferredInstall.userChoice.catch(() => {{}});
        deferredInstall = null;
        document.getElementById('installBtn').style.display = 'none';
        return;
      }}
      alert('Chrome/Edge: Menu → Install app / Add to Home screen. iPhone Safari: Share → Add to Home Screen.');
    }}
    async function copyAppLink() {{
      const url = window.location.origin + '/';
      try {{
        await navigator.clipboard.writeText(url);
        alert('Link copied: ' + url);
      }} catch (_) {{
        window.prompt('Copy link:', url);
      }}
    }}

    if ('serviceWorker' in navigator) {{
      navigator.serviceWorker.register('/sw.js').catch(() => {{}});
    }}

    if ('speechSynthesis' in window) {{
      window.speechSynthesis.getVoices();
      window.speechSynthesis.onvoiceschanged = () => window.speechSynthesis.getVoices();
    }}
    if ('Notification' in window && Notification.permission === 'default') {{
      Notification.requestPermission().catch(() => {{}});
    }}

    function toggleMic() {{
      const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
      const btn = document.getElementById('micBtn');
      if (!SR) {{
        alert('ഈ ബ്രൗസറിൽ mic speech-to-text സപ്പോർട്ട് ഇല്ല. Chrome/Edge ഉപയോഗിക്കുക.');
        return;
      }}
      if (isListening && recog) {{ recog.stop(); return; }}
      recog = new SR();
      recog.lang = 'ml-IN';
      recog.interimResults = true;
      recog.maxAlternatives = 1;
      recog.onstart = () => {{ isListening = true; if (btn) btn.textContent = '⏹️'; }};
      recog.onresult = (ev) => {{
        let transcript = '';
        for (let i = 0; i < ev.results.length; i++) transcript += ev.results[i][0].transcript;
        document.getElementById('inp').value = transcript.trim();
      }};
      recog.onerror = () => {{ isListening = false; if (btn) btn.textContent = '🎤'; }};
      recog.onend = () => {{ isListening = false; if (btn) btn.textContent = '🎤'; }};
      recog.start();
    }}

    function playAlarmBeep() {{
      try {{
        const ctx = new (window.AudioContext || window.webkitAudioContext)();
        const osc = ctx.createOscillator();
        osc.type = 'sine';
        osc.frequency.value = 880;
        osc.connect(ctx.destination);
        osc.start();
        setTimeout(() => {{ osc.stop(); ctx.close(); }}, 900);
      }} catch (_) {{}}
    }}

    function openSidebar() {{ document.getElementById('sidebar').classList.add('open'); document.getElementById('backdrop').classList.add('open'); updateNewChatVisibility(); }}
    function closeSidebar() {{ document.getElementById('sidebar').classList.remove('open'); document.getElementById('backdrop').classList.remove('open'); }}
    function updateNewChatVisibility() {{
      const btn = document.getElementById('newChatBtn');
      const hasSaved = document.querySelectorAll('#list .conv-row').length > 0;
      btn.style.display = (currentConv || hasMsgsInCurrent || hasSaved) ? 'block' : 'none';
    }}
    function escapeHtml(s) {{ return String(s || '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c])); }}
    function toPlainSpeechText(text) {{
      return String(text || '').replace(/```[\\s\\S]*?```/g, ' code block ').replace(/`([^`]+)`/g, '$1').replace(/[*_#>-]+/g, ' ').replace(/\\s+/g, ' ').trim().slice(0, 700);
    }}
    function speakText(text) {{
      if (!('speechSynthesis' in window)) return;
      const clean = toPlainSpeechText(text);
      if (!clean) return;
      window.speechSynthesis.cancel();
      clearInterval(speakTimer);
      setTimeout(() => {{
        const u = new SpeechSynthesisUtterance(clean);
        const voices = window.speechSynthesis.getVoices() || [];
        const hasMl = /[\\u0D00-\\u0D7F]/.test(clean);
        const chosen = voices.find(v => hasMl ? v.lang.toLowerCase().startsWith('ml') : v.lang.toLowerCase().startsWith('en'));
        if (chosen) u.voice = chosen;
        u.lang = hasMl ? 'ml-IN' : 'en-US';
        u.onerror = () => clearInterval(speakTimer);
        u.onend = () => clearInterval(speakTimer);
        window.speechSynthesis.speak(u);
        speakTimer = setInterval(() => {{
          if (!window.speechSynthesis.speaking) {{ clearInterval(speakTimer); return; }}
          window.speechSynthesis.resume();
        }}, 4000);
      }}, 60);
    }}
    function getExtFromDataUrl(src) {{
      const m = /^data:image\\/([a-zA-Z0-9+.-]+);base64,/.exec(String(src || ''));
      if (!m) return 'png';
      return m[1].toLowerCase() === 'jpeg' ? 'jpg' : m[1].toLowerCase();
    }}
    function renderEmptyState() {{
      const box = document.getElementById('msgs');
      box.innerHTML = `
        <div class="empty-state">
          <h2>{APP_NAME} Ready</h2>
          <p>Direct answers, verified PIN/route checks, alarms, voice input, and instant image generation.</p>
          <div class="chips">
            <button class="chip" type="button" onclick="useChip('695562 pin code')">PIN Check</button>
            <button class="chip" type="button" onclick="useChip('Vellayambalam to Palode distance')">Route Check</button>
            <button class="chip" type="button" onclick="useChip('remind me at 10:30 PM revise notes')">Set Alarm</button>
            <button class="chip" type="button" onclick="useChip('/img kerala backwaters at dusk')">Generate Image</button>
          </div>
        </div>`;
    }}
    function useChip(text) {{
      document.getElementById('inp').value = text;
      document.getElementById('inp').focus();
    }}
    function renderErrorBubble(el, errMsg) {{
      el.className = 'msg ai';
      el.innerHTML = `<div>${{escapeHtml(errMsg)}}</div><div class="ai-footer"><button class="retry-btn" type="button">↻ Retry</button></div>`;
      el.querySelector('.retry-btn').onclick = () => {{
        if (!lastAttempt) return;
        document.getElementById('inp').value = lastAttempt.text || '';
        pendingImage = lastAttempt.img || null;
        sendMsg(new Event('submit'), Boolean(lastAttempt.forceImg));
      }};
    }}
    function renderAiBubble(el, msgObj) {{
      el.className = 'msg ai';
      const raw = String(msgObj.content || '');
      const imgSrc = msgObj.image_data || null;
      const html = (typeof marked !== 'undefined') ? marked.parse(raw) : `<pre>${{escapeHtml(raw)}}</pre>`;
      const imgHtml = imgSrc ? `<img src="${{imgSrc}}" alt="generated" />` : '';
      const dlHtml = imgSrc ? `<a class="dl-btn" href="${{imgSrc}}" download="amban-ai.${{getExtFromDataUrl(imgSrc)}}">⬇ Download</a>` : '';
      const prov = msgObj.provider ? `<span>[${{escapeHtml(msgObj.provider)}}]</span>` : '';
      const retryHtml = (msgObj.id && currentConv) ? `<button class="retry-btn" type="button" data-role="retry">↻ Retry</button>` : '';
      el.innerHTML = `${{html}}${{imgHtml}}<div class="ai-footer">${{prov}}${{dlHtml}}<button class="speak-btn" type="button">🔊 Speak</button>${{retryHtml}}</div>`;
      if (typeof hljs !== 'undefined') el.querySelectorAll('pre code').forEach(b => hljs.highlightElement(b));
      const speakBtn = el.querySelector('.speak-btn');
      if (speakBtn) speakBtn.onclick = () => speakText(raw);
      const retryBtn = el.querySelector('.retry-btn');
      if (retryBtn) {{
        retryBtn.onclick = async () => {{
          retryBtn.disabled = true;
          retryBtn.textContent = 'Retrying...';
          document.body.classList.add('thinking');
          try {{
            const res = await fetch(`/api/convs/${{currentConv}}/msgs/${{msgObj.id}}/retry`, {{ method: 'POST' }});
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || 'Retry failed');
            await openConv(currentConv);
          }} catch (err) {{
            renderErrorBubble(el, 'Retry failed: ' + err);
          }} finally {{
            document.body.classList.remove('thinking');
          }}
        }};
      }}
    }}
    function renderUserBubble(el, msgObj) {{
      el.className = 'msg user';
      el.innerHTML = '';
      if (msgObj.image_data) {{ const im = document.createElement('img'); im.src = msgObj.image_data; el.appendChild(im); }}
      const t = document.createElement('div');
      t.textContent = msgObj.content || '';
      el.appendChild(t);
      if (msgObj.id && currentConv) {{
        const foot = document.createElement('div');
        foot.className = 'user-footer';
        const editBtn = document.createElement('button');
        editBtn.type = 'button';
        editBtn.className = 'edit-btn';
        editBtn.textContent = '✎ Edit';
        editBtn.onclick = () => startEditUserMsg(el, msgObj);
        foot.appendChild(editBtn);
        el.appendChild(foot);
      }}
    }}
    function startEditUserMsg(el, msgObj) {{
      el.innerHTML = '';
      const ta = document.createElement('textarea');
      ta.className = 'edit-box';
      ta.value = msgObj.content || '';
      el.appendChild(ta);
      const foot = document.createElement('div');
      foot.className = 'user-footer';
      const saveBtn = document.createElement('button');
      saveBtn.type = 'button';
      saveBtn.className = 'dl-btn';
      saveBtn.textContent = 'Save & Resend';
      const cancelBtn = document.createElement('button');
      cancelBtn.type = 'button';
      cancelBtn.className = 'edit-btn';
      cancelBtn.textContent = 'Cancel';
      cancelBtn.onclick = () => renderUserBubble(el, msgObj);
      saveBtn.onclick = async () => {{
        const updated = ta.value.trim();
        if (!updated) return;
        saveBtn.disabled = true;
        saveBtn.textContent = 'Updating...';
        document.body.classList.add('thinking');
        try {{
          const res = await fetch(`/api/convs/${{currentConv}}/msgs/${{msgObj.id}}`, {{
            method: 'PUT',
            headers: {{'Content-Type': 'application/json'}},
            body: JSON.stringify({{message: updated}})
          }});
          const data = await res.json();
          if (!res.ok) throw new Error(data.detail || 'Edit failed');
          await openConv(currentConv);
          loadConvs();
        }} catch (err) {{
          renderUserBubble(el, msgObj);
          alert('Edit error: ' + err);
        }} finally {{
          document.body.classList.remove('thinking');
        }}
      }};
      foot.appendChild(cancelBtn);
      foot.appendChild(saveBtn);
      el.appendChild(foot);
      ta.focus();
    }}
    function compressDataUrl(dataUrl, maxW = 512, quality = 0.55) {{
      return new Promise(resolve => {{
        const img = new Image();
        img.onload = () => {{
          const scale = Math.min(1, maxW / (img.width || maxW));
          const c = document.createElement('canvas');
          c.width = Math.round((img.width || maxW) * scale);
          c.height = Math.round((img.height || maxW) * scale);
          c.getContext('2d').drawImage(img, 0, 0, c.width, c.height);
          resolve(c.toDataURL('image/jpeg', quality));
        }};
        img.onerror = () => resolve(dataUrl);
        img.src = dataUrl;
      }});
    }}
    function setImage(d) {{ pendingImage = d; const b = document.getElementById('previewBar'), i = document.getElementById('previewImg'); if (d) {{ i.src = d; b.style.display = 'flex'; }} else {{ i.src = ''; b.style.display = 'none'; }} }}
    function clearImage() {{ setImage(null); document.getElementById('fileInp').value = ''; }}
    function onFilePick(e) {{ const f = e.target.files && e.target.files[0]; if (!f) return; const r = new FileReader(); r.onload = async () => setImage(await compressDataUrl(r.result)); r.readAsDataURL(f); }}
    async function quickGenImage() {{
      const inp = document.getElementById('inp');
      const val = (inp.value || '').trim() || window.prompt('Ethu photo aanu undakkendathu?');
      if (!val) return;
      inp.value = val;
      sendMsg(new Event('submit'), true);
    }}
    async function loadTasks() {{
      try {{
        const res = await fetch('/api/tasks');
        const tasks = await res.json();
        const box = document.getElementById('taskList');
        box.innerHTML = '';
        const now = Date.now();
        tasks.forEach(tk => {{
          const row = document.createElement('div');
          row.className = 'task-row';
          const lbl = document.createElement('div');
          lbl.style.flex = '1';
          const timeStr = tk.due_at ? new Date(tk.due_at).toLocaleTimeString([], {{hour:'2-digit', minute:'2-digit'}}) : '';
          lbl.textContent = (timeStr ? `[${{timeStr}}] ` : '') + tk.title;
          const del = document.createElement('button');
          del.className = 'del-btn';
          del.textContent = '✕';
          del.onclick = async () => {{ await fetch(`/api/tasks/${{tk.id}}`, {{method:'DELETE'}}); loadTasks(); }};
          row.appendChild(lbl); row.appendChild(del); box.appendChild(row);
          if (tk.due_at && !triggeredTasks.has(tk.id)) {{
            const dueTs = Date.parse(tk.due_at);
            if (!Number.isNaN(dueTs) && now >= dueTs && (now - dueTs) < 120000) {{
              triggeredTasks.add(tk.id);
              playAlarmBeep();
              speakText('Alarm: ' + tk.title);
              if ('Notification' in window && Notification.permission === 'granted') {{
                new Notification('AMBAN.AI Alarm', {{body: tk.title}});
              }}
            }}
          }}
        }});
      }} catch (_) {{}}
    }}
    async function loadConvs() {{
      const res = await fetch('/api/convs'); const data = await res.json();
      const el = document.getElementById('list'); el.innerHTML = '';
      data.forEach(c => {{
        const row = document.createElement('div');
        row.className = 'conv-row' + (currentConv === c.id ? ' active' : '');
        const title = document.createElement('div'); title.className = 'conv-title'; title.textContent = c.title || 'Untitled';
        title.onclick = () => {{ openConv(c.id); closeSidebar(); }};
        const del = document.createElement('button'); del.className = 'del-btn'; del.textContent = 'Delete';
        del.onclick = async (e) => {{ e.stopPropagation(); await fetch(`/api/convs/${{c.id}}`, {{ method: 'DELETE' }}); if (currentConv === c.id) {{ currentConv = null; renderEmptyState(); }} loadConvs(); }};
        row.appendChild(title); row.appendChild(del); el.appendChild(row);
      }});
      updateNewChatVisibility();
    }}
    async function openConv(id) {{
      currentConv = id;
      const res = await fetch(`/api/convs/${{id}}/msgs`); const msgs = await res.json();
      hasMsgsInCurrent = msgs.length > 0;
      const box = document.getElementById('msgs'); box.innerHTML = '';
      if (!msgs.length) {{ renderEmptyState(); }}
      msgs.forEach(m => {{
        const d = document.createElement('div');
        if (m.role === 'user') {{ renderUserBubble(d, m); }}
        else {{ renderAiBubble(d, m); }}
        box.appendChild(d);
      }});
      box.scrollTop = box.scrollHeight; updateNewChatVisibility(); loadConvs();
    }}
    function newChat() {{ currentConv = null; hasMsgsInCurrent = false; renderEmptyState(); updateNewChatVisibility(); closeSidebar(); loadConvs(); }}
    async function postChatPayload(payload) {{ return fetch('/api/chat', {{ method: 'POST', headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify(payload) }}); }}
    async function sendMsg(e, forceImg = false) {{
      e.preventDefault();
      const inp = document.getElementById('inp'), sendBtn = document.getElementById('sendBtn');
      let text = inp.value.trim();
      const img = pendingImage;
      if (!text && !img) return;
      if (forceImg && !img && !text.toLowerCase().startsWith('/img ')) {{ text = '/img ' + text; }}
      lastAttempt = {{text, img, forceImg}};
      inp.value = ''; clearImage(); inp.disabled = true; sendBtn.disabled = true; hasMsgsInCurrent = true; updateNewChatVisibility();
      document.body.classList.add('thinking');
      const box = document.getElementById('msgs');
      if (box.querySelector('.empty-state')) box.innerHTML = '';
      const u = document.createElement('div');
      renderUserBubble(u, {{content: text || '[Image]', image_data: img}});
      box.appendChild(u);
      const loader = document.createElement('div'); loader.className = 'msg ai'; loader.textContent = 'Thinking...'; box.appendChild(loader);
      box.scrollTop = box.scrollHeight;
      try {{
        let res = await postChatPayload({{conv_id: currentConv, message: text, image_data: img}});
        if (res.status === 404 && currentConv) {{ currentConv = null; res = await postChatPayload({{conv_id: null, message: text, image_data: img}}); }}
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Error');
        currentConv = data.conv_id || currentConv;
        if (currentConv) {{ await openConv(currentConv); }}
        else {{ renderAiBubble(loader, {{id: data.assistant_msg_id, content: data.reply || 'Done', provider: data.provider, image_data: data.generated_image || null}}); }}
        loadConvs();
        loadTasks();
      }} catch (err) {{
        const msg = String(err || '');
        const textErr = msg.includes('Failed to fetch') ? 'Server waking up. 10-20s kazhinju വീണ്ടും അയക്കുക.' : 'Error: ' + msg;
        renderErrorBubble(loader, textErr);
      }} finally {{
        document.body.classList.remove('thinking');
        inp.disabled = false; sendBtn.disabled = false; inp.focus(); box.scrollTop = box.scrollHeight;
      }}
    }}
    renderEmptyState();
    loadConvs();
    loadTasks();
    setInterval(loadTasks, 20000);
  </script>
</body>
</html>
"""


@app.get("/api/convs")
def list_convs():
    cleanup_old_chats()
    conn = db()
    rows = conn.execute("SELECT id, title FROM convs ORDER BY created_at DESC LIMIT 40").fetchall()
    conn.close()
    return [{"id": _row_val(r, "id"), "title": _row_val(r, "title")} for r in rows]


@app.delete("/api/convs/{conv_id}")
def delete_conv(conv_id: str):
    conn = db()
    conn.execute("DELETE FROM msgs WHERE conv_id = ?", (conv_id,))
    conn.execute("DELETE FROM convs WHERE id = ?", (conv_id,))
    conn.commit()
    conn.close()
    return {"ok": True}


@app.get("/api/convs/{conv_id}/msgs")
def get_msgs(conv_id: str):
    conn = db()
    rows = conn.execute(
        "SELECT id, role, content, provider, image_data FROM msgs WHERE conv_id = ? ORDER BY created_at ASC",
        (conv_id,),
    ).fetchall()
    conn.close()
    return [
        {
            "id": _row_val(r, "id"),
            "role": _row_val(r, "role"),
            "content": _row_val(r, "content"),
            "provider": _row_val(r, "provider"),
            "image_data": _row_val(r, "image_data"),
        }
        for r in rows
    ]


@app.post("/api/convs/{conv_id}/msgs/{msg_id}/retry")
async def retry_msg(conv_id: str, msg_id: str):
    conn = db()
    ai_row = conn.execute(
        "SELECT id, role, image_data, created_at FROM msgs WHERE id = ? AND conv_id = ?",
        (msg_id, conv_id),
    ).fetchone()
    if not ai_row or _row_val(ai_row, "role") != "assistant":
        conn.close()
        raise HTTPException(404, "Assistant message not found")

    ai_ts = _row_val(ai_row, "created_at")
    prev_user = conn.execute(
        "SELECT content, image_data FROM msgs WHERE conv_id = ? AND role = 'user' AND created_at <= ? ORDER BY created_at DESC LIMIT 1",
        (conv_id, ai_ts),
    ).fetchone()
    user_text = _row_val(prev_user, "content", "") if prev_user else ""
    user_img = (_row_val(prev_user, "image_data") if prev_user else None) or None

    img_prompt = wants_image_gen(user_text) if not user_img else None
    if img_prompt or (_row_val(ai_row, "image_data") and not user_img):
        prompt_to_use = img_prompt or user_text or "kerala sunset"
        try:
            gen_img, provider = await generate_free_image(prompt_to_use)
            reply = f"Generated: **{prompt_to_use}**"
            conn.execute(
                "UPDATE msgs SET content = ?, provider = ?, image_data = ? WHERE id = ?",
                (reply, provider, gen_img, msg_id),
            )
            conn.commit()
            conn.close()
            return {"ok": True, "reply": reply, "provider": provider, "generated_image": gen_img}
        except Exception as e:
            conn.commit()
            conn.close()
            raise HTTPException(502, f"Retry image failed: {e}")

    try:
        reply, provider = await run_chat_turn(conn, conv_id, user_text, user_img)
    except Exception as e:
        conn.commit()
        conn.close()
        raise HTTPException(502, str(e))

    conn.execute(
        "UPDATE msgs SET content = ?, provider = ?, image_data = NULL WHERE id = ?",
        (reply, provider, msg_id),
    )
    conn.commit()
    conn.close()
    return {"ok": True, "reply": reply, "provider": provider}


@app.put("/api/convs/{conv_id}/msgs/{msg_id}")
async def edit_msg(conv_id: str, msg_id: str, req: EditMsgIn):
    new_text = (req.message or "").strip()
    if not new_text:
        raise HTTPException(400, "Message required")
    conn = db()
    target = conn.execute(
        "SELECT id, role, image_data, created_at FROM msgs WHERE id = ? AND conv_id = ?",
        (msg_id, conv_id),
    ).fetchone()
    if not target or _row_val(target, "role") != "user":
        conn.close()
        raise HTTPException(404, "User message not found")

    target_ts = _row_val(target, "created_at")
    img_data = _row_val(target, "image_data") or None

    conn.execute("DELETE FROM msgs WHERE conv_id = ? AND created_at > ?", (conv_id, target_ts))
    conn.execute("UPDATE msgs SET content = ? WHERE id = ?", (new_text, msg_id))

    first_row = conn.execute(
        "SELECT id FROM msgs WHERE conv_id = ? ORDER BY created_at ASC LIMIT 1",
        (conv_id,),
    ).fetchone()
    if first_row and _row_val(first_row, "id") == msg_id:
        conn.execute("UPDATE convs SET title = ? WHERE id = ?", (new_text[:35], conv_id))

    img_prompt = wants_image_gen(new_text) if not img_data else None
    if img_prompt:
        try:
            gen_img, provider = await generate_free_image(img_prompt)
            reply = f"Generated: **{img_prompt}**"
            ai_id = str(uuid.uuid4())
            conn.execute(
                "INSERT INTO msgs (id, conv_id, role, content, provider, image_data, created_at) VALUES (?, ?, 'assistant', ?, ?, ?, ?)",
                (ai_id, conv_id, reply, provider, gen_img, datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
            conn.close()
            return {"ok": True, "conv_id": conv_id, "assistant_msg_id": ai_id, "reply": reply, "provider": provider, "generated_image": gen_img}
        except Exception as e:
            conn.commit()
            conn.close()
            raise HTTPException(502, f"Image generation failed: {e}")

    try:
        reply, provider = await run_chat_turn(conn, conv_id, new_text, img_data)
    except Exception as e:
        conn.commit()
        conn.close()
        raise HTTPException(502, str(e))

    ai_id = str(uuid.uuid4())
    conn.execute(
        "INSERT INTO msgs (id, conv_id, role, content, provider, image_data, created_at) VALUES (?, ?, 'assistant', ?, ?, NULL, ?)",
        (ai_id, conv_id, reply, provider, datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    conn.close()
    return {"ok": True, "conv_id": conv_id, "assistant_msg_id": ai_id, "reply": reply, "provider": provider}


@app.post("/api/chat")
async def chat(req: ChatIn):
    global CACHED_GROQ_MODEL
    now = datetime.now(timezone.utc).isoformat()
    save_memory_if_explicit(req.message)

    reminder = parse_reminder_from_text(req.message) if not req.image_data else None
    task_note = ""
    if reminder:
        title_t, due_iso = reminder
        t_conn = db()
        t_conn.execute(
            "INSERT INTO tasks (id, title, due_at, done, created_at) VALUES (?, ?, ?, 0, ?)",
            (str(uuid.uuid4()), title_t, due_iso, now),
        )
        t_conn.commit()
        t_conn.close()
        task_note = f"Saved reminder: **{title_t}**" + (f" at `{due_iso[11:16]}` IST." if due_iso else ".")

    conn = db()
    conv_id = req.conv_id or str(uuid.uuid4())
    title = (req.message or "Photo search")[:35]
    conn.execute(
        "INSERT INTO convs (id, title, summary, created_at) VALUES (?, ?, '', ?) ON CONFLICT (id) DO NOTHING" if conn.is_pg else "INSERT OR IGNORE INTO convs (id, title, summary, created_at) VALUES (?, ?, '', ?)",
        (conv_id, title, now),
    )
    user_id = str(uuid.uuid4())
    conn.execute(
        "INSERT INTO msgs (id, conv_id, role, content, provider, image_data, created_at) VALUES (?, ?, 'user', ?, NULL, ?, ?)",
        (user_id, conv_id, req.message, req.image_data, now),
    )

    img_prompt = wants_image_gen(req.message) if not req.image_data else None
    if img_prompt:
        try:
            gen_img, provider = await generate_free_image(img_prompt)
            reply = f"Generated: **{img_prompt}**"
            ai_id = str(uuid.uuid4())
            conn.execute(
                "INSERT INTO msgs (id, conv_id, role, content, provider, image_data, created_at) VALUES (?, ?, 'assistant', ?, ?, ?, ?)",
                (ai_id, conv_id, reply, provider, gen_img, datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
            conn.close()
            return {"conv_id": conv_id, "user_msg_id": user_id, "assistant_msg_id": ai_id, "reply": reply, "provider": provider, "generated_image": gen_img}
        except Exception as e:
            conn.commit()
            conn.close()
            raise HTTPException(502, f"Image generation failed: {e}")

    try:
        reply, provider = await run_chat_turn(conn, conv_id, req.message, req.image_data)
        if task_note:
            reply = f"{task_note}\n\n{reply}"
    except Exception as e:
        CACHED_GROQ_MODEL = None
        conn.commit()
        conn.close()
        raise HTTPException(502, str(e))

    ai_id = str(uuid.uuid4())
    conn.execute(
        "INSERT INTO msgs (id, conv_id, role, content, provider, image_data, created_at) VALUES (?, ?, 'assistant', ?, ?, NULL, ?)",
        (ai_id, conv_id, reply, provider, datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    conn.close()
    return {"conv_id": conv_id, "user_msg_id": user_id, "assistant_msg_id": ai_id, "reply": reply, "provider": provider}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
