import asyncio
import base64
import hashlib
import os
import re
import sqlite3
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel

try:
    import psycopg
    from psycopg.rows import dict_row
except Exception:
    psycopg = None
    dict_row = None

BASE_DIR = Path(__file__).parent
ENV_PATH = BASE_DIR / ".env"


def clean_secret(val: str | None) -> str:
    s = (val or "").strip()
    if len(s) >= 2 and ((s[0] == s[-1] == '"') or (s[0] == s[-1] == "'")):
        s = s[1:-1].strip()
    return re.sub(r"[\r\n\t]+", "", s).strip()


if ENV_PATH.exists():
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), clean_secret(v))

DATABASE_URL = clean_secret(os.getenv("DATABASE_URL"))
USE_PG = bool(DATABASE_URL and psycopg is not None)
DB_PATH = Path(clean_secret(os.getenv("DB_PATH")) or str(BASE_DIR / "bridgechat.db"))
RETENTION_DAYS = int(clean_secret(os.getenv("RETENTION_DAYS")) or "2")
HF_TOKEN = clean_secret(os.getenv("HF_TOKEN"))
HF_IMAGE_MODEL = clean_secret(os.getenv("HF_IMAGE_MODEL")) or "black-forest-labs/FLUX.1-schnell"
POLLINATIONS_KEY = clean_secret(os.getenv("POLLINATIONS_API_KEY"))
APP_NAME = "AMBAN.AI"

BLOCKED_GEMINI = ("tts", "audio", "imagen", "veo", "embedding", "live", "native-audio")
GROQ_SAFE_MODELS = ("llama-3.3-70b-versatile", "llama-3.1-8b-instant")
WEATHER_WORDS = (
    "weather",
    "whether",
    "mazha",
    "rain",
    "temp",
    "temperature",
    "choodu",
    "humidity",
    "forecast",
)
NEWS_FEEDS = [
    ("Onmanorama", "https://www.onmanorama.com/news/kerala.rss"),
    ("The Hindu", "https://www.thehindu.com/news/national/feeder/default.rss"),
]

CACHED_GEMINI_MODELS: list[str] = []
CACHED_GEMINI_TS = 0.0
CACHED_GROQ_MODEL: str | None = None
CACHED_GROQ_MODELS_LIST: list[str] = []
CACHED_GROQ_TS = 0.0
LAST_CLEANUP_TS = 0.0
CLEANUP_INTERVAL_SEC = 6 * 3600

WEATHER_CACHE: dict[str, tuple[float, str]] = {}
WEATHER_CACHE_TTL_SEC = 300
NEWS_CACHE: tuple[float, str] | None = None
NEWS_CACHE_TTL_SEC = 300

IMAGE_CACHE: dict[str, tuple[float, str, str]] = {}
IMAGE_CACHE_TTL_SEC = 1800
IMAGE_CACHE_MAX = 24
_SQLITE_LOCK = threading.Lock()
_SQLITE_CONN: sqlite3.Connection | None = None
HTTP_CLIENT: httpx.AsyncClient | None = None

ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
REPEAT_LOOP_RE = re.compile(r"(.{2,12})\1{4,}")
PIN_RE = re.compile(r"\b([1-9][0-9]{5})\b")


def build_http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(22.0, connect=5.0),
        limits=httpx.Limits(max_connections=30, max_keepalive_connections=15),
        follow_redirects=True,
        trust_env=False,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global HTTP_CLIENT
    HTTP_CLIENT = build_http_client()
    try:
        yield
    finally:
        if HTTP_CLIENT is not None:
            await HTTP_CLIENT.aclose()
            HTTP_CLIENT = None


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_http() -> httpx.AsyncClient:
    if HTTP_CLIENT is None:
        return build_http_client()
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
        try:
            self.conn.close()
        except Exception:
            pass


def _sqlite_conn() -> DBConn:
    global _SQLITE_CONN
    with _SQLITE_LOCK:
        if _SQLITE_CONN is None:
            conn = sqlite3.connect(DB_PATH, timeout=6, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            _SQLITE_CONN = conn
        return DBConn(_SQLITE_CONN, False)


def db() -> DBConn:
    if USE_PG:
        try:
            conn = psycopg.connect(DATABASE_URL, row_factory=dict_row, connect_timeout=4)
            return DBConn(conn, True)
        except Exception:
            return _sqlite_conn()
    return _sqlite_conn()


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
    try:
        conn = db()
        conn.execute("CREATE TABLE IF NOT EXISTS convs (id TEXT PRIMARY KEY, title TEXT, summary TEXT, created_at TEXT)")
        conn.execute("CREATE TABLE IF NOT EXISTS msgs (id TEXT PRIMARY KEY, conv_id TEXT, role TEXT, content TEXT, provider TEXT, image_data TEXT, created_at TEXT)")
        conn.execute("CREATE TABLE IF NOT EXISTS memories (id TEXT PRIMARY KEY, fact TEXT, updated_at TEXT)")
        conn.execute("CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, title TEXT, due_at TEXT, done INTEGER DEFAULT 0, created_at TEXT)")
        conn.commit()
        conn.close()
    except Exception:
        pass


def cleanup_old_chats(force: bool = False):
    global LAST_CLEANUP_TS
    now_ts = time.monotonic()
    if not force and (now_ts - LAST_CLEANUP_TS) < CLEANUP_INTERVAL_SEC:
        return
    LAST_CLEANUP_TS = now_ts
    cutoff_iso = (datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS)).isoformat()
    try:
        conn = db()
        conn.execute("DELETE FROM msgs WHERE conv_id IN (SELECT id FROM convs WHERE created_at < ?)", (cutoff_iso,))
        conn.execute("DELETE FROM convs WHERE created_at < ?", (cutoff_iso,))
        conn.commit()
        conn.close()
    except Exception:
        pass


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


def normalize_query_typos(text: str) -> str:
    s = (text or "").strip()
    replacements = {
        r"\bindean\b": "Indian",
        r"\bleatast\b": "latest",
        r"\banthanu\b": "what is",
        r"\baranu\b": "who is",
        r"\bpresedent\b": "president",
        r"\bavathi\b": "holiday",
    }
    for pat, rep in replacements.items():
        s = re.sub(pat, rep, s, flags=re.IGNORECASE)
    return s


def _is_chat_gemini_model(name: str) -> bool:
    low = (name or "").lower()
    return bool(low) and not any(b in low for b in BLOCKED_GEMINI)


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
    if len(lines) >= 6 and len(set(lines)) <= max(1, len(lines) // 4):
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
        "generate image of ",
        "generate image ",
        "create image of ",
        "create image ",
        "draw a ",
        "draw an ",
        "draw ",
        "make a photo of ",
        "make an image of ",
        "photo of ",
        "image of ",
        "picture of ",
        "photo undakku ",
        "chithram undakku ",
        "padam varakku ",
    )
    for prefix in prefixes:
        if low.startswith(prefix):
            return t[len(prefix) :].strip()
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


def weather_desc(code) -> str:
    mapping = {
        0: "Clear sky",
        1: "Mainly clear",
        2: "Partly cloudy",
        3: "Overcast",
        45: "Foggy",
        51: "Light drizzle",
        61: "Light rain",
        63: "Moderate rain",
        65: "Heavy rain",
        80: "Rain showers",
        95: "Thunderstorm",
    }
    try:
        return mapping.get(int(code), f"Code {code}")
    except Exception:
        return "Unknown"


def is_weather_query(text: str) -> bool:
    low = (text or "").lower()
    return any(w in low for w in WEATHER_WORDS)


def extract_weather_place(text: str) -> str:
    low = (text or "").lower()
    if "tvm" in low or "trivandrum" in low or "thiruvananthapuram" in low:
        return "Thiruvananthapuram"
    m = re.search(r"\b(?:in|at|of|for)\s+([a-zA-Z]{3,30})\b", text or "", re.IGNORECASE)
    if m:
        cand = m.group(1).strip()
        if cand.lower() not in ("tvm", "kerala", "india", "now", "today", "ippo"):
            return cand
    for city in ("nedumangad", "kochi", "ernakulam", "kozhikode", "thrissur", "kollam", "alappuzha", "kannur", "palakkad", "kottayam"):
        if city in low:
            return city.title()
    return "Thiruvananthapuram"


async def geocode_weather_place(place: str) -> tuple[float, float, str] | None:
    if place.lower() == "thiruvananthapuram":
        return (8.5241, 76.9366, "Thiruvananthapuram, Kerala")
    client = get_http()
    try:
        r = await client.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": place, "count": 1, "language": "en", "format": "json"},
            timeout=3.5,
        )
        r.raise_for_status()
        res = r.json().get("results") or []
        if not res:
            return None
        top = res[0]
        label = ", ".join(x for x in (top.get("name"), top.get("admin1")) if x)
        return float(top["latitude"]), float(top["longitude"]), label or place
    except Exception:
        return None


async def fetch_wttr_backup(place: str) -> str | None:
    client = get_http()
    try:
        r = await client.get(f"https://wttr.in/{quote(place)}?format=j1", timeout=5.5)
        r.raise_for_status()
        cur = ((r.json().get("current_condition") or [{}])[0])
        if "temp_C" not in cur:
            return None
        desc = (((cur.get("weatherDesc") or [{}])[0]).get("value")) or "Live"
        return (
            f"📍 {place} (wttr.in)\n"
            f"• Condition: {desc}\n"
            f"• Temp: {cur.get('temp_C')}°C (Feels {cur.get('FeelsLikeC')}°C)\n"
            f"• Humidity: {cur.get('humidity')}%\n"
            f"• Rain: {cur.get('precipMM')} mm\n"
            f"• Wind: {cur.get('windspeedKmph')} km/h"
        )
    except Exception:
        return None


async def get_direct_weather_reply(user_message: str) -> str:
    place = extract_weather_place(user_message)
    key = place.lower()
    now = time.monotonic()
    cached = WEATHER_CACHE.get(key)
    if cached and (now - cached[0]) < WEATHER_CACHE_TTL_SEC:
        return cached[1]

    coords = await geocode_weather_place(place)
    if coords:
        lat, lon, label = coords
        client = get_http()
        try:
            r = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
                    "timezone": "Asia/Kolkata",
                },
                timeout=3.5,
            )
            r.raise_for_status()
            cur = r.json().get("current") or {}
            if "temperature_2m" in cur:
                desc = weather_desc(cur.get("weather_code"))
                out = (
                    f"📍 {label}\n"
                    f"• Condition: {desc}\n"
                    f"• Temp: {cur.get('temperature_2m')}°C (Feels {cur.get('apparent_temperature')}°C)\n"
                    f"• Humidity: {cur.get('relative_humidity_2m')}%\n"
                    f"• Rain: {cur.get('precipitation')} mm\n"
                    f"• Wind: {cur.get('wind_speed_10m')} km/h"
                )
                WEATHER_CACHE[key] = (now, out)
                return out
        except Exception:
            pass

    backup = await fetch_wttr_backup(place)
    if backup:
        WEATHER_CACHE[key] = (now, backup)
        return backup

    return f"Live weather feed for {place} is temporarily unreachable right now; please retry."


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
        r"(.+?)\s+(?:to|->|-)\s+(.+?)(?:\s+(?:distance|km|route|dhooram|dhoooram|travel|povan))?$",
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
        return f"Verified Route: unavailable. Open Google Maps: {maps_fallback}"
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
            return f"Verified Route: unavailable. Open Google Maps: {maps_url}"
        km = routes[0]["distance"] / 1000.0
        car_min = routes[0]["duration"] / 60.0
        return (
            f"Verified Route ({name1} -> {name2}): ~{km:.1f} km, driving ~{car_min:.0f} min.\n"
            f"Google Maps: {maps_url}"
        )
    except Exception:
        return f"Verified Route: unavailable. Open Google Maps: {maps_url}"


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


def is_news_query(text: str) -> bool:
    low = normalize_query_typos(text or "").lower()
    return any(k in low for k in ("news", "latest", "headlines", "today", "vartha", "current affairs", "holiday"))


def wants_web_search(text: str) -> bool:
    low = normalize_query_typos(text or "").lower()
    keys = (
        "search",
        "latest",
        "news",
        "price",
        "score",
        "today",
        "current",
        "who is",
        "what is",
        "president",
        "prime minister",
        "chief minister",
        "governor",
        "holiday",
        "college",
        "exam date",
        "notification",
        "syllabus",
    )
    return any(k in low for k in keys)


async def fetch_rss_news(limit: int = 6) -> str:
    global NEWS_CACHE
    now = time.monotonic()
    if NEWS_CACHE and (now - NEWS_CACHE[0]) < NEWS_CACHE_TTL_SEC:
        return NEWS_CACHE[1]
    client = get_http()
    items: list[str] = []
    for source, url in NEWS_FEEDS:
        try:
            r = await client.get(url, timeout=4.5)
            r.raise_for_status()
            root = ET.fromstring(r.text)
            for item in root.findall(".//item")[:limit]:
                title = (item.findtext("title") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()
                if title:
                    items.append(f"[{source}] {title}" + (f" ({pub[:16]})" if pub else ""))
        except Exception:
            continue
    out = "\n".join(items[:10])
    if out:
        NEWS_CACHE = (now, out)
    return out


async def fetch_google_news_search(query: str, limit: int = 5) -> str:
    norm = normalize_query_typos(query)
    q = quote(f"{norm} Kerala" if "kerala" not in norm.lower() else norm)
    url = f"https://news.google.com/rss/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en"
    client = get_http()
    try:
        r = await client.get(url, timeout=5.0)
        r.raise_for_status()
        root = ET.fromstring(r.text)
        lines = []
        for item in root.findall(".//item")[:limit]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            if title:
                lines.append(f"- {title} ({pub[:16]}) {link}".strip())
        return "\n".join(lines)
    except Exception:
        return ""


async def fetch_wiki_summary(query: str) -> str:
    norm = normalize_query_typos(query)
    low = norm.lower()
    if "president" in low and "india" in low:
        wiki_title = "President_of_India"
    elif "prime minister" in low and "india" in low:
        wiki_title = "Prime_Minister_of_India"
    elif "chief minister" in low and "kerala" in low:
        wiki_title = "Chief_Minister_of_Kerala"
    else:
        wiki_title = quote(norm[:120])
    client = get_http()
    try:
        r = await client.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{wiki_title}",
            headers={"User-Agent": "AMBAN-AI/1.0"},
            timeout=4.0,
        )
        if r.status_code != 200:
            return ""
        data = r.json()
        extract = (data.get("extract") or "").strip()
        title = (data.get("title") or "").strip()
        return f"Wikipedia ({title}): {extract[:550]}" if extract else ""
    except Exception:
        return ""


async def fetch_ddg_search(query: str) -> str:
    q = normalize_query_typos(query).strip()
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
        return "\n".join(parts)[:800]
    except Exception:
        return ""


async def get_gemini_candidates(key: str, force_refresh: bool = False) -> list[str]:
    global CACHED_GEMINI_MODELS, CACHED_GEMINI_TS
    now = time.monotonic()
    forced = clean_secret(os.getenv("GEMINI_MODEL")).removeprefix("models/")
    defaults = [
        "gemini-2.5-flash",
        "gemini-2.0-flash-lite",
        "gemini-2.0-flash",
        "gemini-flash-latest",
    ]
    if force_refresh or not CACHED_GEMINI_MODELS or (now - CACHED_GEMINI_TS) > 1800:
        client = get_http()
        discovered: list[str] = []
        try:
            r = await client.get(
                "https://generativelanguage.googleapis.com/v1beta/models",
                params={"key": key},
                timeout=4.5,
            )
            r.raise_for_status()
            models = r.json().get("models", [])
            discovered = [
                m.get("name", "").removeprefix("models/")
                for m in models
                if m.get("name")
                and _is_chat_gemini_model(m.get("name", ""))
                and "generateContent" in m.get("supportedGenerationMethods", [])
            ]
        except Exception:
            discovered = []

        ordered: list[str] = []
        if forced and _is_chat_gemini_model(forced):
            ordered.append(forced)
        for p in defaults:
            if (not discovered or p in discovered) and p not in ordered:
                ordered.append(p)
        for d in discovered:
            if "flash" in d and d not in ordered:
                ordered.append(d)
        if not ordered:
            ordered = defaults
        CACHED_GEMINI_MODELS = ordered[:4]
        CACHED_GEMINI_TS = now
    return CACHED_GEMINI_MODELS


async def discover_groq_models(key: str, force_refresh: bool = False) -> list[str]:
    global CACHED_GROQ_MODELS_LIST, CACHED_GROQ_TS
    now = time.monotonic()
    if not force_refresh and CACHED_GROQ_MODELS_LIST and (now - CACHED_GROQ_TS) < 1800:
        return CACHED_GROQ_MODELS_LIST
    client = get_http()
    found: list[str] = []
    try:
        r = await client.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {key}"},
            timeout=5.0,
        )
        r.raise_for_status()
        data = r.json().get("data") or []
        ids = [m.get("id", "") for m in data if isinstance(m, dict) and m.get("id")]
        preferred = (
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "llama3-70b-8192",
            "llama3-8b-8192",
        )
        for p in preferred:
            if p in ids and p not in found:
                found.append(p)
        for mid in ids:
            low = mid.lower()
            if ("llama" in low or "qwen" in low or "deepseek" in low) and "guard" not in low and "whisper" not in low and mid not in found:
                found.append(mid)
    except Exception:
        found = list(GROQ_SAFE_MODELS)
    CACHED_GROQ_MODELS_LIST = found[:4] or list(GROQ_SAFE_MODELS)
    CACHED_GROQ_TS = now
    return CACHED_GROQ_MODELS_LIST


async def pick_groq_models(key: str, force_refresh: bool = False) -> list[str]:
    global CACHED_GROQ_MODEL
    forced = clean_secret(os.getenv("GROQ_MODEL"))
    models: list[str] = []
    if forced and "gemma2" not in forced and not force_refresh:
        models.append(forced)
    if CACHED_GROQ_MODEL and "gemma2" not in CACHED_GROQ_MODEL and CACHED_GROQ_MODEL not in models and not force_refresh:
        models.append(CACHED_GROQ_MODEL)
    for m in GROQ_SAFE_MODELS:
        if m not in models:
            models.append(m)
    if force_refresh:
        for m in await discover_groq_models(key, force_refresh=True):
            if m not in models:
                models.append(m)
    return models[:4]


async def ask_gemini(prompt: str, system: str, image_data: str | None = None) -> tuple[str, str]:
    key = clean_secret(os.getenv("GEMINI_API_KEY"))
    if not key:
        raise RuntimeError("Missing GEMINI_API_KEY")
    candidates = await get_gemini_candidates(key)
    parts = [{"text": prompt}]
    mime, raw = parse_data_url(image_data)
    if mime and raw:
        parts.append({"inline_data": {"mime_type": mime, "data": base64.b64encode(raw).decode("ascii")}})
    payload = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"parts": parts}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 2048},
    }
    client = get_http()
    last_err = ""
    for idx, model in enumerate(candidates):
        model = clean_secret(model).removeprefix("models/")
        if not _is_chat_gemini_model(model):
            continue
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        try:
            r = await client.post(url, params={"key": key}, json=payload, timeout=12.0)
            if r.status_code in (400, 404, 429, 503):
                last_err = f"{model}: HTTP {r.status_code}"
                if r.status_code in (429, 503):
                    await asyncio.sleep(0.5)
                if r.status_code == 404 and idx == 0:
                    candidates = await get_gemini_candidates(key, force_refresh=True)
                continue
            r.raise_for_status()
            data = r.json()
            c_parts = (((data.get("candidates") or [{}])[0]).get("content") or {}).get("parts") or []
            reply = clean_ai_reply("".join(p.get("text", "") for p in c_parts if isinstance(p, dict)))
            if not reply or has_repetition_loop(reply):
                last_err = f"{model}: empty/repetition"
                continue
            if model in CACHED_GEMINI_MODELS:
                CACHED_GEMINI_MODELS.remove(model)
                CACHED_GEMINI_MODELS.insert(0, model)
            return reply, f"gemini:{model}"
        except Exception as e:
            last_err = f"{model}: {type(e).__name__}"
            continue
    raise RuntimeError(last_err or "All Gemini models failed")


async def ask_groq(prompt: str, system: str, has_image: bool = False) -> tuple[str, str]:
    global CACHED_GROQ_MODEL
    if has_image:
        raise RuntimeError("Groq text fallback skipped for image input")
    key = clean_secret(os.getenv("GROQ_API_KEY"))
    if not key:
        raise RuntimeError("Missing GROQ_API_KEY")
    models = await pick_groq_models(key, force_refresh=False)
    client = get_http()
    last_err = ""
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    refreshed = False

    while True:
        for model in models:
            model = clean_secret(model)
            try:
                r = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers=headers,
                    json={
                        "model": model,
                        "temperature": 0.25,
                        "max_tokens": 2048,
                        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                    },
                    timeout=12.0,
                )
                if r.status_code in (400, 404, 429, 503):
                    last_err = f"{model}: HTTP {r.status_code}"
                    if CACHED_GROQ_MODEL == model:
                        CACHED_GROQ_MODEL = None
                    if r.status_code in (429, 503):
                        await asyncio.sleep(0.4)
                    continue
                r.raise_for_status()
                reply = clean_ai_reply(r.json()["choices"][0]["message"]["content"])
                if not reply or looks_arabic_heavy(reply) or has_repetition_loop(reply):
                    last_err = f"{model}: quality check failed"
                    continue
                CACHED_GROQ_MODEL = model
                return reply, f"groq:{model}"
            except Exception as e:
                last_err = f"{model}: {type(e).__name__}"
                continue
        if not refreshed:
            refreshed = True
            models = await pick_groq_models(key, force_refresh=True)
            continue
        break
    raise RuntimeError(last_err or "All Groq models failed")


async def generate(prompt: str, system: str, image_data: str | None = None):
    errors = []
    for name, fn in (
        ("gemini", lambda p, s: ask_gemini(p, s, image_data)),
        ("groq", lambda p, s: ask_groq(p, s, bool(image_data))),
    ):
        try:
            return await fn(prompt, system)
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {e}")
    raise RuntimeError(" | ".join(errors))


async def generate_hf_image(prompt: str) -> tuple[str, str]:
    if not HF_TOKEN:
        raise RuntimeError("Missing HF_TOKEN")
    client = get_http()
    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Accept": "image/png"}
    url = f"https://router.huggingface.co/hf-inference/models/{HF_IMAGE_MODEL}"
    r = await client.post(url, headers=headers, json={"inputs": prompt}, timeout=28.0)
    r.raise_for_status()
    ctype = (r.headers.get("content-type") or "image/png").split(";")[0]
    b64 = base64.b64encode(r.content).decode("ascii")
    return f"data:{ctype};base64,{b64}", "hf-flux"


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
            errors.append(f"hf: {e}")

    encoded = quote(refined[:300])
    endpoints = [
        f"https://gen.pollinations.ai/image/{encoded}?model=flux&width=768&height=768&nologo=true",
        f"https://image.pollinations.ai/prompt/{encoded}?model=flux&width=768&height=768&nologo=true",
    ]
    headers = {"Authorization": f"Bearer {POLLINATIONS_KEY}"} if POLLINATIONS_KEY else {}
    client = get_http()
    for url in endpoints:
        try:
            r = await client.get(url, headers=headers, timeout=16.0)
            r.raise_for_status()
            ctype = (r.headers.get("content-type") or "image/jpeg").split(";")[0]
            b64 = base64.b64encode(r.content).decode("ascii")
            data_url = f"data:{ctype};base64,{b64}"
            _cache_image(cache_key, data_url, "pollinations")
            return data_url, "pollinations"
        except Exception as e:
            errors.append(f"pollinations: {e}")
    raise RuntimeError(" | ".join(errors))


def save_memory_if_explicit(message: str):
    m = (message or "").strip()
    low = m.lower()
    if any(k in low for k in ("remember ", "ormikkuka ", "ente exam ", "my exam ", "i am preparing ")):
        try:
            conn = db()
            conn.execute(
                "INSERT INTO memories (id, fact, updated_at) VALUES (?, ?, ?)",
                (str(uuid.uuid4()), m[:240], datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
            conn.close()
        except Exception:
            pass


def get_memories() -> str:
    try:
        conn = db()
        rows = conn.execute("SELECT fact FROM memories ORDER BY updated_at DESC LIMIT 6").fetchall()
        conn.close()
        return "\n".join(f"- {_row_val(r, 'fact')}" for r in rows)
    except Exception:
        return ""


def build_system_prompt() -> str:
    ist_now = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A, %d %B %Y, %I:%M %p IST")
    return (
        f"You are {APP_NAME}, an accurate exam-prep, coding, and bridge-AI collaborator for Uthaman. "
        f"Current time: {ist_now}. Location: Thiruvananthapuram, Kerala, India. "
        "Rules: 1) When Live context has RSS news, Google News, Wikipedia, or search results, answer directly from them with sources/dates; do not refuse. "
        "2) Never invent fake PIN codes, routes, prices, or weather. "
        "3) Put URLs on their own line without backticks or quotes so they stay tappable. "
        "4) Put code inside triple backticks ```lang ... ``` cleanly. "
        "5) Reply in natural Malayalam, Manglish, or English with zero filler."
    )


async def run_chat_turn(conn: DBConn, conv_id: str, user_message: str, image_data: str | None) -> tuple[str, str]:
    normalized_msg = normalize_query_typos(user_message or "")
    summary = ""
    recent = []
    try:
        row = conn.execute("SELECT summary FROM convs WHERE id = ?", (conv_id,)).fetchone()
        summary = sanitize_summary(_row_val(row, "summary"))
        recent = conn.execute(
            "SELECT role, content FROM msgs WHERE conv_id = ? ORDER BY created_at DESC LIMIT 8",
            (conv_id,),
        ).fetchall()
        recent = list(reversed(recent))
    except Exception:
        recent = []

    live_ctx = []
    pins = PIN_RE.findall(normalized_msg)
    if pins:
        live_ctx.append(await fetch_pincode_info(pins[0]))
    elif any(k in normalized_msg.lower() for k in ("pin code", "pincode", "post office")):
        m_po = re.search(r"(?:pin\s*code|pincode|post\s*office)\s*(?:of|for)?\s*([a-zA-Z\s]{3,40})", normalized_msg, re.IGNORECASE)
        if m_po:
            po_info = await fetch_postoffice_by_name(m_po.group(1))
            if po_info:
                live_ctx.append(po_info)

    route_pair = parse_route_query(normalized_msg)
    if route_pair:
        live_ctx.append(await fetch_route_info(route_pair[0], route_pair[1]))

    rem = parse_reminder_from_text(normalized_msg)
    if rem:
        title, due_iso = rem
        try:
            conn.execute(
                "INSERT INTO tasks (id, title, due_at, done, created_at) VALUES (?, ?, ?, 0, ?)",
                (str(uuid.uuid4()), title, due_iso, datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
        except Exception:
            pass
        live_ctx.append(f"Saved alarm/task: {title}" + (f" at {due_iso}" if due_iso else ""))

    if is_news_query(normalized_msg):
        rss_txt = await fetch_rss_news(limit=6)
        if rss_txt:
            live_ctx.append("Live RSS Headlines:\n" + rss_txt)

    if wants_web_search(normalized_msg):
        wiki_txt, gnews_txt, ddg_txt = await asyncio.gather(
            fetch_wiki_summary(normalized_msg),
            fetch_google_news_search(normalized_msg, limit=5),
            fetch_ddg_search(normalized_msg),
        )
        if wiki_txt:
            live_ctx.append(wiki_txt)
        if gnews_txt:
            live_ctx.append("Google News Search:\n" + gnews_txt)
        if ddg_txt:
            live_ctx.append(f"Web snippet: {ddg_txt}")

    memories = get_memories()
    hist_txt = "\n".join(f"{_row_val(m, 'role')}: {_row_val(m, 'content')[:320]}" for m in recent)
    prompt_parts = []
    if memories:
        prompt_parts.append("Memories:\n" + memories)
    if summary:
        prompt_parts.append("Summary:\n" + summary)
    if live_ctx:
        prompt_parts.append("Live context:\n" + "\n\n".join(live_ctx))
    if hist_txt:
        prompt_parts.append("Recent chat:\n" + hist_txt)
    prompt_parts.append("User: " + (normalized_msg or "(image)"))

    return await generate("\n\n".join(prompt_parts), build_system_prompt(), image_data=image_data)


@app.get("/healthz")
def healthz():
    return {
        "ok": True,
        "app": APP_NAME,
        "db": "pg" if USE_PG else "sqlite",
        "has_gemini": bool(clean_secret(os.getenv("GEMINI_API_KEY"))),
        "has_groq": bool(clean_secret(os.getenv("GROQ_API_KEY"))),
    }


@app.post("/api/models/reset")
def reset_models():
    global CACHED_GEMINI_MODELS, CACHED_GEMINI_TS, CACHED_GROQ_MODEL, CACHED_GROQ_MODELS_LIST, CACHED_GROQ_TS, NEWS_CACHE
    CACHED_GEMINI_MODELS = []
    CACHED_GEMINI_TS = 0.0
    CACHED_GROQ_MODEL = None
    CACHED_GROQ_MODELS_LIST = []
    CACHED_GROQ_TS = 0.0
    NEWS_CACHE = None
    WEATHER_CACHE.clear()
    return {"ok": True}


@app.get("/manifest.json")
def manifest():
    return JSONResponse(
        {
            "name": APP_NAME,
            "short_name": APP_NAME,
            "start_url": "/",
            "display": "standalone",
            "background_color": "#070b14",
            "theme_color": "#10b981",
            "icons": [{"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml"}],
        }
    )


@app.get("/sw.js")
def service_worker():
    js = "self.addEventListener('install',()=>self.skipWaiting());self.addEventListener('fetch',()=>{});"
    return Response(content=js, media_type="application/javascript")


@app.get("/icon.svg")
def icon_svg():
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">'
        '<rect width="128" height="128" rx="28" fill="#070b14"/>'
        '<circle cx="64" cy="64" r="36" fill="#10b981"/>'
        '<text x="64" y="74" text-anchor="middle" font-size="34" font-family="sans-serif" font-weight="800" fill="#03130e">AI</text>'
        "</svg>"
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/api/convs")
def list_convs():
    cleanup_old_chats()
    try:
        conn = db()
        rows = conn.execute("SELECT id, title, created_at FROM convs ORDER BY created_at DESC LIMIT 50").fetchall()
        conn.close()
        return [{"id": _row_val(r, "id"), "title": _row_val(r, "title"), "created_at": _row_val(r, "created_at")} for r in rows]
    except Exception:
        return []


@app.get("/api/convs/{conv_id}/msgs")
def list_msgs(conv_id: str):
    try:
        conn = db()
        rows = conn.execute(
            "SELECT id, role, content, provider, image_data, created_at FROM msgs WHERE conv_id = ? ORDER BY created_at ASC LIMIT 120",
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
                "created_at": _row_val(r, "created_at"),
            }
            for r in rows
        ]
    except Exception:
        return []


@app.delete("/api/convs/{conv_id}")
def delete_conv(conv_id: str):
    try:
        conn = db()
        conn.execute("DELETE FROM msgs WHERE conv_id = ?", (conv_id,))
        conn.execute("DELETE FROM convs WHERE id = ?", (conv_id,))
        conn.commit()
        conn.close()
    except Exception:
        pass
    return {"ok": True}


@app.get("/api/tasks")
def list_tasks():
    try:
        conn = db()
        rows = conn.execute("SELECT id, title, due_at, done, created_at FROM tasks ORDER BY created_at DESC LIMIT 50").fetchall()
        conn.close()
        return [
            {
                "id": _row_val(r, "id"),
                "title": _row_val(r, "title"),
                "due_at": _row_val(r, "due_at"),
                "done": _row_val(r, "done", 0),
                "created_at": _row_val(r, "created_at"),
            }
            for r in rows
        ]
    except Exception:
        return []


@app.delete("/api/tasks/{task_id}")
def delete_task(task_id: str):
    try:
        conn = db()
        conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        conn.commit()
        conn.close()
    except Exception:
        pass
    return {"ok": True}


@app.post("/api/generate-image")
async def api_generate_image(body: ImgIn):
    prompt = (body.prompt or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt required")
    try:
        data_url, prov = await generate_free_image(prompt)
        return {"image_data": data_url, "provider": prov}
    except Exception as e:
        return JSONResponse(status_code=502, content={"detail": f"Image gen failed: {e}"})


@app.post("/api/chat")
async def api_chat(body: ChatIn):
    msg = (body.message or "").strip()
    if not msg and not body.image_data:
        raise HTTPException(status_code=400, detail="Message or image required")

    save_memory_if_explicit(msg)
    conn = db()
    conv_id = body.conv_id or str(uuid.uuid4())
    now_iso = datetime.now(timezone.utc).isoformat()
    user_msg_id = str(uuid.uuid4())
    try:
        exists = conn.execute("SELECT id FROM convs WHERE id = ?", (conv_id,)).fetchone()
        if not exists:
            title = (msg or "Image Chat")[:48]
            conn.execute(
                "INSERT INTO convs (id, title, summary, created_at) VALUES (?, ?, '', ?)",
                (conv_id, title, now_iso),
            )
        conn.execute(
            "INSERT INTO msgs (id, conv_id, role, content, provider, image_data, created_at) VALUES (?, ?, 'user', ?, '', ?, ?)",
            (user_msg_id, conv_id, msg, body.image_data or "", now_iso),
        )
        conn.commit()
    except Exception:
        pass

    generated_img = None
    try:
        if msg and not body.image_data and is_weather_query(msg):
            reply = await get_direct_weather_reply(msg)
            prov = "weather-live"
        else:
            img_prompt = wants_image_gen(msg)
            if img_prompt and not body.image_data:
                try:
                    generated_img, prov = await generate_free_image(img_prompt)
                    reply = f"Generated image for: {img_prompt}"
                except Exception as e:
                    reply, prov = await run_chat_turn(conn, conv_id, f"{msg} (image gen note: {e})", None)
            else:
                reply, prov = await run_chat_turn(conn, conv_id, msg, body.image_data)
    except Exception as e:
        conn.close()
        return JSONResponse(status_code=502, content={"detail": f"LLM error: {e}", "conv_id": conv_id})

    bot_msg_id = str(uuid.uuid4())
    try:
        conn.execute(
            "INSERT INTO msgs (id, conv_id, role, content, provider, image_data, created_at) VALUES (?, ?, 'assistant', ?, ?, ?, ?)",
            (bot_msg_id, conv_id, reply, prov, generated_img or "", datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
    except Exception:
        pass
    conn.close()

    return {
        "conv_id": conv_id,
        "user_msg_id": user_msg_id,
        "bot_msg_id": bot_msg_id,
        "reply": reply,
        "provider": prov,
        "generated_image": generated_img,
    }


@app.put("/api/convs/{conv_id}/msgs/{msg_id}")
async def edit_msg(conv_id: str, msg_id: str, body: EditMsgIn):
    new_text = (body.message or "").strip()
    if not new_text:
        raise HTTPException(status_code=400, detail="Message required")
    conn = db()
    try:
        conn.execute("UPDATE msgs SET content = ? WHERE id = ? AND conv_id = ?", (new_text, msg_id, conv_id))
        conn.commit()
    except Exception:
        pass
    try:
        if is_weather_query(new_text):
            reply, prov = await get_direct_weather_reply(new_text), "weather-live"
        else:
            reply, prov = await run_chat_turn(conn, conv_id, new_text, None)
    except Exception as e:
        conn.close()
        return JSONResponse(status_code=502, content={"detail": f"LLM error: {e}"})
    bot_msg_id = str(uuid.uuid4())
    try:
        conn.execute(
            "INSERT INTO msgs (id, conv_id, role, content, provider, image_data, created_at) VALUES (?, ?, 'assistant', ?, ?, '', ?)",
            (bot_msg_id, conv_id, reply, prov, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
    except Exception:
        pass
    conn.close()
    return {"reply": reply, "provider": prov, "bot_msg_id": bot_msg_id}


@app.post("/api/convs/{conv_id}/msgs/{msg_id}/retry")
async def retry_msg(conv_id: str, msg_id: str):
    conn = db()
    last_user = "Continue"
    last_img = None
    try:
        row = conn.execute(
            "SELECT content, image_data FROM msgs WHERE conv_id = ? AND role = 'user' ORDER BY created_at DESC LIMIT 1",
            (conv_id,),
        ).fetchone()
        last_user = _row_val(row, "content", "Continue") or "Continue"
        last_img = _row_val(row, "image_data", None) or None
    except Exception:
        pass
    try:
        if last_user and not last_img and is_weather_query(last_user):
            reply, prov = await get_direct_weather_reply(last_user), "weather-live"
        else:
            reply, prov = await run_chat_turn(conn, conv_id, last_user, last_img)
    except Exception as e:
        conn.close()
        return JSONResponse(status_code=502, content={"detail": f"LLM error: {e}"})
    bot_msg_id = str(uuid.uuid4())
    try:
        conn.execute(
            "INSERT INTO msgs (id, conv_id, role, content, provider, image_data, created_at) VALUES (?, ?, 'assistant', ?, ?, '', ?)",
            (bot_msg_id, conv_id, reply, prov, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
    except Exception:
        pass
    conn.close()
    return {"reply": reply, "provider": prov, "bot_msg_id": bot_msg_id}


WEB_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
  <link rel="manifest" href="/manifest.json" />
  <title>AMBAN.AI</title>
  <style>
    :root{
      --bg:#070b14;--panel:rgba(16,24,40,.92);--card:rgba(21,31,52,.94);
      --line:rgba(255,255,255,.11);--text:#f1f5f9;--muted:#94a3b8;
      --accent:#10b981;--amber:#f59e0b;--danger:#ef4444;
    }
    *{box-sizing:border-box}
    body{
      margin:0;height:100dvh;display:flex;color:var(--text);font-family:system-ui,-apple-system,sans-serif;
      background:
        radial-gradient(circle at 85% 0%,rgba(245,158,11,.13),transparent 36%),
        radial-gradient(circle at 12% 10%,rgba(16,185,129,.15),transparent 40%),
        var(--bg);
    }
    .wm{position:fixed;inset:0;display:grid;place-items:center;pointer-events:none;font-size:clamp(30px,8vw,72px);font-weight:900;letter-spacing:.22em;color:rgba(255,255,255,.032);transform:rotate(-16deg);z-index:0}
    aside{width:275px;border-right:1px solid var(--line);background:var(--panel);padding:12px;display:flex;flex-direction:column;gap:8px;z-index:2;backdrop-filter:blur(14px)}
    .conv{display:flex;align-items:center;justify-content:space-between;gap:6px;padding:9px 11px;border-radius:12px;cursor:pointer;font-size:13px;border:1px solid transparent;background:rgba(255,255,255,.02)}
    .conv:hover,.conv.active{background:rgba(16,185,129,.14);border-color:rgba(16,185,129,.38)}
    .del{background:none;border:none;color:#fca5a5;cursor:pointer;font-size:12px}
    main{flex:1;display:flex;flex-direction:column;min-width:0;z-index:1}
    header{display:flex;align-items:center;justify-content:space-between;padding:10px 14px;border-bottom:1px solid var(--line);background:rgba(7,11,20,.84);backdrop-filter:blur(14px)}
    .robot{display:flex;align-items:center;gap:10px;font-weight:800;letter-spacing:.02em}
    .bot-svg{width:42px;height:42px;filter:drop-shadow(0 0 10px rgba(16,185,129,.35))}
    .bot-ant{transform-origin:32px 14px;animation:ant 2.6s ease-in-out infinite}
    .bot-eye{transform-origin:center;animation:blink 4.2s infinite}
    body.busy .bot-svg{animation:bob .65s ease-in-out infinite alternate}
    body.busy .bot-mouth{stroke:var(--amber)}
    @keyframes ant{0%,100%{transform:rotate(-8deg)}50%{transform:rotate(8deg)}}
    @keyframes blink{0%,92%,100%{transform:scaleY(1)}96%{transform:scaleY(.1)}}
    @keyframes bob{from{transform:translateY(0) scale(1)}to{transform:translateY(-2px) scale(1.08)}}
    .pill{font-size:11px;color:var(--accent);background:rgba(16,185,129,.12);border:1px solid rgba(16,185,129,.3);padding:2px 8px;border-radius:999px;margin-left:4px}
    body.busy .pill{color:var(--amber);background:rgba(245,158,11,.14);border-color:rgba(245,158,11,.35)}
    #msgs{flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:11px}
    .msg{max-width:86%;padding:12px 15px;border-radius:16px;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.58}
    .user{align-self:flex-end;background:linear-gradient(135deg,#2563eb,#1d4ed8);box-shadow:0 8px 20px rgba(37,99,235,.22)}
    .assistant{align-self:flex-start;background:var(--card);border:1px solid var(--line);border-left:3px solid var(--accent)}
    .assistant.error{border-left-color:var(--danger);background:rgba(127,29,29,.22)}
    .msg a{color:#34d399;text-decoration:underline;word-break:break-all;font-weight:600}
    .code-wrap{margin:8px 0;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#050811}
    .code-top{display:flex;justify-content:space-between;align-items:center;padding:5px 10px;background:rgba(255,255,255,.05);font-size:11px;color:var(--muted)}
    .code-wrap pre{margin:0;padding:10px 12px;overflow-x:auto;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12.5px;line-height:1.45;color:#e2e8f0;white-space:pre}
    .msg img{max-width:100%;border-radius:12px;margin-top:8px;display:block}
    .acts{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px}
    .btn{background:rgba(255,255,255,.05);color:var(--text);border:1px solid var(--line);border-radius:10px;padding:7px 10px;font-size:12px;cursor:pointer;text-decoration:none}
    .btn:hover{border-color:rgba(16,185,129,.45)}
    .btn.primary{background:var(--accent);color:#03130e;font-weight:800;border:none}
    #previewBar{display:none;align-items:center;gap:8px;padding:7px 12px;border-top:1px solid var(--line);background:var(--panel);font-size:12px}
    #previewBar img{width:44px;height:44px;object-fit:cover;border-radius:8px}
    form{display:flex;gap:6px;padding:10px 12px calc(10px + env(safe-area-inset-bottom));border-top:1px solid var(--line);background:var(--panel);align-items:center;backdrop-filter:blur(14px)}
    input[type="text"],input:not([type]){flex:1;min-width:0;background:rgba(7,11,20,.9);color:var(--text);border:1px solid var(--line);border-radius:12px;padding:11px 13px;font-size:15px;outline:none}
    input:focus{border-color:var(--accent)}
    .modal{display:none;position:fixed;inset:0;z-index:30;background:rgba(0,0,0,.72);align-items:center;justify-content:center;padding:16px}
    .modal.open{display:flex}
    .modal-box{width:100%;max-width:420px;background:#101828;border:1px solid var(--line);border-radius:18px;padding:16px;display:flex;flex-direction:column;gap:10px}
    textarea{width:100%;background:#070b14;color:var(--text);border:1px solid var(--line);border-radius:12px;padding:10px;font-size:14px}
    @media(max-width:760px){aside{display:none}}
  </style>
</head>
<body>
  <div class="wm">OWNER • UTHU</div>
  <aside>
    <button class="btn primary" onclick="newConv()">+ New Chat</button>
    <div id="convList" style="overflow-y:auto;display:flex;flex-direction:column;gap:5px;"></div>
    <div style="margin-top:auto;font-size:12px;color:var(--muted);">Alarms / Tasks</div>
    <div id="taskList" style="max-height:180px;overflow-y:auto;display:flex;flex-direction:column;gap:5px;"></div>
  </aside>
  <main>
    <header>
      <div class="robot">
        <svg class="bot-svg" viewBox="0 0 64 64" aria-hidden="true">
          <g class="bot-ant">
            <line x1="32" y1="16" x2="32" y2="6" stroke="#10b981" stroke-width="3" stroke-linecap="round"/>
            <circle cx="32" cy="5" r="3.5" fill="#f59e0b"/>
          </g>
          <rect x="12" y="16" width="40" height="36" rx="12" fill="#132036" stroke="#10b981" stroke-width="2.5"/>
          <rect x="18" y="24" width="28" height="16" rx="7" fill="#070b14"/>
          <circle class="bot-eye" cx="25" cy="32" r="3.5" fill="#10b981"/>
          <circle class="bot-eye" cx="39" cy="32" r="3.5" fill="#10b981"/>
          <path class="bot-mouth" d="M24 46 Q32 51 40 46" fill="none" stroke="#10b981" stroke-width="2.5" stroke-linecap="round"/>
        </svg>
        <div>
          <span>AMBAN.AI</span>
          <span class="pill" id="statusPill">LIVE</span>
        </div>
      </div>
      <div style="display:flex;gap:6px;">
        <button class="btn" onclick="openStudio()" title="Image Studio">🎨</button>
        <button class="btn" onclick="copyLink()" title="Copy Link">🔗</button>
        <button class="btn" onclick="newConv()">New</button>
      </div>
    </header>
    <div id="msgs"></div>
    <div id="previewBar">
      <img id="previewImg" alt="preview" />
      <span style="flex:1;">Image attached</span>
      <button type="button" class="btn" onclick="clearPendingImg()">✕</button>
    </div>
    <form onsubmit="sendMsg(event)">
      <input type="file" id="imgFile" accept="image/*" style="display:none" onchange="onPickImg(event)" />
      <input type="file" id="camFile" accept="image/*" capture="environment" style="display:none" onchange="onPickImg(event)" />
      <button type="button" class="btn" onclick="document.getElementById('imgFile').click()" title="Gallery">📎</button>
      <button type="button" class="btn" onclick="document.getElementById('camFile').click()" title="Camera">📷</button>
      <button type="button" class="btn" id="micBtn" onclick="toggleMic()" title="Voice">🎤</button>
      <input id="inp" placeholder="Weather, PIN, route, alarm, or /img ..." />
      <button class="btn primary" id="sendBtn" type="submit">Send</button>
    </form>
  </main>

  <div id="studioModal" class="modal" onclick="if(event.target===this)closeStudio()">
    <div class="modal-box">
      <div style="font-weight:800;">Image Studio</div>
      <textarea id="studioPrompt" rows="3" placeholder="Kerala bus in heavy rain, cinematic lighting..."></textarea>
      <div style="display:flex;gap:8px;justify-content:flex-end;">
        <button type="button" class="btn" onclick="closeStudio()">Cancel</button>
        <button type="button" class="btn primary" onclick="runStudio()">Generate</button>
      </div>
    </div>
  </div>

  <script>
    let convId=null, rec=null, listening=false, pendingImg=null, lastUserText='', lastUserImg=null, busy=false;
    if('serviceWorker' in navigator) navigator.serviceWorker.register('/sw.js').catch(()=>{});
    function setBusy(on){busy=on;document.body.classList.toggle('busy',on);document.getElementById('statusPill').textContent=on?'THINKING':'LIVE';const sb=document.getElementById('sendBtn');if(sb)sb.disabled=on;}
    function copyLink(){navigator.clipboard?.writeText(location.href);}
    function copyText(txt,btn){navigator.clipboard?.writeText(txt);if(btn){const old=btn.textContent;btn.textContent='Copied!';setTimeout(()=>btn.textContent=old,1200);}}
    function speak(t){if(!('speechSynthesis' in window))return;speechSynthesis.cancel();const u=new SpeechSynthesisUtterance(String(t||'').slice(0,600));u.lang=/[\\u0D00-\\u0D7F]/.test(t)?'ml-IN':'en-US';speechSynthesis.speak(u);}
    async function safeJson(r){const txt=await r.text();try{return JSON.parse(txt);}catch{return {detail:txt||('HTTP '+r.status)};}}
    function appendFormattedText(parent, text){
      const tokenRe=/(\\*\\*[^*]+\\*\\*|https?:\\/\\/[^\\s`"'<>]+)/g;
      let last=0, m;
      while((m=tokenRe.exec(text))!==null){
        if(m.index>last) parent.appendChild(document.createTextNode(text.slice(last,m.index)));
        const tok=m[0];
        if(tok.startsWith('**')&&tok.endsWith('**')){
          const st=document.createElement('strong');st.textContent=tok.slice(2,-2);parent.appendChild(st);
        }else{
          let rawUrl=tok, trail='';
          while(/[.,;:!?)]$/.test(rawUrl)){trail=rawUrl.slice(-1)+trail;rawUrl=rawUrl.slice(0,-1);}
          const a=document.createElement('a');
          a.href=rawUrl;a.target='_blank';a.rel='noopener noreferrer';a.textContent=rawUrl;
          parent.appendChild(a);
          if(trail) parent.appendChild(document.createTextNode(trail));
        }
        last=m.index+tok.length;
      }
      if(last<text.length) parent.appendChild(document.createTextNode(text.slice(last)));
    }
    function renderRichContent(container, rawText){
      const txt=String(rawText||'');
      const fenceRe=/```([a-zA-Z0-9_-]*)\\n([\\s\\S]*?)```/g;
      let last=0, m;
      while((m=fenceRe.exec(txt))!==null){
        if(m.index>last) appendFormattedText(container, txt.slice(last,m.index));
        const lang=(m[1]||'code').trim();
        const codeStr=m[2].replace(/\\n$/,'');
        const wrap=document.createElement('div');wrap.className='code-wrap';
        const top=document.createElement('div');top.className='code-top';
        const lbl=document.createElement('span');lbl.textContent=lang.toUpperCase();
        const cpBtn=document.createElement('button');cpBtn.type='button';cpBtn.className='btn';cpBtn.style.padding='3px 8px';cpBtn.textContent='📋 Copy Code';
        cpBtn.onclick=()=>copyText(codeStr,cpBtn);
        top.append(lbl,cpBtn);
        const pre=document.createElement('pre');const code=document.createElement('code');code.textContent=codeStr;pre.appendChild(code);
        wrap.append(top,pre);
        container.appendChild(wrap);
        last=m.index+m[0].length;
      }
      if(last<txt.length) appendFormattedText(container, txt.slice(last));
    }
    function onPickImg(e){const f=e.target.files?.[0];if(!f)return;const rd=new FileReader();rd.onload=()=>{pendingImg=rd.result;document.getElementById('previewImg').src=pendingImg;document.getElementById('previewBar').style.display='flex';};rd.readAsDataURL(f);}
    function clearPendingImg(){pendingImg=null;document.getElementById('imgFile').value='';document.getElementById('camFile').value='';document.getElementById('previewBar').style.display='none';}
    function openStudio(){document.getElementById('studioModal').classList.add('open');}
    function closeStudio(){document.getElementById('studioModal').classList.remove('open');}
    async function runStudio(){if(busy)return;const p=document.getElementById('studioPrompt').value.trim();if(!p)return;closeStudio();setBusy(true);const w=renderMsg({role:'assistant',content:'Generating image...'});try{const r=await fetch('/api/generate-image',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt:p})});const d=await safeJson(r);if(!r.ok)throw new Error(d.detail||'Failed');w.remove();renderMsg({role:'assistant',content:'Generated: '+p,image_data:d.image_data});}catch(err){w.remove();renderMsg({role:'assistant',content:'Error: '+err.message,isError:true});}finally{setBusy(false);}}
    async function loadConvs(){try{const r=await fetch('/api/convs');const arr=await safeJson(r);if(!Array.isArray(arr))return;const el=document.getElementById('convList');el.innerHTML='';arr.forEach(c=>{const d=document.createElement('div');d.className='conv'+(c.id===convId?' active':'');const sp=document.createElement('span');sp.textContent=c.title||'Chat';sp.style.flex='1';sp.onclick=()=>openConv(c.id);const del=document.createElement('button');del.className='del';del.textContent='✕';del.onclick=async ev=>{ev.stopPropagation();await fetch('/api/convs/'+c.id,{method:'DELETE'});if(convId===c.id)newConv();loadConvs();};d.append(sp,del);el.appendChild(d);});}catch{}}
    async function loadTasks(){try{const r=await fetch('/api/tasks');const arr=await safeJson(r);if(!Array.isArray(arr))return;const el=document.getElementById('taskList');el.innerHTML='';arr.forEach(t=>{const d=document.createElement('div');d.className='conv';d.textContent=(t.due_at?new Date(t.due_at).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'})+' ':'')+t.title;d.onclick=async()=>{await fetch('/api/tasks/'+t.id,{method:'DELETE'});loadTasks();};el.appendChild(d);});}catch{}}
    async function retryLast(targetCard){
      if(busy)return;
      if(!lastUserText && !lastUserImg && !convId)return;
      setBusy(true);
      const w=renderMsg({role:'assistant',content:'Retrying...'});
      try{
        let r;
        if(convId && targetCard?.dataset?.msgId){
          r=await fetch(`/api/convs/${convId}/msgs/${targetCard.dataset.msgId}/retry`,{method:'POST'});
        }else{
          r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({conv_id:convId,message:lastUserText,image_data:lastUserImg})});
        }
        const data=await safeJson(r);
        if(!r.ok)throw new Error(data.detail||'Retry failed');
        convId=data.conv_id||convId;
        w.remove();
        renderMsg({id:data.bot_msg_id,role:'assistant',content:data.reply,image_data:data.generated_image});
        loadConvs();loadTasks();
      }catch(err){
        w.remove();
        renderMsg({role:'assistant',content:'Error: '+err.message,isError:true});
      }finally{setBusy(false);}
    }
    function renderMsg(m){
      if(m.id){const existing=document.querySelector(`.msg[data-msg-id="${CSS.escape(m.id)}"]`);if(existing)return existing;}
      const isErr=!!m.isError||(m.role==='assistant'&&String(m.content||'').startsWith('Error:'));
      const d=document.createElement('div');
      d.className='msg '+m.role+(isErr?' error':'');
      if(m.id)d.dataset.msgId=m.id;
      const bodyDiv=document.createElement('div');
      renderRichContent(bodyDiv, m.content||'');
      d.appendChild(bodyDiv);
      if(m.image_data){const im=document.createElement('img');im.src=m.image_data;d.appendChild(im);}
      if(m.role==='user'&&m.id){
        const a=document.createElement('div');a.className='acts';
        const e=document.createElement('button');e.className='btn';e.textContent='Edit';
        e.onclick=async()=>{if(busy)return;const nv=prompt('Edit:',m.content);if(!nv)return;setBusy(true);try{const r=await fetch(`/api/convs/${convId}/msgs/${m.id}`,{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:nv})});const dta=await safeJson(r);if(!r.ok)throw new Error(dta.detail||'Edit failed');openConv(convId);}catch(err){alert(err.message);}finally{setBusy(false);}};
        a.appendChild(e);d.appendChild(a);
      }
      if(m.role==='assistant'&&m.content){
        const a=document.createElement('div');a.className='acts';
        if(!isErr){
          const s=document.createElement('button');s.className='btn';s.textContent='🔊 Speak';s.onclick=()=>speak(m.content);
          const cp=document.createElement('button');cp.className='btn';cp.textContent='Copy';cp.onclick=()=>copyText(m.content,cp);
          a.append(s,cp);
        }
        const rt=document.createElement('button');rt.className='btn';rt.textContent='↻ Retry';rt.onclick=()=>retryLast(d);
        a.appendChild(rt);
        if(m.image_data){const dl=document.createElement('a');dl.className='btn';dl.href=m.image_data;dl.download='amban.png';dl.textContent='⬇ Download';a.appendChild(dl);}
        d.appendChild(a);
      }
      const box=document.getElementById('msgs');box.appendChild(d);box.scrollTop=box.scrollHeight;return d;
    }
    async function openConv(id){convId=id;const r=await fetch(`/api/convs/${id}/msgs`);const arr=await safeJson(r);document.getElementById('msgs').innerHTML='';if(Array.isArray(arr))arr.forEach(renderMsg);loadConvs();}
    function newConv(){convId=null;lastUserText='';lastUserImg=null;clearPendingImg();document.getElementById('msgs').innerHTML='';loadConvs();}
    async function sendMsg(e){
      e.preventDefault();
      if(busy)return;
      const inp=document.getElementById('inp');
      const msg=inp.value.trim();
      if(!msg&&!pendingImg)return;
      const img=pendingImg;
      lastUserText=msg;lastUserImg=img;
      inp.value='';clearPendingImg();
      renderMsg({role:'user',content:msg,image_data:img});
      const w=renderMsg({role:'assistant',content:'Thinking...'});
      setBusy(true);
      try{
        const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({conv_id:convId,message:msg,image_data:img})});
        const data=await safeJson(r);
        if(!r.ok)throw new Error(data.detail||'Request failed');
        convId=data.conv_id||convId;
        w.remove();
        renderMsg({id:data.bot_msg_id,role:'assistant',content:data.reply,image_data:data.generated_image});
        loadConvs();loadTasks();
      }catch(err){
        w.remove();
        renderMsg({role:'assistant',content:'Error: '+err.message,isError:true});
      }finally{setBusy(false);}
    }
    function toggleMic(){const SR=window.SpeechRecognition||window.webkitSpeechRecognition;if(!SR)return alert('Mic not supported');if(listening&&rec){rec.stop();return;}rec=new SR();rec.lang='ml-IN';rec.onstart=()=>{listening=true;document.getElementById('micBtn').textContent='⏹️';};rec.onresult=ev=>{document.getElementById('inp').value=ev.results[0][0].transcript;};rec.onend=()=>{listening=false;document.getElementById('micBtn').textContent='🎤';};rec.start();}
    loadConvs();loadTasks();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def web_home():
    return WEB_HTML
