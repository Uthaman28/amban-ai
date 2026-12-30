import asyncio
import base64
import os
import re
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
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
app = FastAPI()

CACHED_GEMINI_MODEL: str | None = None
CACHED_GROQ_MODEL: str | None = None
ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
REPEAT_LOOP_RE = re.compile(r"(.{2,12})\1{4,}")


class DBConn:
    def __init__(self, conn, is_pg: bool):
        self.conn = conn
        self.is_pg = is_pg

    def _sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.is_pg else sql

    def execute(self, sql: str, params=()):
        cur = self.conn.cursor()
        cur.execute(self._sql(sql), params)
        return cur

    def commit(self):
        self.conn.commit()

    def close(self):
        self.conn.close()


def db() -> DBConn:
    if USE_PG:
        conn = psycopg.connect(DATABASE_URL, row_factory=dict_row)
        return DBConn(conn, True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return DBConn(conn, False)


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
    if conn.is_pg:
        conn.execute("CREATE TABLE IF NOT EXISTS convs (id TEXT PRIMARY KEY, title TEXT, summary TEXT, created_at TEXT)")
        conn.execute("CREATE TABLE IF NOT EXISTS msgs (id TEXT PRIMARY KEY, conv_id TEXT, role TEXT, content TEXT, provider TEXT, image_data TEXT, created_at TEXT)")
        conn.execute("CREATE TABLE IF NOT EXISTS memories (id TEXT PRIMARY KEY, fact TEXT, updated_at TEXT)")
    else:
        conn.execute("CREATE TABLE IF NOT EXISTS convs (id TEXT PRIMARY KEY, title TEXT, summary TEXT, created_at TEXT)")
        conn.execute("CREATE TABLE IF NOT EXISTS msgs (id TEXT PRIMARY KEY, conv_id TEXT, role TEXT, content TEXT, provider TEXT, image_data TEXT, created_at TEXT)")
        conn.execute("CREATE TABLE IF NOT EXISTS memories (id TEXT PRIMARY KEY, fact TEXT, updated_at TEXT)")
        cols = [_row_val(r, "name") for r in conn.execute("PRAGMA table_info(msgs)").fetchall()]
        if "image_data" not in cols:
            conn.execute("ALTER TABLE msgs ADD COLUMN image_data TEXT")
    conn.commit()
    conn.close()


def cleanup_old_chats():
    cutoff_iso = (datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS)).isoformat()
    conn = db()
    conn.execute("DELETE FROM msgs WHERE conv_id IN (SELECT id FROM convs WHERE created_at < ?)", (cutoff_iso,))
    conn.execute("DELETE FROM convs WHERE created_at < ?", (cutoff_iso,))
    conn.commit()
    conn.close()


init_db()
cleanup_old_chats()


class ChatIn(BaseModel):
    conv_id: str | None = None
    message: str = ""
    image_data: str | None = None


class EditMsgIn(BaseModel):
    message: str


class ImgIn(BaseModel):
    prompt: str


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
    low = t.lower()
    if low.startswith("/img "):
        return t[5:].strip()
    for prefix in ("generate image ", "draw ", "create image ", "photo undakku ", "chithram undakku "):
        if low.startswith(prefix):
            return t[len(prefix):].strip()
    return None


def wants_web_search(text: str) -> bool:
    low = (text or "").lower()
    keys = (
        "search", "latest", "news", "price", "score", "weather", "today",
        "current", "who is", "what happened", "exam date", "notification", "syllabus",
    )
    return any(k in low for k in keys)


async def fetch_weather_tvm() -> str:
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            r = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": 8.5241,
                    "longitude": 76.9366,
                    "current": "temperature_2m,weather_code,wind_speed_10m",
                    "timezone": "Asia/Kolkata",
                },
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
    try:
        async with httpx.AsyncClient(timeout=10.0, headers={"User-Agent": "Mozilla/5.0"}) as client:
            r = await client.get(
                "https://api.duckduckgo.com/",
                params={"q": q, "format": "json", "no_html": 1, "skip_disambig": 1},
            )
            r.raise_for_status()
            d = r.json()
            parts = []
            if d.get("AbstractText"):
                parts.append(d["AbstractText"])
            for item in (d.get("RelatedTopics") or [])[:4]:
                if isinstance(item, dict) and item.get("Text"):
                    parts.append(item["Text"])
            return "\n".join(parts)[:1200]
    except Exception:
        return ""


async def pick_gemini_model(key: str) -> str:
    global CACHED_GEMINI_MODEL
    forced = os.getenv("GEMINI_MODEL", "").strip()
    if forced:
        CACHED_GEMINI_MODEL = forced.removeprefix("models/")
        return CACHED_GEMINI_MODEL
    if CACHED_GEMINI_MODEL:
        return CACHED_GEMINI_MODEL
    async with httpx.AsyncClient(timeout=12) as client:
        r = await client.get(f"https://generativelanguage.googleapis.com/v1beta/models?key={key}")
        r.raise_for_status()
        models = r.json().get("models", [])
        candidates = []
        for m in models:
            name = m.get("name", "").removeprefix("models/")
            methods = m.get("supportedGenerationMethods", [])
            if name and "generateContent" in methods:
                candidates.append(name)
        for pref in (
            "gemini-2.0-flash",
            "gemini-2.0-flash-lite",
            "gemini-flash-latest",
            "gemini-1.5-flash",
            "gemini-2.5-flash",
        ):
            if pref in candidates:
                CACHED_GEMINI_MODEL = pref
                return pref
        for name in candidates:
            if "flash" in name:
                CACHED_GEMINI_MODEL = name
                return name
        if candidates:
            CACHED_GEMINI_MODEL = candidates[0]
            return candidates[0]
    raise RuntimeError("No Gemini model found")


async def pick_groq_model(key: str) -> str:
    global CACHED_GROQ_MODEL
    forced = os.getenv("GROQ_MODEL", "").strip()
    if forced:
        CACHED_GROQ_MODEL = forced
        return forced
    if CACHED_GROQ_MODEL:
        return CACHED_GROQ_MODEL
    async with httpx.AsyncClient(timeout=12) as client:
        r = await client.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {key}"},
        )
        r.raise_for_status()
        data = r.json().get("data", [])
        ids = [m.get("id", "") for m in data if m.get("id")]
        skip = ("orpheus", "whisper", "playai", "guard", "tts", "safeguard", "audio", "arabic", "8b")
        for pref in (
            "llama-3.3-70b-versatile",
            "llama-4-scout-17b-16e-instruct",
            "qwen/qwen3-32b",
            "gemma2-9b-it",
        ):
            if pref in ids:
                CACHED_GROQ_MODEL = pref
                return pref
        for mid in ids:
            low = mid.lower()
            if not any(s in low for s in skip):
                CACHED_GROQ_MODEL = mid
                return mid
    raise RuntimeError("No Groq chat model found")


async def ask_groq(prompt: str, system: str, has_image: bool = False) -> str:
    global CACHED_GROQ_MODEL
    if has_image:
        raise RuntimeError("Groq text fallback skipped for image input")
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing GROQ_API_KEY")
    model = await pick_groq_model(key)
    async with httpx.AsyncClient(timeout=httpx.Timeout(22.0, connect=8.0)) as client:
        for attempt in range(2):
            r = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": model,
                    "temperature": 0.25,
                    "frequency_penalty": 0.5,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                },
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
            return reply
    raise RuntimeError("Groq retry exhausted")


async def ask_gemini(prompt: str, system: str, image_data: str | None = None) -> str:
    global CACHED_GEMINI_MODEL
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing GEMINI_API_KEY")
    model = await pick_gemini_model(key)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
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
        "generationConfig": {"temperature": 0.35},
    }
    async with httpx.AsyncClient(timeout=httpx.Timeout(24.0, connect=6.0)) as client:
        for attempt in range(2):
            try:
                r = await client.post(url, json=payload)
            except httpx.ReadTimeout:
                if attempt == 0:
                    await asyncio.sleep(0.8)
                    continue
                raise
            if r.status_code in (404, 429, 503) and attempt == 0:
                if r.status_code == 404:
                    CACHED_GEMINI_MODEL = None
                    model = await pick_gemini_model(key)
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
                await asyncio.sleep(1.0)
                continue
            r.raise_for_status()
            reply = clean_ai_reply(r.json()["candidates"][0]["content"]["parts"][0]["text"])
            if has_repetition_loop(reply):
                raise RuntimeError("Gemini output failed loop check")
            return reply
    raise RuntimeError("Gemini retry exhausted")


async def generate(prompt: str, system: str, image_data: str | None = None):
    errors = []
    order = [
        ("gemini", lambda p, s: ask_gemini(p, s, image_data)),
        ("groq", lambda p, s: ask_groq(p, s, bool(image_data))),
    ]
    for name, fn in order:
        try:
            return await fn(prompt, system), name
        except httpx.HTTPStatusError as e:
            errors.append(f"{name}: HTTP {e.response.status_code} - {e.response.text[:160]}")
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {e}")
    raise RuntimeError(" | ".join(errors))


async def generate_hf_image(prompt: str) -> tuple[str, str]:
    if not HF_TOKEN:
        raise RuntimeError("Missing HF_TOKEN")
    clean = " ".join((prompt or "").split())[:500]
    models_to_try = [HF_IMAGE_MODEL, "stabilityai/stable-diffusion-xl-base-1.0"]
    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Accept": "image/png"}
    last_err = None
    async with httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=15.0)) as client:
        for model_id in dict.fromkeys(models_to_try):
            for base_url in (
                f"https://router.huggingface.co/hf-inference/models/{model_id}",
                f"https://api-inference.huggingface.co/models/{model_id}",
            ):
                try:
                    r = await client.post(base_url, headers=headers, json={"inputs": clean})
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
    errors = []
    if HF_TOKEN:
        try:
            return await generate_hf_image(prompt)
        except Exception as e:
            errors.append(f"hf: {type(e).__name__}: {e}")

    clean = " ".join((prompt or "").split())[:300]
    encoded = quote(clean)
    endpoints = [
        f"https://gen.pollinations.ai/image/{encoded}?model=flux&width=768&height=768&nologo=true",
        f"https://image.pollinations.ai/prompt/{encoded}?model=flux&width=768&height=768&nologo=true",
    ]
    headers = {"Authorization": f"Bearer {POLLINATIONS_KEY}"} if POLLINATIONS_KEY else {}
    async with httpx.AsyncClient(timeout=httpx.Timeout(35.0, connect=10.0), follow_redirects=True) as client:
        for url in endpoints:
            try:
                r = await client.get(url, headers=headers)
                r.raise_for_status()
                ctype = (r.headers.get("content-type") or "image/jpeg").split(";")[0]
                if not ctype.startswith("image/"):
                    raise RuntimeError(f"Non-image response: {ctype}")
                b64 = base64.b64encode(r.content).decode("ascii")
                return f"data:{ctype};base64,{b64}", "pollinations"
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
    rows = conn.execute("SELECT fact FROM memories ORDER BY updated_at DESC LIMIT 8").fetchall()
    conn.close()
    return "\n".join(f"- {_row_val(r, 'fact')}" for r in rows)


def build_system_prompt() -> str:
    ist_now = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A, %d %B %Y, %I:%M %p IST")
    return (
        f"You are {APP_NAME}, a warm, human-like personal assistant and accurate exam mentor. "
        f"Current time: {ist_now}. Location: Thiruvananthapuram, India. "
        "For photos: extract visible text/OCR, identify objects accurately, never guess hidden facts. "
        "For exams: give clear step-by-step reasoning, verify formulas, and mark uncertainty explicitly. "
        "Reply in clean, natural Malayalam, Manglish, or English without repeating sentences or adding role prefixes. "
        "Use ``` code blocks for code."
    )


async def run_chat_turn(conn: DBConn, conv_id: str, user_message: str, image_data: str | None) -> tuple[str, str]:
    row = conn.execute("SELECT summary FROM convs WHERE id = ?", (conv_id,)).fetchone()
    recent = conn.execute(
        "SELECT role, content FROM msgs WHERE conv_id = ? ORDER BY created_at DESC LIMIT 8",
        (conv_id,),
    ).fetchall()
    hist = "\n".join(
        f"{_row_val(r, 'role')}: {_row_val(r, 'content')}"
        for r in reversed(recent)
        if not looks_arabic_heavy(_row_val(r, "content") or "") and not has_repetition_loop(_row_val(r, "content") or "")
    )
    clean_summary = sanitize_summary(_row_val(row, "summary", ""))
    mem_text = get_memories()

    live_ctx = []
    if wants_web_search(user_message):
        w = await fetch_weather_tvm()
        if w:
            live_ctx.append(w)
        s = await fetch_ddg_search(user_message)
        if s:
            live_ctx.append(f"Web search:\n{s}")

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
    }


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
  <title>{APP_NAME}</title>
  <link rel="stylesheet" href="[https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.11.1/styles/github-dark.min.css](https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.11.1/styles/github-dark.min.css)">
  <script src="[https://cdn.jsdelivr.net/npm/marked/marked.min.js](https://cdn.jsdelivr.net/npm/marked/marked.min.js)"></script>
  <script src="[https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.11.1/highlight.min.js](https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.11.1/highlight.min.js)"></script>
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{ height: 100dvh; margin: 0; overflow: hidden; font-family: system-ui, -apple-system, sans-serif; background: #111; color: #eee; }}
    .app {{ display: flex; height: 100dvh; width: 100%; position: relative; }}
    aside {{ width: 265px; flex-shrink: 0; background: #1b1b1b; padding: 12px; border-right: 1px solid #333; display: flex; flex-direction: column; z-index: 30; }}
    .side-top {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 10px; }}
    .close-side {{ display: none; background: #262626; color: #fff; border: 1px solid #444; border-radius: 6px; padding: 4px 8px; cursor: pointer; }}
    #newChatBtn {{ display: none; width: 100%; margin-bottom: 8px; }}
    #list {{ flex: 1; overflow-y: auto; }}
    main {{ flex: 1; display: flex; flex-direction: column; min-width: 0; height: 100dvh; }}
    .topbar {{ display: flex; align-items: center; gap: 10px; padding: 10px 14px; border-bottom: 1px solid #262626; background: #161616; }}
    .menu-btn {{ background: #222; color: #fff; border: 1px solid #444; border-radius: 8px; padding: 7px 10px; cursor: pointer; font-size: 14px; }}
    #msgs {{ flex: 1; padding: 14px; overflow-y: auto; }}
    .msg {{ margin: 10px 0; padding: 11px 13px; border-radius: 12px; max-width: 84%; line-height: 1.55; overflow-wrap: anywhere; }}
    .user {{ background: #2563eb; margin-left: auto; white-space: pre-wrap; }}
    .ai {{ background: #222; border: 1px solid #333; }}
    .msg img {{ max-width: 100%; max-height: 320px; border-radius: 8px; display: block; margin: 8px 0; }}
    .ai-footer, .user-footer {{ margin-top: 8px; display: flex; align-items: center; flex-wrap: wrap; gap: 8px; font-size: 11px; color: #9ca3af; }}
    .user-footer {{ justify-content: flex-end; color: #dbeafe; }}
    .speak-btn, .dl-btn, .edit-btn {{ background: #2b2b2b; color: #e5e7eb; border: 1px solid #444; border-radius: 6px; padding: 3px 9px; font-size: 11px; cursor: pointer; text-decoration: none; display: inline-flex; align-items: center; gap: 4px; }}
    .edit-btn {{ background: rgba(0,0,0,0.28); border-color: rgba(255,255,255,0.28); color: #fff; }}
    .dl-btn {{ background: #10b981; color: #000; border: none; font-weight: 700; }}
    .edit-box {{ width: 100%; min-height: 64px; padding: 8px; border-radius: 8px; border: 1px solid #93c5fd; background: #1e3a8a; color: #fff; font: inherit; resize: vertical; }}
    .conv-row {{ display: flex; align-items: center; gap: 6px; margin-top: 6px; background: #242424; border-radius: 8px; padding: 7px 8px; }}
    .conv-title {{ flex: 1; cursor: pointer; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 13px; }}
    .del-btn {{ background: transparent; color: #f87171; border: 1px solid #522; padding: 4px 8px; border-radius: 6px; cursor: pointer; font-size: 12px; }}
    #previewBar {{ display: none; align-items: center; gap: 10px; padding: 8px 12px; background: #191919; border-top: 1px solid #333; }}
    #previewBar img {{ height: 50px; border-radius: 6px; }}
    form {{ display: flex; gap: 6px; padding: 10px; border-top: 1px solid #333; background: #161616; align-items: center; }}
    input[type="text"] {{ flex: 1; padding: 11px 12px; border-radius: 8px; border: 1px solid #444; background: #1b1b1b; color: #fff; min-width: 0; font-size: 15px; }}
    .icon-btn {{ padding: 10px; border-radius: 8px; border: 1px solid #444; background: #222; color: #fff; cursor: pointer; font-size: 14px; }}
    button.primary {{ padding: 10px 13px; border-radius: 8px; border: none; background: #10b981; color: #000; font-weight: 700; cursor: pointer; }}
    #backdrop {{ display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.6); z-index: 20; }}
    @media (max-width: 768px) {{
      aside {{ position: fixed; top: 0; left: 0; bottom: 0; width: 78vw; max-width: 300px; transform: translateX(-100%); transition: transform 0.2s ease; }}
      aside.open {{ transform: translateX(0); }}
      #backdrop.open {{ display: block; }}
      .close-side {{ display: inline-block; }}
    }}
  </style>
</head>
<body>
  <div class="app">
    <div id="backdrop" onclick="closeSidebar()"></div>
    <aside id="sidebar">
      <div class="side-top">
        <div style="font-weight:700;">Chats (2d)</div>
        <button class="close-side" type="button" onclick="closeSidebar()">✕</button>
      </div>
      <button id="newChatBtn" class="primary" type="button" onclick="newChat()">+ New Chat</button>
      <div id="list"></div>
    </aside>
    <main>
      <div class="topbar">
        <button class="menu-btn" type="button" onclick="openSidebar()">☰</button>
        <div style="font-weight:700;">{APP_NAME}</div>
      </div>
      <div id="msgs"></div>
      <div id="previewBar">
        <img id="previewImg" alt="preview" />
        <span style="font-size:12px;color:#9ca3af;">Image attached</span>
        <button type="button" class="del-btn" onclick="clearImage()">Remove</button>
      </div>
      <form onsubmit="sendMsg(event)">
        <input id="fileInp" type="file" accept="image/*" style="display:none" onchange="onFilePick(event)" />
        <button type="button" class="icon-btn" onclick="document.getElementById('fileInp').click()">📎</button>
        <button type="button" class="icon-btn" onclick="quickGenImage()">🎨</button>
        <input id="inp" type="text" placeholder="Chodikku, exam prep, photo search, /img ..." />
        <button id="sendBtn" class="primary" type="submit">Send</button>
      </form>
    </main>
  </div>
  <script>
    let currentConv = null, pendingImage = null, hasMsgsInCurrent = false, speakTimer = null;
    const REFRESH_MS = 48 * 60 * 60 * 1000;
    const nowTs = Date.now();
    const lastVisit = Number(localStorage.getItem('amban_last_visit') || 0);
    if (lastVisit && (nowTs - lastVisit) >= REFRESH_MS) {{
      currentConv = null;
    }}
    localStorage.setItem('amban_last_visit', String(nowTs));

    if ('speechSynthesis' in window) {{
      window.speechSynthesis.getVoices();
      window.speechSynthesis.onvoiceschanged = () => window.speechSynthesis.getVoices();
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
      return String(text || '')
        .replace(/```[\\s\\S]*?```/g, ' code block ')
        .replace(/`([^`]+)`/g, '$1')
        .replace(/[*_#>-]+/g, ' ')
        .replace(/\\s+/g, ' ')
        .trim()
        .slice(0, 700);
    }}
    function speakText(text) {{
      if (!('speechSynthesis' in window)) {{
        alert('ഈ ബ്രൗസറിൽ Speech synthesis സപ്പോർട്ട് ഇല്ല.');
        return;
      }}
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
        u.rate = 1.0;
        u.onerror = () => {{ clearInterval(speakTimer); }};
        u.onend = () => {{ clearInterval(speakTimer); }};
        window.speechSynthesis.speak(u);
        speakTimer = setInterval(() => {{
          if (!window.speechSynthesis.speaking) {{ clearInterval(speakTimer); return; }}
          window.speechSynthesis.resume();
        }}, 4000);
      }}, 80);
    }}
    function getExtFromDataUrl(src) {{
      const m = /^data:image\\/([a-zA-Z0-9+.-]+);base64,/.exec(String(src || ''));
      if (!m) return 'png';
      return m[1].toLowerCase() === 'jpeg' ? 'jpg' : m[1].toLowerCase();
    }}
    function renderAiHtml(content, provider, imgSrc) {{
      const raw = String(content || '');
      const html = (typeof marked !== 'undefined') ? marked.parse(raw) : `<pre>${{escapeHtml(raw)}}</pre>`;
      const imgHtml = imgSrc ? `<img src="${{imgSrc}}" alt="generated" />` : '';
      const dlHtml = imgSrc ? `<a class="dl-btn" href="${{imgSrc}}" download="amban-ai.${{getExtFromDataUrl(imgSrc)}}">⬇ Download</a>` : '';
      const prov = provider ? `<span>[${{escapeHtml(provider)}}]</span>` : '';
      return `${{html}}${{imgHtml}}<div class="ai-footer">${{prov}}${{dlHtml}}<button class="speak-btn" type="button" onclick="speakText(${{JSON.stringify(raw)}})">🔊 Speak</button></div>`;
    }}
    function renderUserBubble(el, msgObj) {{
      el.className = 'msg user';
      el.innerHTML = '';
      if (msgObj.image_data) {{
        const im = document.createElement('img');
        im.src = msgObj.image_data;
        el.appendChild(im);
      }}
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
        try {{
          const res = await fetch(`/api/convs/${{currentConv}}/msgs/${{msgObj.id}}`, {{
            method: 'PUT',
            headers: {{'Content-Type': 'application/json'}},
            body: JSON.stringify({{message: updated}})
          }});
          const data = await res.json();
          if (!res.ok) throw new Error(data.detail || 'Edit failed');
          await openConv(currentConv);
          await loadConvs();
        }} catch (err) {{
          alert('Edit error: ' + err);
          renderUserBubble(el, msgObj);
        }}
      }};
      foot.appendChild(cancelBtn);
      foot.appendChild(saveBtn);
      el.appendChild(foot);
      ta.focus();
    }}
    function compressDataUrl(dataUrl, maxW = 768, quality = 0.65) {{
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
      inp.value = '/img ' + val;
      sendMsg(new Event('submit'));
    }}
    async function loadConvs() {{
      const res = await fetch('/api/convs'); const data = await res.json();
      const el = document.getElementById('list'); el.innerHTML = '';
      data.forEach(c => {{
        const row = document.createElement('div'); row.className = 'conv-row';
        const title = document.createElement('div'); title.className = 'conv-title'; title.textContent = c.title || 'Untitled';
        title.onclick = () => {{ openConv(c.id); closeSidebar(); }};
        const del = document.createElement('button'); del.className = 'del-btn'; del.textContent = 'Delete';
        del.onclick = async (e) => {{ e.stopPropagation(); await fetch(`/api/convs/${{c.id}}`, {{ method: 'DELETE' }}); if (currentConv === c.id) currentConv = null; loadConvs(); }};
        row.appendChild(title); row.appendChild(del); el.appendChild(row);
      }});
      updateNewChatVisibility();
    }}
    async function openConv(id) {{
      currentConv = id;
      const res = await fetch(`/api/convs/${{id}}/msgs`); const msgs = await res.json();
      hasMsgsInCurrent = msgs.length > 0;
      const box = document.getElementById('msgs'); box.innerHTML = '';
      msgs.forEach(m => {{
        const d = document.createElement('div');
        if (m.role === 'user') {{ renderUserBubble(d, m); }}
        else {{ d.className = 'msg ai'; d.innerHTML = renderAiHtml(m.content, m.provider, m.image_data || null); }}
        box.appendChild(d);
      }});
      box.scrollTop = box.scrollHeight; updateNewChatVisibility();
    }}
    function newChat() {{ currentConv = null; hasMsgsInCurrent = false; document.getElementById('msgs').innerHTML = ''; updateNewChatVisibility(); closeSidebar(); }}
    async function postChatPayload(payload) {{ return fetch('/api/chat', {{ method: 'POST', headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify(payload) }}); }}
    async function sendMsg(e) {{
      e.preventDefault();
      const inp = document.getElementById('inp'), sendBtn = document.getElementById('sendBtn');
      const text = inp.value.trim(), img = pendingImage;
      if (!text && !img) return;
      inp.value = ''; clearImage(); inp.disabled = true; sendBtn.disabled = true; hasMsgsInCurrent = true; updateNewChatVisibility();
      const box = document.getElementById('msgs');
      const u = document.createElement('div');
      renderUserBubble(u, {{content: text || '[Image]', image_data: img}});
      box.appendChild(u);
      const loader = document.createElement('div'); loader.className = 'msg ai'; loader.textContent = 'Thinking...'; box.appendChild(loader);
      try {{
        let res = await postChatPayload({{conv_id: currentConv, message: text, image_data: img}});
        if (res.status === 404 && currentConv) {{ currentConv = null; res = await postChatPayload({{conv_id: null, message: text, image_data: img}}); }}
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Error');
        currentConv = data.conv_id || currentConv;
        if (currentConv) {{
          await openConv(currentConv);
        }} else {{
          loader.innerHTML = renderAiHtml(data.reply || 'Done', data.provider, data.generated_image || null);
        }}
      }} catch (err) {{
        const msg = String(err || '');
        loader.textContent = msg.includes('Failed to fetch') ? 'Server waking up. 10-20s kazhinju വീണ്ടും അയക്കുക.' : 'Error: ' + msg;
      }} finally {{ inp.disabled = false; sendBtn.disabled = false; inp.focus(); box.scrollTop = box.scrollHeight; loadConvs(); }}
    }}
    loadConvs();
  </script>
</body>
</html>
"""


@app.get("/api/convs")
def list_convs():
    cleanup_old_chats()
    conn = db()
    rows = conn.execute("SELECT id, title FROM convs ORDER BY created_at DESC").fetchall()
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
            conn.execute(
                "INSERT INTO msgs (id, conv_id, role, content, provider, image_data, created_at) VALUES (?, ?, 'assistant', ?, ?, ?, ?)",
                (str(uuid.uuid4()), conv_id, reply, provider, gen_img, datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
            conn.close()
            return {"ok": True, "conv_id": conv_id, "reply": reply, "provider": provider, "generated_image": gen_img}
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

    conn.execute(
        "INSERT INTO msgs (id, conv_id, role, content, provider, image_data, created_at) VALUES (?, ?, 'assistant', ?, ?, NULL, ?)",
        (str(uuid.uuid4()), conv_id, reply, provider, datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    conn.close()
    return {"ok": True, "conv_id": conv_id, "reply": reply, "provider": provider}


@app.post("/api/chat")
async def chat(req: ChatIn):
    global CACHED_GROQ_MODEL
    cleanup_old_chats()
    now = datetime.now(timezone.utc).isoformat()
    save_memory_if_explicit(req.message)

    conn = db()
    conv_id = req.conv_id or str(uuid.uuid4())
    title = (req.message or "Photo search")[:35]
    conn.execute(
        "INSERT INTO convs (id, title, summary, created_at) VALUES (?, ?, '', ?) ON CONFLICT (id) DO NOTHING" if conn.is_pg else "INSERT OR IGNORE INTO convs (id, title, summary, created_at) VALUES (?, ?, '', ?)",
        (conv_id, title, now),
    )
    conn.execute(
        "INSERT INTO msgs (id, conv_id, role, content, provider, image_data, created_at) VALUES (?, ?, 'user', ?, NULL, ?, ?)",
        (str(uuid.uuid4()), conv_id, req.message, req.image_data, now),
    )

    img_prompt = wants_image_gen(req.message) if not req.image_data else None
    if img_prompt:
        try:
            gen_img, provider = await generate_free_image(img_prompt)
            reply = f"Generated: **{img_prompt}**"
            conn.execute(
                "INSERT INTO msgs (id, conv_id, role, content, provider, image_data, created_at) VALUES (?, ?, 'assistant', ?, ?, ?, ?)",
                (str(uuid.uuid4()), conv_id, reply, provider, gen_img, datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()
            conn.close()
            return {"conv_id": conv_id, "reply": reply, "provider": provider, "generated_image": gen_img}
        except Exception as e:
            conn.commit()
            conn.close()
            raise HTTPException(502, f"Image generation failed: {e}")

    try:
        reply, provider = await run_chat_turn(conn, conv_id, req.message, req.image_data)
    except Exception as e:
        CACHED_GROQ_MODEL = None
        conn.commit()
        conn.close()
        raise HTTPException(502, str(e))

    conn.execute(
        "INSERT INTO msgs (id, conv_id, role, content, provider, image_data, created_at) VALUES (?, ?, 'assistant', ?, ?, NULL, ?)",
        (str(uuid.uuid4()), conv_id, reply, provider, datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    conn.close()
    return {"conv_id": conv_id, "reply": reply, "provider": provider}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
