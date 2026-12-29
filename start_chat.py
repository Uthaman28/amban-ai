import asyncio
import base64
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import httpx

BASE_DIR = Path(__file__).parent
ENV_PATH = BASE_DIR / ".env"

if ENV_PATH.exists():
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

DB_PATH = Path(os.getenv("DB_PATH", str(BASE_DIR / "bridgechat.db")))
APP_NAME = "AMBAN.AI"
app = FastAPI()

CACHED_GEMINI_MODEL: str | None = None
CACHED_GROQ_MODEL: str | None = None
ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
REPEAT_LOOP_RE = re.compile(r"(.{2,6})\1{6,}")


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


conn = db()
conn.execute(
    "CREATE TABLE IF NOT EXISTS convs (id TEXT PRIMARY KEY, title TEXT, summary TEXT, created_at TEXT)"
)
conn.execute(
    "CREATE TABLE IF NOT EXISTS msgs (id TEXT PRIMARY KEY, conv_id TEXT, role TEXT, content TEXT, provider TEXT, image_data TEXT, created_at TEXT)"
)
cols = [r["name"] for r in conn.execute("PRAGMA table_info(msgs)").fetchall()]
if "image_data" not in cols:
    conn.execute("ALTER TABLE msgs ADD COLUMN image_data TEXT")
conn.commit()
conn.close()


class ChatIn(BaseModel):
    conv_id: str | None = None
    message: str = ""
    image_data: str | None = None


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
    return arabic_chars >= 8 and arabic_chars > len(text) * 0.15


def looks_repeat_loop(text: str) -> bool:
    if not text:
        return False
    return bool(REPEAT_LOOP_RE.search(text))


def sanitize_summary(summary: str | None) -> str:
    s = (summary or "").strip()
    if not s or looks_arabic_heavy(s) or looks_repeat_loop(s):
        return ""
    return s


async def pick_gemini_model(key: str) -> str:
    global CACHED_GEMINI_MODEL
    forced = os.getenv("GEMINI_MODEL", "").strip()
    if forced:
        CACHED_GEMINI_MODEL = forced
        return forced
    if CACHED_GEMINI_MODEL:
        return CACHED_GEMINI_MODEL
    async with httpx.AsyncClient(timeout=12) as client:
        r = await client.get(
            f"https://generativelanguage.googleapis.com/v1beta/models?key={key}"
        )
        r.raise_for_status()
        models = r.json().get("models", [])
        for pref in ("gemini-flash-latest", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-2.5-flash"):
            for m in models:
                name = m.get("name", "").removeprefix("models/")
                methods = m.get("supportedGenerationMethods", [])
                if name == pref and "generateContent" in methods:
                    CACHED_GEMINI_MODEL = name
                    return name
        for m in models:
            name = m.get("name", "").removeprefix("models/")
            methods = m.get("supportedGenerationMethods", [])
            if "generateContent" in methods and "flash" in name:
                CACHED_GEMINI_MODEL = name
                return name
        for m in models:
            if "generateContent" in m.get("supportedGenerationMethods", []):
                CACHED_GEMINI_MODEL = m["name"].removeprefix("models/")
                return CACHED_GEMINI_MODEL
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
        ids = [m.get("id", "") for m in data]
        skip = ("orpheus", "whisper", "playai", "guard", "tts", "safeguard", "audio", "arabic")

        for pref in (
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "llama-4-scout-17b-16e-instruct",
            "qwen/qwen3-32b",
            "gemma2-9b-it",
        ):
            if pref in ids:
                CACHED_GROQ_MODEL = pref
                return pref

        for mid in ids:
            low = mid.lower()
            if mid and not any(s in low for s in skip):
                CACHED_GROQ_MODEL = mid
                return mid
    raise RuntimeError("No Groq chat model found")


async def ask_groq(prompt: str, system: str, has_image: bool = False) -> str:
    global CACHED_GROQ_MODEL
    if has_image:
        raise RuntimeError("Groq text fallback skipped for image input")
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key or "ഇവിടെ" in key:
        raise RuntimeError("Missing GROQ_API_KEY")
    model = await pick_groq_model(key)
    async with httpx.AsyncClient(timeout=httpx.Timeout(22.0, connect=8.0)) as client:
        for attempt in range(2):
            r = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": model,
                    "temperature": 0.4,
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
            reply = r.json()["choices"][0]["message"]["content"]
            if (looks_arabic_heavy(reply) or looks_repeat_loop(reply)) and attempt == 0 and not os.getenv("GROQ_MODEL"):
                CACHED_GROQ_MODEL = "llama-3.1-8b-instant"
                model = "llama-3.1-8b-instant"
                continue
            return reply
    raise RuntimeError("Groq retry exhausted")


async def ask_gemini(prompt: str, system: str, image_data: str | None = None) -> str:
    global CACHED_GEMINI_MODEL
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or "ഇവിടെ" in key:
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
    }
    async with httpx.AsyncClient(timeout=httpx.Timeout(22.0, connect=6.0)) as client:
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
            return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    raise RuntimeError("Gemini retry exhausted")


async def generate(prompt: str, system: str, image_data: str | None = None):
    errors = []
    order = (
        [
            ("gemini", lambda p, s: ask_gemini(p, s, image_data)),
            ("groq", lambda p, s: ask_groq(p, s, bool(image_data))),
        ]
        if image_data
        else [
            ("groq", lambda p, s: ask_groq(p, s, False)),
            ("gemini", lambda p, s: ask_gemini(p, s, None)),
        ]
    )
    for name, fn in order:
        try:
            return await fn(prompt, system), name
        except httpx.HTTPStatusError as e:
            errors.append(f"{name}: HTTP {e.response.status_code} - {e.response.text[:160]}")
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {e}")
    raise RuntimeError(" | ".join(errors))


async def update_rolling_summary(conv_id: str, current_summary: str, recent_rows):
    clean_msgs = [
        f"{r['role']}: {r['content'][:200]}"
        for r in reversed(recent_rows)
        if not looks_arabic_heavy(r["content"] or "") and not looks_repeat_loop(r["content"] or "")
    ]
    if not clean_msgs:
        return
    sample = "\n".join(clean_msgs)
    prompt = (
        f"Existing summary:\n{sanitize_summary(current_summary) or 'None'}\n\n"
        f"Recent messages:\n{sample}\n\n"
        "Write a short summary in English or Manglish (max 3 bullet lines)."
    )
    try:
        new_summary, _ = await generate(prompt, "Summarize concisely.")
        new_summary = sanitize_summary(new_summary)
        if not new_summary:
            return
        conn = db()
        conn.execute("UPDATE convs SET summary = ? WHERE id = ?", (new_summary, conv_id))
        conn.commit()
        conn.close()
    except Exception:
        pass


@app.get("/", response_class=HTMLResponse)
def ui():
    return f"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
  <title>{APP_NAME}</title>
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.11.1/styles/github-dark.min.css">
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js" onerror="this.src='https://cdnjs.cloudflare.com/ajax/libs/marked/12.0.2/marked.min.js'"></script>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.11.1/highlight.min.js"></script>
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
    .menu-btn {{ background: #222; color: #fff; border: 1px solid #444; border-radius: 8px; padding: 7px 10px; cursor: pointer; font-size: 14px; flex-shrink: 0; }}
    .brand-title {{ font-weight: 700; font-size: 16px; }}
    #msgs {{ flex: 1; padding: 14px; overflow-y: auto; -webkit-overflow-scrolling: touch; }}
    .msg {{ margin: 10px 0; padding: 11px 13px; border-radius: 12px; max-width: 82%; line-height: 1.5; overflow-wrap: anywhere; }}
    .user {{ background: #2563eb; margin-left: auto; white-space: pre-wrap; }}
    .ai {{ background: #222; border: 1px solid #333; }}
    .ai p {{ margin: 0 0 8px 0; }}
    .ai p:last-child {{ margin-bottom: 0; }}
    .msg img {{ max-width: 100%; max-height: 240px; border-radius: 8px; display: block; margin-bottom: 8px; }}
    .ai-footer {{ margin-top: 8px; display: flex; align-items: center; gap: 10px; font-size: 11px; color: #9ca3af; flex-wrap: wrap; }}
    .speak-btn {{ background: #2b2b2b; color: #e5e7eb; border: 1px solid #444; border-radius: 6px; padding: 2px 8px; font-size: 11px; cursor: pointer; }}
    .speak-btn:hover {{ background: #10b981; color: #000; }}
    .conv-row {{ display: flex; align-items: center; gap: 6px; margin-top: 6px; background: #242424; border-radius: 8px; padding: 7px 8px; }}
    .conv-title {{ flex: 1; cursor: pointer; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: 13px; }}
    .del-btn {{ background: transparent; color: #f87171; border: 1px solid #522; padding: 4px 8px; border-radius: 6px; cursor: pointer; font-size: 12px; flex-shrink: 0; }}
    .del-btn:hover {{ background: #7f1d1d; color: #fff; }}
    .code-wrap {{ position: relative; margin: 10px 0; border-radius: 8px; overflow: hidden; border: 1px solid #374151; background: #0d1117; }}
    .copy-btn {{ position: absolute; top: 8px; right: 8px; background: #374151; color: #fff; border: none; border-radius: 6px; padding: 4px 9px; font-size: 12px; cursor: pointer; z-index: 2; }}
    .copy-btn:hover {{ background: #10b981; color: #000; }}
    pre {{ margin: 0; padding: 34px 12px 12px 12px; overflow-x: auto; }}
    .loader {{ display: inline-flex; gap: 5px; align-items: center; padding: 4px 2px; }}
    .loader span {{ width: 8px; height: 8px; border-radius: 50%; background: #10b981; animation: bounce 1.1s infinite ease-in-out; }}
    .loader span:nth-child(2) {{ animation-delay: 0.15s; }}
    .loader span:nth-child(3) {{ animation-delay: 0.3s; }}
    @keyframes bounce {{ 0%, 80%, 100% {{ transform: translateY(0); opacity: 0.4; }} 40% {{ transform: translateY(-6px); opacity: 1; }} }}
    #previewBar {{ display: none; align-items: center; gap: 10px; padding: 8px 12px; background: #191919; border-top: 1px solid #333; }}
    #previewBar img {{ height: 50px; border-radius: 6px; }}
    form {{ display: flex; gap: 6px; padding: 10px; padding-bottom: calc(10px + env(safe-area-inset-bottom)); border-top: 1px solid #333; background: #161616; align-items: center; }}
    input[type="text"] {{ flex: 1; padding: 11px 12px; border-radius: 8px; border: 1px solid #444; background: #1b1b1b; color: #fff; min-width: 0; font-size: 15px; }}
    .icon-btn {{ padding: 10px; border-radius: 8px; border: 1px solid #444; background: #222; color: #fff; cursor: pointer; font-size: 14px; flex-shrink: 0; }}
    .icon-btn.active {{ background: #dc2626; border-color: #ef4444; }}
    button.primary {{ padding: 10px 13px; border-radius: 8px; border: none; background: #10b981; color: #000; font-weight: 700; cursor: pointer; flex-shrink: 0; }}
    button:disabled {{ opacity: 0.5; cursor: not-allowed; }}
    #backdrop {{ display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.6); z-index: 20; }}
    #camModal {{ display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.88); z-index: 60; align-items: center; justify-content: center; flex-direction: column; gap: 12px; padding: 16px; }}
    #camModal video {{ max-width: 94vw; max-height: 65vh; border-radius: 10px; background: #000; }}

    @media (max-width: 768px) {{
      aside {{ position: fixed; top: 0; left: 0; bottom: 0; width: 78vw; max-width: 300px; transform: translateX(-100%); transition: transform 0.2s ease; }}
      aside.open {{ transform: translateX(0); }}
      #backdrop.open {{ display: block; }}
      .close-side {{ display: inline-block; }}
      .msg {{ max-width: 92%; padding: 10px 12px; font-size: 14px; }}
      .icon-btn {{ padding: 9px; font-size: 13px; }}
      button.primary {{ padding: 9px 11px; font-size: 13px; }}
    }}
  </style>
</head>
<body>
  <div class="app">
    <div id="backdrop" onclick="closeSidebar()"></div>
    <aside id="sidebar">
      <div class="side-top">
        <div style="font-weight:700;font-size:17px;">Chats</div>
        <button class="close-side" type="button" onclick="closeSidebar()">✕</button>
      </div>
      <button id="newChatBtn" class="primary" type="button" onclick="newChat()">+ New Chat</button>
      <div id="list"></div>
    </aside>

    <main>
      <div class="topbar">
        <button class="menu-btn" type="button" onclick="openSidebar()">☰</button>
        <div class="brand-title">{APP_NAME}</div>
      </div>

      <div id="msgs"></div>

      <div id="previewBar">
        <img id="previewImg" alt="preview" />
        <span style="font-size:12px;color:#9ca3af;">Image attached</span>
        <button type="button" class="del-btn" onclick="clearImage()">Remove</button>
      </div>

      <form onsubmit="sendMsg(event)">
        <input id="fileInp" type="file" accept="image/*" style="display:none" onchange="onFilePick(event)" />
        <button type="button" class="icon-btn" title="Upload Media" onclick="document.getElementById('fileInp').click()">📎</button>
        <button type="button" class="icon-btn" title="Camera" onclick="openCamera()">📷</button>
        <button id="micBtn" type="button" class="icon-btn" title="Voice Input" onclick="toggleMic()">🎤</button>
        <input id="inp" type="text" placeholder="Enthenkilum chodikku..." />
        <button id="sendBtn" class="primary" type="submit">Send</button>
      </form>
    </main>
  </div>

  <div id="camModal">
    <video id="camVideo" autoplay playsinline></video>
    <div style="display:flex;gap:10px;">
      <button class="primary" type="button" onclick="capturePhoto()">Capture</button>
      <button class="del-btn" type="button" onclick="closeCamera()">Close</button>
    </div>
  </div>

  <script>
    let currentConv = null;
    let pendingImage = null;
    let camStream = null;
    let recognition = null;
    let listening = false;
    let hasMsgsInCurrent = false;

    function openSidebar() {{
      document.getElementById('sidebar').classList.add('open');
      document.getElementById('backdrop').classList.add('open');
      updateNewChatVisibility();
    }}

    function closeSidebar() {{
      document.getElementById('sidebar').classList.remove('open');
      document.getElementById('backdrop').classList.remove('open');
    }}

    function updateNewChatVisibility() {{
      const btn = document.getElementById('newChatBtn');
      const hasSaved = document.querySelectorAll('#list .conv-row').length > 0;
      btn.style.display = (currentConv || hasMsgsInCurrent || hasSaved) ? 'block' : 'none';
    }}

    function escapeHtml(s) {{
      return String(s || '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
    }}

    function speakText(text) {{
      if (!('speechSynthesis' in window)) return;
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.lang = /[\\u0D00-\\u0D7F]/.test(text) ? 'ml-IN' : 'en-US';
      window.speechSynthesis.speak(u);
    }}

    function renderAiHtml(content, provider) {{
      const raw = String(content || '');
      const html = (typeof marked !== 'undefined') ? marked.parse(raw) : `<pre>${{escapeHtml(raw)}}</pre>`;
      const prov = provider ? `<span>[${{escapeHtml(provider)}}]</span>` : '';
      const safeAttr = encodeURIComponent(raw);
      return `${{html}}<div class="ai-footer">${{prov}}<button class="speak-btn" type="button" onclick="speakText(decodeURIComponent('${{safeAttr}}'))">🔊 Speak</button></div>`;
    }}

    function enhanceCodeBlocks(container) {{
      container.querySelectorAll('pre code').forEach(block => {{
        try {{ if (typeof hljs !== 'undefined') hljs.highlightElement(block); }} catch (_) {{}}
        const pre = block.parentElement;
        if (!pre || (pre.parentElement && pre.parentElement.classList.contains('code-wrap'))) return;
        const wrap = document.createElement('div');
        wrap.className = 'code-wrap';
        const btn = document.createElement('button');
        btn.className = 'copy-btn';
        btn.type = 'button';
        btn.textContent = 'Copy';
        btn.onclick = async () => {{
          try {{ await navigator.clipboard.writeText(block.innerText); btn.textContent = 'Copied!'; }}
          catch (_) {{ btn.textContent = 'Failed'; }}
          setTimeout(() => btn.textContent = 'Copy', 1400);
        }};
        pre.parentNode.insertBefore(wrap, pre);
        wrap.appendChild(btn);
        wrap.appendChild(pre);
      }});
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

    function setImage(dataUrl) {{
      pendingImage = dataUrl;
      const bar = document.getElementById('previewBar');
      const img = document.getElementById('previewImg');
      if (dataUrl) {{ img.src = dataUrl; bar.style.display = 'flex'; }}
      else {{ img.src = ''; bar.style.display = 'none'; }}
    }}
    function clearImage() {{ setImage(null); document.getElementById('fileInp').value = ''; }}

    function onFilePick(e) {{
      const f = e.target.files && e.target.files[0];
      if (!f) return;
      const r = new FileReader();
      r.onload = async () => setImage(await compressDataUrl(r.result, 768, 0.65));
      r.readAsDataURL(f);
    }}

    async function openCamera() {{
      try {{
        camStream = await navigator.mediaDevices.getUserMedia({{ video: {{ facingMode: 'environment' }} }});
        document.getElementById('camVideo').srcObject = camStream;
        document.getElementById('camModal').style.display = 'flex';
      }} catch (err) {{
        alert('Camera error (HTTPS or localhost needed): ' + err.message);
      }}
    }}

    async function capturePhoto() {{
      const video = document.getElementById('camVideo');
      const canvas = document.createElement('canvas');
      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 480;
      canvas.getContext('2d').drawImage(video, 0, 0);
      setImage(await compressDataUrl(canvas.toDataURL('image/jpeg', 0.75), 768, 0.65));
      closeCamera();
    }}

    function closeCamera() {{
      if (camStream) {{ camStream.getTracks().forEach(t => t.stop()); camStream = null; }}
      document.getElementById('camModal').style.display = 'none';
    }}

    function toggleMic() {{
      const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
      const btn = document.getElementById('micBtn');
      if (!SR) {{ alert('Speech recognition not supported in this browser.'); return; }}
      if (listening && recognition) {{ recognition.stop(); return; }}
      recognition = new SR();
      recognition.lang = 'ml-IN';
      recognition.interimResults = false;
      recognition.onstart = () => {{ listening = true; btn.classList.add('active'); }};
      recognition.onresult = (ev) => {{
        const txt = ev.results[0][0].transcript;
        const inp = document.getElementById('inp');
        inp.value = (inp.value ? inp.value + ' ' : '') + txt;
      }};
      recognition.onend = () => {{ listening = false; btn.classList.remove('active'); }};
      recognition.start();
    }}

    async function loadConvs() {{
      const res = await fetch('/api/convs');
      const data = await res.json();
      const el = document.getElementById('list');
      el.innerHTML = '';
      data.forEach(c => {{
        const row = document.createElement('div');
        row.className = 'conv-row';
        const title = document.createElement('div');
        title.className = 'conv-title';
        title.textContent = c.title || 'Untitled';
        title.onclick = () => {{ openConv(c.id); closeSidebar(); }};
        const del = document.createElement('button');
        del.className = 'del-btn';
        del.type = 'button';
        del.textContent = 'Delete';
        del.onclick = (e) => {{ e.stopPropagation(); deleteConv(c.id); }};
        row.appendChild(title); row.appendChild(del); el.appendChild(row);
      }});
      updateNewChatVisibility();
    }}

    async function deleteConv(id) {{
      await fetch(`/api/convs/${{id}}`, {{ method: 'DELETE' }});
      if (currentConv === id) {{
        currentConv = null;
        hasMsgsInCurrent = false;
        document.getElementById('msgs').innerHTML = '';
      }}
      loadConvs();
    }}

    async function openConv(id) {{
      currentConv = id;
      const res = await fetch(`/api/convs/${{id}}/msgs`);
      const msgs = await res.json();
      hasMsgsInCurrent = msgs.length > 0;
      const box = document.getElementById('msgs');
      box.innerHTML = '';
      msgs.forEach(m => {{
        const d = document.createElement('div');
        if (m.role === 'user') {{
          d.className = 'msg user';
          if (m.image_data) {{ const im = document.createElement('img'); im.src = m.image_data; d.appendChild(im); }}
          const t = document.createElement('div'); t.textContent = m.content || ''; d.appendChild(t);
        }} else {{
          d.className = 'msg ai';
          d.innerHTML = renderAiHtml(m.content, m.provider);
          enhanceCodeBlocks(d);
        }}
        box.appendChild(d);
      }});
      box.scrollTop = box.scrollHeight;
      updateNewChatVisibility();
    }}

    function newChat() {{
      currentConv = null;
      hasMsgsInCurrent = false;
      document.getElementById('msgs').innerHTML = '';
      updateNewChatVisibility();
      closeSidebar();
    }}

    async function postChatPayload(payload) {{
      return fetch('/api/chat', {{
        method: 'POST',
        headers: {{'Content-Type': 'application/json'}},
        body: JSON.stringify(payload)
      }});
    }}

    async function sendMsg(e) {{
      e.preventDefault();
      const inp = document.getElementById('inp');
      const sendBtn = document.getElementById('sendBtn');
      const text = inp.value.trim();
      const img = pendingImage;
      if (!text && !img) return;
      inp.value = '';
      clearImage();
      inp.disabled = true;
      sendBtn.disabled = true;
      hasMsgsInCurrent = true;
      updateNewChatVisibility();

      const box = document.getElementById('msgs');
      const u = document.createElement('div');
      u.className = 'msg user';
      if (img) {{ const im = document.createElement('img'); im.src = img; u.appendChild(im); }}
      const ut = document.createElement('div'); ut.textContent = text || '[Image]'; u.appendChild(ut);
      box.appendChild(u);

      const loader = document.createElement('div');
      loader.className = 'msg ai';
      loader.innerHTML = '<div class="loader"><span></span><span></span><span></span></div>';
      box.appendChild(loader);
      box.scrollTop = box.scrollHeight;

      try {{
        let res = await postChatPayload({{conv_id: currentConv, message: text, image_data: img}});
        if (res.status === 404 && currentConv) {{
          currentConv = null;
          res = await postChatPayload({{conv_id: null, message: text, image_data: img}});
        }}
        const data = await res.json();
        currentConv = data.conv_id || currentConv;
        const replyText = data.reply || data.detail || 'Error';
        loader.innerHTML = renderAiHtml(replyText, data.provider);
        enhanceCodeBlocks(loader);
      }} catch (err) {{
        const msg = String(err || '');
        loader.textContent = msg.includes('Failed to fetch')
          ? 'Server waking up (cold start). 10-20s kazhinju വീണ്ടും അയക്കുക.'
          : 'Network error: ' + msg;
      }} finally {{
        inp.disabled = false;
        sendBtn.disabled = false;
        inp.focus();
        box.scrollTop = box.scrollHeight;
        loadConvs();
      }}
    }}

    loadConvs();
  </script>
</body>
</html>
"""


@app.get("/api/convs")
def list_convs():
    conn = db()
    rows = conn.execute("SELECT id, title FROM convs ORDER BY created_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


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
        "SELECT role, content, provider, image_data FROM msgs WHERE conv_id = ? ORDER BY created_at ASC",
        (conv_id,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


@app.post("/api/chat")
async def chat(req: ChatIn):
    global CACHED_GROQ_MODEL
    now = datetime.now(timezone.utc).isoformat()
    conn = db()
    conv_id = req.conv_id
    title = (req.message or "Media chat")[:35]
    if not conv_id:
        conv_id = str(uuid.uuid4())
    conn.execute(
        "INSERT OR IGNORE INTO convs (id, title, summary, created_at) VALUES (?, ?, '', ?)",
        (conv_id, title, now),
    )
    row = conn.execute("SELECT summary FROM convs WHERE id = ?", (conv_id,)).fetchone()
    conn.execute(
        "INSERT INTO msgs VALUES (?, ?, 'user', ?, NULL, ?, ?)",
        (str(uuid.uuid4()), conv_id, req.message, req.image_data, now),
    )
    recent = conn.execute(
        "SELECT role, content FROM msgs WHERE conv_id = ? ORDER BY created_at DESC LIMIT 8",
        (conv_id,),
    ).fetchall()
    hist = "\n".join(
        f"{r['role']}: {r['content']}"
        for r in reversed(recent)
        if not looks_arabic_heavy(r["content"] or "") and not looks_repeat_loop(r["content"] or "")
    )
    clean_summary = sanitize_summary(row["summary"] if row else "")
    prompt = (
        f"Summary: {clean_summary}\nRecent:\n{hist}\nUser: {req.message or 'Analyze the attached image.'}"
        if clean_summary
        else f"Recent:\n{hist}\nUser: {req.message or 'Analyze the attached image.'}"
    )
    ist_now = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A, %d %B %Y, %I:%M %p IST")
    system_prompt = (
        f"You are {APP_NAME}. Current time: {ist_now}. Location: Thiruvananthapuram, India. "
        "Reply only in simple Malayalam, Manglish, or English. Use ``` code blocks for code."
    )
    try:
        reply, provider = await generate(prompt, system_prompt, req.image_data)
    except Exception as e:
        CACHED_GROQ_MODEL = None
        conn.commit()
        conn.close()
        raise HTTPException(502, str(e))
    conn.execute(
        "INSERT INTO msgs VALUES (?, ?, 'assistant', ?, ?, NULL, ?)",
        (
            str(uuid.uuid4()),
            conv_id,
            reply,
            provider,
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    total_msgs = conn.execute(
        "SELECT COUNT(*) AS c FROM msgs WHERE conv_id = ?", (conv_id,)
    ).fetchone()["c"]
    conn.commit()
    conn.close()

    if total_msgs >= 10 and total_msgs % 4 == 0:
        asyncio.create_task(update_rolling_summary(conv_id, clean_summary, recent))

    return {"conv_id": conv_id, "reply": reply, "provider": provider}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
