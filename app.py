import streamlit as st
import sqlite3
import asyncio
import edge_tts
import tempfile
import os
import html
import langdetect
from datetime import datetime
from groq import Groq
from google import genai
from google.genai import types

st.set_page_config(page_title="AI", layout="centered", initial_sidebar_state="collapsed")
DB_PATH = "mentor_memory.db"

st.markdown("""
<style>
[data-testid="stSidebar"], [data-testid="collapsedControl"], header[data-testid="stHeader"], footer { display: none !important; }
.stApp { background-color: #060913; color: #f1f5f9; font-family: -apple-system, BlinkMacSystemFont, 'Inter', sans-serif; }
.block-container { max-width: 720px; padding-top: 1.5rem; padding-bottom: 9rem; }
.chat-row { display: flex; width: 100%; margin-bottom: 12px; }
.user-row { justify-content: flex-end; }
.ai-row { justify-content: flex-start; }
.user-bubble { background: linear-gradient(135deg, #2563eb, #1d4ed8); color: #fff; padding: 11px 16px; border-radius: 18px 18px 4px 18px; max-width: 78%; font-size: 15px; line-height: 1.45; }
.ai-bubble { background-color: #111827; color: #e2e8f0; border: 1px solid rgba(148,163,184,0.16); padding: 11px 16px; border-radius: 18px 18px 18px 4px; max-width: 78%; font-size: 15px; line-height: 1.45; }
div[data-testid="stAudioInput"] { position: fixed; bottom: 68px; left: 50%; transform: translateX(-50%); width: min(700px, 92vw); z-index: 999; background-color: #111827; border: 1px solid rgba(96,165,250,0.35); border-radius: 24px; padding: 4px 12px; }
div[data-testid="stChatInput"] > div { background-color: #111827 !important; border: 1px solid rgba(96,165,250,0.35) !important; border-radius: 24px !important; }
div[data-testid="stChatInput"] textarea { color: #f8fafc !important; }
</style>
""", unsafe_allow_html=True)

def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn

with get_db() as conn:
    conn.execute("CREATE TABLE IF NOT EXISTS conversations (id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT, message TEXT, timestamp TEXT)")
    conn.execute("CREATE TABLE IF NOT EXISTS goals (id INTEGER PRIMARY KEY AUTOINCREMENT, goal TEXT, timestamp TEXT)")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "latest_audio" not in st.session_state:
    st.session_state.latest_audio = None

def save_message(role, message):
    with get_db() as conn:
        conn.execute("INSERT INTO conversations (role, message, timestamp) VALUES (?, ?, ?)", (role, message, datetime.now().isoformat()))

def load_memory():
    with get_db() as conn:
        rows = conn.execute("SELECT role, message FROM conversations ORDER BY id DESC LIMIT 6").fetchall()
    return list(reversed(rows))

def save_goal(goal):
    with get_db() as conn:
        conn.execute("INSERT INTO goals (goal, timestamp) VALUES (?, ?)", (goal, datetime.now().isoformat()))

def load_goals():
    with get_db() as conn:
        rows = conn.execute("SELECT goal FROM goals ORDER BY id DESC LIMIT 5").fetchall()
    return [r[0] for r in rows]

GEMINI_KEY = st.secrets.get("GEMINI_API_KEY", "")
GROQ_KEY = st.secrets.get("GROQ_API_KEY", "")

@st.cache_resource
def get_gemini():
    return genai.Client(api_key=GEMINI_KEY)

@st.cache_resource
def get_groq():
    return Groq(api_key=GROQ_KEY)

LANG_MAP = {"english": "en", "tamil": "ta", "hindi": "hi", "telugu": "te", "malayalam": "ml", "kannada": "kn", "spanish": "es", "french": "fr", "arabic": "ar"}

def detect_lang(text):
    try:
        return langdetect.detect(text)
    except Exception:
        return "en"

def transcribe_audio(audio_bytes):
    res = get_groq().audio.transcriptions.create(file=("rec.wav", audio_bytes, "audio/wav"), model="whisper-large-v3-turbo", response_format="verbose_json", temperature=0.0)
    txt = res.text.strip()
    raw_lang = (getattr(res, "language", "") or "").lower().strip()
    lang = LANG_MAP.get(raw_lang, raw_lang[:2] if len(raw_lang) >= 2 else detect_lang(txt))
    return txt, lang

def generate_response(user_text, lang):
    goals = "; ".join(load_goals())
    hist = "\n".join(f"{r}: {m}" for r, m in load_memory())
    prompt = f"You are a fast, warm multilingual AI mentor. Reply in the EXACT same language ({lang}) in 2-3 short, natural sentences.\nGoals: {goals}\n{hist}\nUser: {user_text}"
    res = get_gemini().models.generate_content(
        model="gemini-4-hydrogen",
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.5, max_output_tokens=200, thinking_config=types.ThinkingConfig(thinking_budget=0))
    )
    return res.text.strip() if res.text else "..."

VOICE_MAP = {"ta": "ta-IN-PallaviNeural", "en": "en-US-AriaNeural", "hi": "hi-IN-SwaraNeural", "te": "te-IN-ShrutiNeural", "ml": "ml-IN-SobhanaNeural", "es": "es-ES-ElviraNeural", "fr": "fr-FR-DeniseNeural", "ar": "ar-SA-ZariyahNeural"}

async def _tts(text, lang):
    comm = edge_tts.Communicate(text=text, voice=VOICE_MAP.get(lang, "en-US-AriaNeural"), rate="+10%")
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        p = f.name
    try:
        await comm.save(p)
        return open(p, "rb").read()
    finally:
        if os.path.exists(p):
            os.remove(p)

def process(user_text, lang, voice=False):
    user_text = user_text.strip()
    if not user_text:
        return
    save_message("user", user_text)
    if any(k in user_text.lower() for k in ["goal", "dream", "இலக்கு", "கனவு"]):
        save_goal(user_text)
    st.session_state.messages.append({"role": "user", "content": user_text})
    try:
        ans = generate_response(user_text, lang)
        save_message("assistant", ans)
        st.session_state.messages.append({"role": "assistant", "content": ans})
        st.session_state.latest_audio = asyncio.run(_tts(ans, lang)) if voice else None
    except Exception as e:
        st.error(f"Error: {e}")
        return
    st.rerun()

for m in st.session_state.messages:
    txt = html.escape(m["content"]).replace("\n", "<br>")
    cls = "user-row" if m["role"] == "user" else "ai-row"
    bub = "user-bubble" if m["role"] == "user" else "ai-bubble"
    st.markdown(f'<div class="chat-row {cls}"><div class="{bub}">{txt}</div></div>', unsafe_allow_html=True)

if st.session_state.latest_audio:
    st.audio(st.session_state.latest_audio, format="audio/mp3", autoplay=True)

audio_val = st.audio_input("Mic", label_visibility="collapsed", sample_rate=16000)
user_inp = st.chat_input("Message...")

if user_inp:
    process(user_inp, detect_lang(user_inp), voice=False)

if audio_val:
    b = audio_val.getvalue()
    if st.session_state.get("last_aud") != b:
        st.session_state.last_aud = b
        try:
            t, l = transcribe_audio(b)
            if t:
                process(t, l, voice=True)
        except Exception as e:
            st.error(f"Voice error: {e}")
