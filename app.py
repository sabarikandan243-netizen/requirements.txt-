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

st.set_page_config(
    page_title="AI",
    layout="centered",
    initial_sidebar_state="collapsed"
)

DB_PATH = "mentor_memory.db"

st.markdown("""
<style>
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
header[data-testid="stHeader"],
footer {
    display: none !important;
}

.stApp {
    background-color: #060913;
    color: #f1f5f9;
    font-family: -apple-system, BlinkMacSystemFont, 'Inter', sans-serif;
}

.block-container {
    max-width: 720px;
    padding-top: 1.5rem;
    padding-bottom: 9rem;
}

.chat-row {
    display: flex;
    width: 100%;
    margin-bottom: 12px;
}

.user-row {
    justify-content: flex-end;
}

.ai-row {
    justify-content: flex-start;
}

.user-bubble {
    background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
    color: #ffffff;
    padding: 11px 16px;
    border-radius: 18px 18px 4px 18px;
    max-width: 78%;
    font-size: 15px;
    line-height: 1.45;
    box-shadow: 0 4px 14px rgba(37, 99, 235, 0.25);
    word-wrap: break-word;
}

.ai-bubble {
    background-color: #111827;
    color: #e2e8f0;
    border: 1px solid rgba(148, 163, 184, 0.16);
    padding: 11px 16px;
    border-radius: 18px 18px 18px 4px;
    max-width: 78%;
    font-size: 15px;
    line-height: 1.45;
    word-wrap: break-word;
}

div[data-testid="stAudioInput"] {
    position: fixed;
    bottom: 68px;
    left: 50%;
    transform: translateX(-50%);
    width: min(700px, 92vw);
    z-index: 999;
    background-color: #111827;
    border: 1px solid rgba(96, 165, 250, 0.35);
    border-radius: 24px;
    padding: 4px 12px;
}

div[data-testid="stChatInput"] {
    background: transparent !important;
}

div[data-testid="stChatInput"] > div {
    background-color: #111827 !important;
    border: 1px solid rgba(96, 165, 250, 0.35) !important;
    border-radius: 24px !important;
}

div[data-testid="stChatInput"] textarea {
    color: #f8fafc !important;
}
</style>
""", unsafe_allow_html=True)

def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn

def initialize_database():
    with get_db() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            role TEXT NOT NULL,
            message TEXT NOT NULL,
            language TEXT,
            timestamp TEXT
        )
        """)
        conn.execute("""
        CREATE TABLE IF NOT EXISTS goals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            goal TEXT NOT NULL,
            timestamp TEXT
        )
        """)

initialize_database()

if "user_id" not in st.session_state:
    st.session_state.user_id = "default"

if "messages" not in st.session_state:
    st.session_state.messages = []

if "latest_audio" not in st.session_state:
    st.session_state.latest_audio = None

USER_ID = st.session_state.user_id

def save_message(role, message, language):
    with get_db() as conn:
        conn.execute(
            "INSERT INTO conversations (user_id, role, message, language, timestamp) VALUES (?, ?, ?, ?, ?)",
            (USER_ID, role, message, language, datetime.now().isoformat())
        )

def load_memory():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT role, message FROM conversations WHERE user_id = ? ORDER BY id DESC LIMIT 6",
            (USER_ID,)
        ).fetchall()
    return list(reversed(rows))

def save_goal(goal):
    with get_db() as conn:
        conn.execute(
            "INSERT INTO goals (user_id, goal, timestamp) VALUES (?, ?, ?)",
            (USER_ID, goal, datetime.now().isoformat())
        )

def load_goals():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT goal FROM goals WHERE user_id = ? ORDER BY id DESC LIMIT 5",
            (USER_ID,)
        ).fetchall()
    return [row[0] for row in rows]

def get_secret(name):
    try:
        return st.secrets.get(name, "")
    except Exception:
        return ""

GEMINI_KEY = get_secret("GEMINI_API_KEY")
GROQ_KEY = get_secret("GROQ_API_KEY")

@st.cache_resource
def get_gemini_client(api_key):
    return genai.Client(api_key=api_key) if api_key else None

@st.cache_resource
def get_groq_client(api_key):
    return Groq(api_key=api_key) if api_key else None

LANGUAGE_NAMES = {
    "english": "en", "tamil": "ta", "hindi": "hi", "telugu": "te",
    "malayalam": "ml", "kannada": "kn", "bengali": "bn", "spanish": "es",
    "french": "fr", "german": "de", "japanese": "ja", "chinese": "zh",
    "arabic": "ar", "russian": "ru", "italian": "it", "portuguese": "pt",
    "korean": "ko"
}

def detect_language(text):
    try:
        return langdetect.detect(text)
    except Exception:
        return "en"

def normalize_language(language, text):
    if language:
        language = language.lower().strip()
        if language in LANGUAGE_NAMES:
            return LANGUAGE_NAMES[language]
        if len(language) == 2:
            return language
    return detect_language(text)

def transcribe_audio(audio_bytes):
    client = get_groq_client(GROQ_KEY)
    if not client:
        raise ValueError("Groq API key missing.")
    result = client.audio.transcriptions.create(
        file=("recording.wav", audio_bytes, "audio/wav"),
        model="whisper-large-v3-turbo",
        response_format="verbose_json",
        temperature=0.0
    )
    transcript = result.text.strip()
    language = normalize_language(getattr(result, "language", None), transcript)
    return transcript, language

SYSTEM_PROMPT = "You are a fast, warm, multilingual AI mentor. Reply in the EXACT same language as the user (Tamil, English, etc.) in 2-3 short, natural sentences. Remember user goals silently."

def build_memory_context():
    history = load_memory()
    goals = load_goals()
    parts = []
    if goals:
        parts.append("Goals: " + "; ".join(goals))
    if history:
        parts.append("\n".join(f"{r}: {m}" for r, m in history))
    return "\n".join(parts)

def generate_response(user_text, language):
    client = get_gemini_client(GEMINI_KEY)
    if not client:
        raise ValueError("Gemini API key missing.")
    mem = build_memory_context()
    prompt = f"{SYSTEM_PROMPT}\n{mem}\nLang:{language}\nUser:{user_text}"

    response = client.models.generate_content(
        model="gemini-4-hydrogen",
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.5,
            max_output_tokens=220,
            thinking_config=types.ThinkingConfig(thinking_budget=0)
        )
    )
    return response.text.strip() if response.text else "..."

GOAL_KEYWORDS = [
    "my goal is", "my dream is", "i want to become", "i want to build",
    "my ambition is", "என் இலக்கு", "என் கனவு", "நான் ஆக வேண்டும்", "मेरा लक्ष्य"
]

def is_goal(text):
    return any(k in text.lower() for k in GOAL_KEYWORDS)

VOICE_MAP = {
    "ta": "ta-IN-PallaviNeural", "en": "en-US-AriaNeural",
    "hi": "hi-IN-SwaraNeural", "te": "te-IN-ShrutiNeural",
    "ml": "ml-IN-SobhanaNeural", "es": "es-ES-ElviraNeural",
    "fr": "fr-FR-DeniseNeural", "de": "de-DE-KatjaNeural",
    "ja": "ja-JP-NanamiNeural", "zh": "zh-CN-XiaoxiaoNeural",
    "ar": "ar-SA-ZariyahNeural", "pt": "pt-BR-FranciscaNeural",
    "ru": "ru-RU-SvetlanaNeural", "it": "it-IT-ElsaNeural",
    "ko": "ko-KR-SunHiNeural", "bn": "bn-IN-TanishaaNeural"
}

async def create_speech(text, language):
    voice = VOICE_MAP.get(language, "en-US-AriaNeural")
    communicator = edge_tts.Communicate(text=text, voice=voice, rate="+10%")
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as temp:
        path = temp.name
    try:
        await communicator.save(path)
        with open(path, "rb") as file:
            return file.read()
    finally:
        if os.path.exists(path):
            os.remove(path)

def generate_speech(text, language):
    return asyncio.run(create_speech(text, language))

def process_message(user_text, language, auto_voice=False):
    user_text = user_text.strip()
    if not user_text:
        return

    save_message("user", user_text, language)
    if is_goal(user_text):
        save_goal(user_text)

    st.session_state.messages.append({"role": "user", "content": user_text})

    try:
        answer = generate_response(user_text, language)
        save_message("assistant", answer, language)
        st.session_state.messages.append({"role": "assistant", "content": answer})
        if auto_voice:
            st.session_state.latest_audio = generate_speech(answer, language)
        else:
            st.session_state.latest_audio = None
    except Exception as error:
        st.error(f"Error: {error}")
        return

    st.rerun()

for msg in st.session_state.messages:
    safe_text = html.escape(msg["content"]).replace("\n", "<br>")
    if msg["role"] == "user":
        st.markdown(f'<div class="chat-row user-row"><div class="user-bubble">{safe_text}</div></div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="chat-row ai-row"><div class="ai-bubble">{safe_text}</div></div>', unsafe_allow_html=True)

if st.session_state.latest_audio:
    st.audio(st.session_state.latest_audio, format="audio/mp3", autoplay=True)

audio_value = st.audio_input("Mic", label_visibility="collapsed", sample_rate=16000)
user_input = st.chat_input("Message...")

if user_input:
    language = detect_language(user_input)
    process_message(user_input, language, auto_voice=False)

if audio_value:
    audio_bytes = audio_value.getvalue()
    if st.session_state.get("last_processed_audio") != audio_bytes:
        st.session_state.last_processed_audio = audio_bytes
        try:
