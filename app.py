import streamlit as st
import sqlite3
import asyncio
import edge_tts
import tempfile
import os
import langdetect
from datetime import datetime
from groq import Groq
from google import genai
from google.genai import types


# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Global AI Mentor",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

DB_PATH = "mentor_memory.db"


# ==========================================
# VECTOR ICONS
# ==========================================

ICONS = {
    "brain": """
    <svg viewBox="0 0 24 24" fill="none"
    stroke="currentColor" stroke-width="1.7"
    stroke-linecap="round" stroke-linejoin="round">
    <path d="M12 3a4 4 0 0 0-7 3 4 4 0 0 0-1 7
    4 4 0 0 0 3 6 4 4 0 0 0 5 2z"/>
    <path d="M12 3a4 4 0 0 1 7 3 4 4 0 0 1 1 7
    4 4 0 0 1-3 6 4 4 0 0 1-5 2z"/>
    <path d="M12 3v18M7 8h2m6 0h2M6 14h3m6 0h3"/>
    </svg>
    """,

    "microphone": """
    <svg viewBox="0 0 24 24" fill="none"
    stroke="currentColor" stroke-width="1.7"
    stroke-linecap="round" stroke-linejoin="round">
    <rect x="9" y="2" width="6" height="13" rx="3"/>
    <path d="M5 10v2a7 7 0 0 0 14 0v-2"/>
    <path d="M12 19v3m-4 0h8"/>
    </svg>
    """,

    "message": """
    <svg viewBox="0 0 24 24" fill="none"
    stroke="currentColor" stroke-width="1.7"
    stroke-linecap="round" stroke-linejoin="round">
    <path d="M21 11.5a8.4 8.4 0 0 1-.9 3.8
    8.5 8.5 0 0 1-7.6 4.7 8.4 8.4 0 0 1-3.8-.9
    L3 21l1.9-5.7a8.4 8.4 0 0 1-.9-3.8
    8.5 8.5 0 0 1 4.7-7.6 8.4 8.4 0 0 1 3.8-.9h.5
    a8.5 8.5 0 0 1 8 8z"/>
    </svg>
    """,

    "target": """
    <svg viewBox="0 0 24 24" fill="none"
    stroke="currentColor" stroke-width="1.7"
    stroke-linecap="round" stroke-linejoin="round">
    <circle cx="12" cy="12" r="9"/>
    <circle cx="12" cy="12" r="5"/>
    <circle cx="12" cy="12" r="1"/>
    </svg>
    """,

    "volume": """
    <svg viewBox="0 0 24 24" fill="none"
    stroke="currentColor" stroke-width="1.7"
    stroke-linecap="round" stroke-linejoin="round">
    <path d="M11 5 6 9H3v6h3l5 4z"/>
    <path d="M15.5 8.5a5 5 0 0 1 0 7"/>
    <path d="M19 5a10 10 0 0 1 0 14"/>
    </svg>
    """
}


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
);

.stApp {
    background: #080d18;
    color: #e8efff;
    font-family: 'Inter', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

section[data-testid="stSidebar"] {
    background: #0d1525;
    border-right: 1px solid #1e2c43;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
}

.brand {
    font-size: 30px;
    font-weight: 800;
    letter-spacing: -1px;
    color: #eaf2ff;
}

.brand span {
    color: #5b9bff;
}

.subtitle {
    color: #8294b2;
    font-size: 13px;
    margin-top: 8px;
}

.section-title {
    font-size: 17px;
    font-weight: 700;
    color: #e8efff;
    margin-bottom: 15px;
}

.card {
    background: #111c30;
    border: 1px solid #223451;
    border-radius: 14px;
    padding: 20px;
    min-height: 115px;
}

.card-title {
    color: #8da1c0;
    font-size: 12px;
}

.card-value {
    color: #ffffff;
    font-size: 23px;
    font-weight: 700;
    margin-top: 12px;
}

.icon {
    width: 24px;
    height: 24px;
    color: #69a5ff;
    display: inline-block;
    vertical-align: middle;
}

.stButton button {
    background: #2563eb;
    color: white;
    border: 1px solid #3677f5;
    border-radius: 9px;
    font-weight: 600;
    min-height: 42px;
}

.stButton button:hover {
    background: #3478f6;
    border-color: #5c98ff;
    color: white;
}

div[data-testid="stChatMessage"] {
    background: #111c30;
    border: 1px solid #243653;
    border-radius: 13px;
    padding: 15px;
    margin-bottom: 12px;
}

div[data-testid="stChatInput"] {
    border-color: #304563;
}

input, textarea {
    color: white !important;
}

hr {
    border-color: #223451;
}

.footer {
    text-align: center;
    color: #62748e;
    font-size: 11px;
    padding: 25px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# DATABASE
# ==========================================

def get_db():

    conn = sqlite3.connect(
        DB_PATH,
        timeout=30
    )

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


# ==========================================
# SESSION
# ==========================================

if "user_id" not in st.session_state:
    st.session_state.user_id = "default"

if "messages" not in st.session_state:
    st.session_state.messages = []


USER_ID = st.session_state.user_id


# ==========================================
# DATABASE FUNCTIONS
# ==========================================

def save_message(role, message, language):

    with get_db() as conn:

        conn.execute("""
        INSERT INTO conversations
        (user_id, role, message, language, timestamp)
        VALUES (?, ?, ?, ?, ?)
        """, (
            USER_ID,
            role,
            message,
            language,
            datetime.now().isoformat()
        ))


def load_memory():

    with get_db() as conn:

        rows = conn.execute("""
        SELECT role, message, language
        FROM conversations
        WHERE user_id = ?
        ORDER BY id DESC
        LIMIT 30
        """, (USER_ID,)).fetchall()

    return list(reversed(rows))


def save_goal(goal):

    with get_db() as conn:

        conn.execute("""
        INSERT INTO goals
        (user_id, goal, timestamp)
        VALUES (?, ?, ?)
        """, (
            USER_ID,
            goal,
            datetime.now().isoformat()
        ))


def load_goals():

    with get_db() as conn:

        rows = conn.execute("""
        SELECT goal
        FROM goals
        WHERE user_id = ?
        ORDER BY id DESC
        LIMIT 30
        """, (USER_ID,)).fetchall()

    return [row[0] for row in rows]


def clear_memory():

    with get_db() as conn:

        conn.execute(
            "DELETE FROM conversations WHERE user_id=?",
            (USER_ID,)
        )

        conn.execute(
            "DELETE FROM goals WHERE user_id=?",
            (USER_ID,)
        )

    st.session_state.messages = []


# ==========================================
# API KEYS
# ==========================================

def get_secret(name):

    try:
        return st.secrets.get(name, "")

    except Exception:
        return ""


# ==========================================
# LANGUAGE DETECTION
# ==========================================

LANGUAGE_NAMES = {
    "english": "en",
    "tamil": "ta",
    "hindi": "hi",
    "telugu": "te",
    "malayalam": "ml",
    "kannada": "kn",
    "bengali": "bn",
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "japanese": "ja",
    "chinese": "zh",
    "arabic": "ar",
    "russian": "ru",
    "italian": "it",
    "portuguese": "pt",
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


# ==========================================
# GROQ WHISPER
# ==========================================

def transcribe_audio(audio_bytes, groq_key):

    if not groq_key:
        raise ValueError("Groq API key is missing.")

    client = Groq(api_key=groq_key)

    result = client.audio.transcriptions.create(

        file=(
            "recording.wav",
            audio_bytes,
            "audio/wav"
        ),

        model="whisper-large-v3-turbo",

        response_format="verbose_json",

        temperature=0.0
    )

    transcript = result.text.strip()

    language = normalize_language(
        getattr(result, "language", None),
        transcript
    )

    return transcript, language


# ==========================================
# AI SYSTEM PROMPT
# ==========================================

SYSTEM_PROMPT = """
You are GLOBAL AI MENTOR, an intelligent multilingual AI mentor.

YOUR PURPOSE:

Help people learn, think, discover, solve problems
and develop practical skills.

LANGUAGE:

1. Identify the language of the latest user message.
2. Respond in exactly that language.
3. Support Tamil, English, Hindi and other languages.
4. Never unnecessarily translate the user's message.
5. Maintain the same language throughout the response.

EMOTIONAL INTELLIGENCE:

1. Identify possible emotional signals in the message.
2. Adapt your response to the user's emotional context.
3. Never claim certainty about someone's emotions.
4. Respond calmly and respectfully.

MEMORY:

1. Use the supplied conversation history.
2. Remember relevant goals and preferences.
3. Recall previous discussions when requested.
4. Never invent memories.
5. Distinguish saved information from assumptions.

MENTORING:

1. Give practical and realistic advice.
2. Break complex subjects into understandable steps.
3. Challenge incorrect assumptions.
4. Encourage independent thinking.
5. Explain technical concepts clearly.
6. Avoid unnecessary motivational speeches.

SAFETY:

Do not encourage dangerous activities.
Do not pretend to be a human.
Do not claim to have performed actions you did not perform.

RESPONSE STYLE:

Intelligent, clear, direct, empathetic and useful.
"""


# ==========================================
# MEMORY CONTEXT
# ==========================================

def build_memory_context():

    history = load_memory()

    goals = load_goals()

    context = "\nUSER'S SAVED GOALS:\n"

    for goal in goals:
        context += "- " + goal + "\n"

    context += "\nRECENT CONVERSATIONS:\n"

    for role, message, language in history[-15:]:

        context += (
            f"{role.upper()}: {message}\n"
        )

    return context


# ==========================================
# GEMINI AI
# ==========================================

def generate_response(user_text, language, gemini_key):

    if not gemini_key:
        raise ValueError("Gemini API key is missing.")

    client = genai.Client(
        api_key=gemini_key
    )

    memory = build_memory_context()

    prompt = f"""
{SYSTEM_PROMPT}

{memory}

CURRENT MESSAGE LANGUAGE: {language}

LATEST USER MESSAGE:
{user_text}

Respond in the exact language of the latest user message.
"""

    response = client.models.generate_content(

        model="gemini-flash-latest",

        contents=prompt,

        config=types.GenerateContentConfig(

            temperature=0.65,

            max_output_tokens=1500

        )
    )

    answer = response.text

    if not answer:
        raise ValueError("The AI returned an empty response.")

    return answer.strip()


# ==========================================
# GOAL DETECTION
# ==========================================

GOAL_KEYWORDS = [

    "my goal is",
    "my dream is",
    "i want to become",
    "i want to build",
    "my ambition is",
    "என் இலக்கு",
    "என் கனவு",
    "நான் ஆக வேண்டும்",
    "मेरा लक्ष्य"

]


def is_goal(text):

    text = text.lower()

    return any(
        keyword in text
        for keyword in GOAL_KEYWORDS
    )


# ==========================================
# EDGE TTS
# ==========================================

VOICE_MAP = {

    "ta": "ta-IN-PallaviNeural",
    "en": "en-US-AriaNeural",
    "hi": "hi-IN-SwaraNeural",
    "te": "te-IN-ShrutiNeural",
    "ml": "ml-IN-SobhanaNeural",
    "es": "es-ES-ElviraNeural",
    "fr": "fr-FR-DeniseNeural",
    "de": "de-DE-KatjaNeural",
    "ja": "ja-JP-NanamiNeural",
    "zh": "zh-CN-XiaoxiaoNeural",
    "ar": "ar-SA-ZariyahNeural",
    "pt": "pt-BR-FranciscaNeural",
    "ru": "ru-RU-SvetlanaNeural",
    "it": "it-IT-ElsaNeural",
    "ko": "ko-KR-SunHiNeural",
    "bn": "bn-IN-TanishaaNeural"

}


@st.cache_data(ttl=86400)
def get_available_voices():

    async def fetch():

        voices = await edge_tts.list_voices()

        return [
            {
                "name": voice["ShortName"],
                "locale": voice["Locale"]
            }
            for voice in voices
        ]

    return asyncio.run(fetch())


async def create_speech(text, language):

    voices = get_available_voices()

    voice = VOICE_MAP.get(language)

    available = {
        item["name"]: item
        for item in voices
    }

    if voice not in available:

        matching = [
            item["name"]
            for item in voices
            if item["locale"].lower().startswith(
                language.lower() + "-"
            )
        ]

        voice = matching[0] if matching else "en-US-AriaNeural"

    communicator = edge_tts.Communicate(
        text=text,
        voice=voice
    )

    with tempfile.NamedTemporaryFile(
        suffix=".mp3",
        delete=False
    ) as temp:

        path = temp.name

    try:

        await communicator.save(path)

        with open(path, "rb") as file:
            return file.read()

    finally:

        if os.path.exists(path):
            os.remove(path)


def generate_speech(text, language):

    return asyncio.run(
        create_speech(text, language)
    )


# ==========================================
# PROCESS MESSAGE
# ==========================================

def process_message(
    user_text,
    language,
    gemini_key
):

    user_text = user_text.strip()

    if not user_text:
        return

    save_message(
        "user",
        user_text,
        language
    )

    if is_goal(user_text):
        save_goal(user_text)

    st.session_state.messages.append({
        "role": "user",
        "content": user_text,
        "language": language
    })

    with st.spinner("Processing your message..."):

        try:

            answer = generate_response(
                user_text,
                language,
                gemini_key
            )

            save_message(
                "assistant",
                answer,
                language
            )

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "language": language
            })

        except Exception as error:

            st.error(f"AI error: {error}")

            return

    st.rerun()


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        '<div class="brand">GLOBAL <span>MENTOR</span></div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">Multilingual Intelligence Platform</p>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### API Configuration")

    gemini_key = st.text_input(
        "Gemini API Key",
        value=get_secret("GEMINI_API_KEY"),
        type="password"
    )

    groq_key = st.text_input(
        "Groq API Key",
        value=get_secret("GROQ_API_KEY"),
        type="password"
    )

    st.divider()

    st.markdown("### Memory")

    goals = load_goals()

    st.metric(
        "Saved goals",
        len(goals)
    )

    for goal in goals[-5:]:
        st.caption(goal)

    st.divider()

    if st.button(
        "Clear conversation memory",
        use_container_width=True
    ):

        clear_memory()

        st.rerun()


# ==========================================
# MAIN HEADER
# ==========================================

st.markdown(
    """
    <div class="brand">
        GLOBAL <span>AI MENTOR</span>
    </div>
    <div class="subtitle">
        One intelligent mentor. Every language. Continuous learning.
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")


# ==========================================
# DASHBOARD
# ==========================================

history = load_memory()

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown(
        f"""
        <div class="card">
            <div class="card-title">CONVERSATIONS</div>
            <div class="card-value">{len(history)}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:

    st.markdown(
        f"""
        <div class="card">
            <div class="card-title">SAVED GOALS</div>
            <div class="card-value">{len(goals)}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col3:

    st.markdown(
        """
        <div class="card">
            <div class="card-title">AI ENGINE</div>
            <div class="card-value">Gemini 2.5</div>
        </div>
        """,
        unsafe_allow_html=True
    )


st.divider()


# ==========================================
# CHAT INTERFACE
# ==========================================

st.markdown(
    '<div class="section-title">Conversation</div>',
    unsafe_allow_html=True
)

if not st.session_state.messages:

    st.info(
        "Start a conversation using text or voice."
    )

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(message["content"])


# ==========================================
# TEXT INPUT
# ==========================================

user_input = st.chat_input(
    "Write your message..."
)

if user_input:

    language = detect_language(user_input)

    process_message(
        user_input,
        language,
        gemini_key
    )


# ==========================================
# VOICE INPUT
# ==========================================

st.divider()

st.markdown(
    '<div class="section-title">Voice Interaction</div>',
    unsafe_allow_html=True
)

audio_value = st.audio_input(
    "Record your message",
    sample_rate=16000
)

if audio_value:

    st.audio(audio_value)

    if st.button(
        "Transcribe and send",
        use_container_width=True
    ):

        try:

            with st.spinner("Transcribing audio..."):

                transcript, language = transcribe_audio(
                    audio_value.getvalue(),
                    groq_key
                )

            if transcript:

                st.write("Recognized speech:")

                st.info(transcript)

                process_message(
                    transcript,
                    language,
                    gemini_key
                )

            else:

                st.warning("No speech detected.")

        except Exception as error:

            st.error(
                f"Transcription error: {error}"
            )


# ==========================================
# AI VOICE OUTPUT
# ==========================================

st.divider()

st.markdown(
    '<div class="section-title">Voice Response</div>',
    unsafe_allow_html=True
)

last_response = next(
    (
        message
        for message in reversed(
            st.session_state.messages
        )
        if message["role"] == "assistant"
    ),
    None
)

if last_response:

    if st.button(
        "Generate AI Voice",
        use_container_width=True
    ):

        try:

            with st.spinner("Generating speech..."):

                audio = generate_speech(
                    last_response["content"],
                    last_response["language"]
                )

            st.audio(
                audio,
                format="audio/mp3"
            )

        except Exception as error:

            st.error(
                f"Speech error: {error}"
            )


# ==========================================
# FOOTER
# ==========================================

st.markdown(
    """
    <div class="footer">
        GLOBAL AI MENTOR<br><br>
        Gemini Intelligence | Groq Speech Recognition |
        Edge Neural Voice
    </div>
    """,
    unsafe_allow_html=True
)
