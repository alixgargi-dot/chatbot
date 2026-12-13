import hashlib, io, logging, time
import streamlit as st
from google import genai
from google.genai import types
from gtts import gTTS
from pydantic import BaseModel

st.set_page_config(page_title="Health Buddy")

SYSTEM = """You are Health Buddy, a friendly health voice assistant.
Always reply in simple English, even if the user speaks another language.
Use 1 or 2 short sentences, no lists or emojis. Ask one question at a time.
You are not a doctor: do not confirm diseases or give prescription drugs or doses.
For chest pain, trouble breathing, fainting, stroke signs, heavy bleeding,
poisoning or self-harm thoughts, first say to call 112 or go to a hospital.
In 'heard' write what the user said, translated to English. In 'reply' answer."""

class Turn(BaseModel):
    heard: str
    reply: str

@st.cache_resource
def get_client():
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"],
                        http_options=types.HttpOptions(timeout=30_000))

def think(wav, history):
    contents = []
    for t in history[-4:]:
        contents.append(types.Content(role="user", parts=[types.Part(text=t.heard)]))
        contents.append(types.Content(role="model", parts=[types.Part(text=t.reply)]))
    contents.append(types.Content(role="user", parts=[
        types.Part.from_bytes(data=wav, mime_type="audio/wav")]))
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        response_mime_type="application/json", response_schema=Turn,
        thinking_config=types.ThinkingConfig(thinking_level="minimal"))
    for model in ["gemini-3.5-flash-lite", "gemini-3.6-flash"]:
        try:
            res = get_client().models.generate_content(
                model=model, contents=contents, config=config)
            if res.parsed:
                return res.parsed
        except Exception:
            logging.exception("model %s failed", model)
    raise RuntimeError("Models are busy")

def speak(text):
    buf = io.BytesIO()
    gTTS(text, lang="en", tld="co.in").write_to_fp(buf)
    return buf.getvalue()

st.title("Health Buddy")
st.caption("This is not a doctor. In an emergency, call 112.")
history = st.session_state.setdefault("history", [])

audio = st.audio_input("Press the mic, speak, then press stop")
if audio:
    wav = audio.getvalue()
    audio_id = hashlib.sha256(wav).hexdigest()
    if audio_id != st.session_state.get("last_id"):
        st.session_state.last_id = audio_id
        try:
            start = time.time()
            with st.spinner("Thinking..."):
                turn = think(wav, history)
            thought = time.time()
            live = st.empty()
            live.info(turn.reply)
            st.audio(speak(turn.reply), format="audio/mp3", autoplay=True)
            live.empty()
            history.append(turn)
            st.caption(f"Answer: {thought - start:.1f}s, voice: {time.time() - thought:.1f}s")
        except Exception as e:
            logging.exception("turn failed")
            st.error(f"Something went wrong ({type(e).__name__}). Record again.")

for t in reversed(history):
    st.text("You: " + t.heard)
    st.text("Bot: " + t.reply)
