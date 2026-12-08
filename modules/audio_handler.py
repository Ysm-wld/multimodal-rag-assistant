import tempfile
import speech_recognition as sr
from gtts import gTTS
import os

import re

def text_to_speech(text):
    """
    Converts text to speech using gTTS and returns the path to a temporary MP3 file.
    """
    try:
        # Clean text of markdown symbols that shouldn't be spoken
        # Remove asterisks (*), hashes (#), and backticks (`)
        clean_text = re.sub(r'[\*#`]', '', text)
        
        tts = gTTS(text=clean_text, lang='en')
        # We use delete=False so the file persists long enough for Streamlit to read it
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_file:
            tts.save(tmp_file.name)
            return tmp_file.name
    except Exception as e:
        print(f"TTS Error: {e}")
        return None

def transcribe_audio(audio_file):
    """
    Transcribes an audio file (file-like object or path) to text.
    """
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(audio_file) as source:
            # Adjust for ambient noise for better accuracy
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)
            return text
    except sr.UnknownValueError:
        return "Sorry, I couldn't understand the audio."
    except sr.RequestError as e:
        return f"Could not request results from STT service; {e}"
    except Exception as e:
        return f"Audio Processing Error: {e}"