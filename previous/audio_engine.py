import whisper
from gtts import gTTS
import os
import tempfile

# Load Whisper model once (Global cache)
# "base" is a good balance between speed and accuracy for CPU.
# Options: "tiny", "base", "small", "medium", "large"
print("Loading Whisper Model...")
stt_model = whisper.load_model("base")

def speech_to_text(audio_file_path):
    """
    Converts audio file to text using OpenAI Whisper (Local).
    """
    try:
        # Transcribe audio
        result = stt_model.transcribe(audio_file_path)
        return result["text"]
    except Exception as e:
        return f"Error in STT: {str(e)}"

def text_to_speech(text, output_filename="response.mp3"):
    """
    Converts text to speech using gTTS and saves as MP3.
    """
    try:
        if not text.strip():
            return None
            
        tts = gTTS(text=text, lang='en')
        tts.save(output_filename)
        return output_filename
    except Exception as e:
        print(f"Error in TTS: {str(e)}")
        return None