"""Speech in and out.

Transcription uses the `SpeechRecognition` package with Google's free web speech endpoint
(needs internet, WAV/AIFF/FLAC input). Speech output uses gTTS and is returned as MP3 bytes,
so no temporary files are left behind.
"""

from __future__ import annotations

import io
import re


class TranscriptionError(Exception):
    """Audio could not be transcribed. The message is meant for the user."""


def transcribe(audio) -> str:
    """Transcribe a WAV/AIFF/FLAC file-like object. Raises TranscriptionError on failure."""
    import speech_recognition as sr

    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(audio) as source:
            data = recognizer.record(source)
        text = recognizer.recognize_google(data)
    except sr.UnknownValueError as e:
        raise TranscriptionError("No speech could be recognised in the audio.") from e
    except sr.RequestError as e:
        raise TranscriptionError(f"The speech service could not be reached: {e}") from e
    except ValueError as e:  # unsupported container (e.g. MP3)
        raise TranscriptionError("Unsupported audio format; use WAV, AIFF or FLAC.") from e
    text = (text or "").strip()
    if not text:
        raise TranscriptionError("No speech could be recognised in the audio.")
    return text


_MARKUP = re.compile(r"[*#`_>]|\[\d+\]")


def speakable(text: str) -> str:
    """Strip Markdown symbols and citation markers that should not be read aloud."""
    return re.sub(r"\s+", " ", _MARKUP.sub("", text)).strip()


def synthesize(text: str, lang: str = "en") -> bytes | None:
    """MP3 bytes for `text`, or None if speech synthesis is unavailable."""
    try:
        from gtts import gTTS

        buf = io.BytesIO()
        gTTS(text=speakable(text), lang=lang).write_to_fp(buf)
        return buf.getvalue()
    except Exception:  # offline or service error: the text answer still stands
        return None
