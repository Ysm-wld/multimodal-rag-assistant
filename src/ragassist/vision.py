"""Image question answering with a local LLaVA model served by Ollama."""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request


class VisionError(RuntimeError):
    """The vision model could not answer. The message is meant for the user."""


def ask_image(
    image_bytes: bytes,
    question: str,
    *,
    model: str = "llava",
    ollama_url: str = "http://127.0.0.1:11434",
    timeout_s: float = 300,
) -> str:
    body = {
        "model": model,
        "prompt": question,
        "images": [base64.b64encode(image_bytes).decode("ascii")],
        "stream": False,
    }
    req = urllib.request.Request(
        ollama_url.rstrip("/") + "/api/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            resp = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise VisionError(f"Ollama error {e.code}: is the '{model}' model pulled?") from e
    except (urllib.error.URLError, OSError) as e:
        raise VisionError(f"Cannot reach Ollama at {ollama_url}. Is it running?") from e
    text = (resp.get("response") or "").strip()
    if not text:
        raise VisionError("The vision model returned an empty answer.")
    return text
