"""LLM backends behind one small interface: hosted Gemini or a local llama.cpp server."""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from typing import Protocol

from .config import ConfigError, Settings

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """The model could not produce an answer (network, quota, server error)."""


class LLM(Protocol):
    name: str

    def chat(self, messages: list[dict], *, max_tokens: int, temperature: float) -> str: ...


class GeminiLLM:
    """Gemini through Google's `google-genai` SDK. The API key is read when the backend is
    created, not at import time, so the rest of the app works without one."""

    def __init__(self, model: str, api_key: str | None = None):
        key = api_key or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise ConfigError("GOOGLE_API_KEY is not set (put it in .env or the environment).")
        from google import genai

        self.client = genai.Client(api_key=key)
        self.model = model
        self.name = f"gemini:{model}"

    def chat(self, messages: list[dict], *, max_tokens: int, temperature: float) -> str:
        from google.genai import types

        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [
            types.Content(
                role="user" if m["role"] == "user" else "model",
                parts=[types.Part(text=m["content"])],
            )
            for m in messages
            if m["role"] != "system"
        ]
        config = types.GenerateContentConfig(
            system_instruction=system or None,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        try:
            resp = self.client.models.generate_content(
                model=self.model, contents=contents, config=config
            )
        except Exception as e:  # the SDK raises several error types
            raise LLMError(f"Gemini request failed: {e}") from e
        return (resp.text or "").strip()


class LlamaCppLLM:
    """A running llama.cpp `llama-server` (OpenAI-compatible chat API), e.g. Qwen3.5-4B GGUF."""

    def __init__(self, base_url: str, timeout_s: float = 600):
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.timeout_s = timeout_s
        self.name = f"llamacpp:{base_url}"

    def chat(self, messages: list[dict], *, max_tokens: int, temperature: float) -> str:
        body = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": 13,
            # Qwen3-family templates: answer directly, no hidden reasoning block
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        for attempt in (1, 2):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
                    resp = json.loads(r.read())
                break
            except urllib.error.HTTPError as e:
                # 5xx from llama-server is usually transient memory pressure: retry once
                if e.code >= 500 and attempt == 1:
                    log.warning("llama-server returned %d; retrying once", e.code)
                    time.sleep(2)
                    continue
                raise LLMError(f"llama-server request failed: {e}") from e
            except (urllib.error.URLError, OSError) as e:
                raise LLMError(f"cannot reach llama-server at {self.url}: {e}") from e
        return (resp["choices"][0]["message"].get("content") or "").strip()


def make_llm(settings: Settings) -> LLM:
    if settings.llm_backend == "gemini":
        return GeminiLLM(settings.gemini_model)
    return LlamaCppLLM(settings.llamacpp_url)
