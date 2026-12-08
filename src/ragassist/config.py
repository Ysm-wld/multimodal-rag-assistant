"""Settings, read from environment variables (and a local .env file) with safe defaults.

Retrieval defaults are the configuration selected by the evaluation in `results/`; the
original course-project values are kept as `ORIGINAL` so they can be reproduced.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields, replace


class ConfigError(ValueError):
    """A setting is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    # generation
    llm_backend: str = "gemini"  # "gemini" | "llamacpp"
    gemini_model: str = "gemini-2.5-flash"
    llamacpp_url: str = "http://127.0.0.1:8080"
    temperature: float = 0.2
    max_tokens: int = 1024
    # retrieval: the configuration chosen by eval/retrieval_eval.py (see results/retrieval/)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chunk_size: int = 500
    chunk_overlap: int = 100
    top_k: int = 4
    reranker_model: str | None = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = 20
    # vision
    ollama_url: str = "http://127.0.0.1:11434"
    vision_model: str = "llava"

    def __post_init__(self) -> None:
        if self.llm_backend not in ("gemini", "llamacpp"):
            raise ConfigError("RAG_LLM_BACKEND must be 'gemini' or 'llamacpp'")
        if self.chunk_size <= 0 or not 0 <= self.chunk_overlap < self.chunk_size:
            raise ConfigError("need chunk_size > 0 and 0 <= chunk_overlap < chunk_size")
        if self.top_k <= 0 or self.rerank_candidates < self.top_k:
            raise ConfigError("need top_k > 0 and rerank_candidates >= top_k")

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None, **overrides) -> Settings:
        """Build settings from `RAG_<FIELD>` variables, then apply keyword overrides."""
        if env is None:
            try:
                from dotenv import load_dotenv

                load_dotenv()
            except ImportError:  # python-dotenv is optional at runtime
                pass
            env = dict(os.environ)
        values: dict = {}
        for f in fields(cls):
            raw = env.get(f"RAG_{f.name.upper()}")
            if raw is None or raw == "":
                continue
            default = getattr(cls, f.name)
            if f.name == "reranker_model":
                values[f.name] = None if raw.lower() in ("none", "off") else raw
            elif isinstance(default, bool):
                values[f.name] = raw.lower() in ("1", "true", "yes")
            elif isinstance(default, int):
                values[f.name] = int(raw)
            elif isinstance(default, float):
                values[f.name] = float(raw)
            else:
                values[f.name] = raw
        values.update(overrides)
        return cls(**values)

    def with_(self, **changes) -> Settings:
        return replace(self, **changes)


# The course project's retrieval settings (MiniLM, 1000/200 character chunks, top 4).
ORIGINAL = Settings(
    embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    chunk_size=1000,
    chunk_overlap=200,
    top_k=4,
    reranker_model=None,
)
