"""The RAG pipeline: ingest → chunk → embed/index → retrieve (→ rerank) → grounded answer."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from langchain_core.documents import Document

from .config import Settings
from .llm import LLM, make_llm
from .prompting import build_messages, describe_source, is_abstention, parse_citations
from .retrieval import (
    CrossEncoderReranker,
    Hit,
    SentenceTransformerEmbeddings,
    VectorIndex,
    split_documents,
)


@dataclass
class Citation:
    number: int
    location: str  # e.g. "report.pdf, p. 3"
    text: str


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    retrieved: list[Hit] = field(default_factory=list)
    abstained: bool = False
    grounded: bool = False  # True when documents were searched for this answer
    seconds: dict[str, float] = field(default_factory=dict)


class RagPipeline:
    def __init__(
        self,
        settings: Settings,
        *,
        embeddings=None,
        llm: LLM | None = None,
        reranker: CrossEncoderReranker | None = None,
    ):
        self.settings = settings
        self.embeddings = embeddings or SentenceTransformerEmbeddings(settings.embedding_model)
        self.index = VectorIndex(self.embeddings)
        self._llm = llm
        if reranker is None and settings.reranker_model:
            reranker = CrossEncoderReranker(settings.reranker_model)
        self.reranker = reranker

    @property
    def llm(self) -> LLM:
        if self._llm is None:  # created on first use, so indexing works without a key
            self._llm = make_llm(self.settings)
        return self._llm

    @property
    def has_documents(self) -> bool:
        return self.index.n_chunks > 0

    def add_documents(self, docs: list[Document]) -> int:
        chunks = split_documents(docs, self.settings.chunk_size, self.settings.chunk_overlap)
        return self.index.add(chunks)

    def clear(self) -> None:
        self.index.clear()

    def retrieve(self, question: str) -> list[Hit]:
        s = self.settings
        if self.reranker is None:
            return self.index.search(question, s.top_k)
        candidates = self.index.search(question, s.rerank_candidates)
        return self.reranker.rerank(question, candidates, s.top_k)

    def answer(self, question: str, history: list[tuple[str, str]] | None = None) -> Answer:
        t0 = time.perf_counter()
        hits = self.retrieve(question) if self.has_documents else []
        t1 = time.perf_counter()
        messages = build_messages(question, hits, history)
        text = self.llm.chat(
            messages, max_tokens=self.settings.max_tokens, temperature=self.settings.temperature
        )
        t2 = time.perf_counter()
        cited = parse_citations(text, len(hits))
        citations = [
            Citation(n, describe_source(hits[n - 1].doc.metadata), hits[n - 1].doc.page_content)
            for n in cited
        ]
        return Answer(
            text=text,
            citations=citations,
            retrieved=hits,
            abstained=bool(hits) and is_abstention(text),
            grounded=bool(hits),
            seconds={"retrieve": t1 - t0, "generate": t2 - t1},
        )
