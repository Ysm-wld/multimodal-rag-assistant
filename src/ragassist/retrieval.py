"""Chunking, embeddings, the FAISS index, and optional cross-encoder reranking."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Some retrieval models expect an instruction on the query side only.
QUERY_PREFIXES = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


def split_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split into overlapping chunks. Each chunk keeps its source metadata plus
    `start_index` (character offset in its parent document) and a stable `chunk_id`."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True
    )
    chunks = splitter.split_documents(docs)
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = i
    return chunks


class SentenceTransformerEmbeddings(Embeddings):
    """Normalised sentence-transformer embeddings, so FAISS L2 distance maps to cosine."""

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size
        self.query_prefix = QUERY_PREFIXES.get(model_name, "")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vecs = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return vecs.tolist()

    def embed_query(self, text: str) -> list[float]:
        vec = self.model.encode(self.query_prefix + text, normalize_embeddings=True)
        return vec.tolist()


@dataclass
class Hit:
    doc: Document
    score: float  # cosine similarity (embedding stage) or cross-encoder score (after rerank)


class VectorIndex:
    """A growable exact-search FAISS index over chunks.

    Embeddings are unit-normalised, so inner product equals cosine similarity.
    """

    def __init__(self, embeddings: Embeddings):
        self.embeddings = embeddings
        self.index = None
        self.docs: list[Document] = []

    @property
    def n_chunks(self) -> int:
        return len(self.docs)

    def add(self, chunks: list[Document]) -> int:
        if not chunks:
            return 0
        import faiss
        import numpy as np

        vecs = np.asarray(
            self.embeddings.embed_documents([c.page_content for c in chunks]), dtype="float32"
        )
        if self.index is None:
            self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)
        self.docs.extend(chunks)
        return len(chunks)

    def search(self, query: str, k: int) -> list[Hit]:
        if self.index is None or k <= 0:
            return []
        import numpy as np

        q = np.asarray([self.embeddings.embed_query(query)], dtype="float32")
        scores, ids = self.index.search(q, min(k, self.n_chunks))
        return [Hit(self.docs[i], float(s)) for s, i in zip(scores[0], ids[0], strict=True)]

    def clear(self) -> None:
        self.index = None
        self.docs = []


class CrossEncoderReranker:
    """Re-scores (query, chunk) pairs jointly; slower than embeddings but more precise."""

    def __init__(self, model_name: str, device: str = "cpu"):
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.model = CrossEncoder(model_name, device=device)

    def rerank(self, query: str, hits: list[Hit], k: int) -> list[Hit]:
        if not hits:
            return []
        scores = self.model.predict([(query, h.doc.page_content) for h in hits])
        ranked = sorted(zip(hits, scores, strict=True), key=lambda p: float(p[1]), reverse=True)
        return [Hit(h.doc, float(s)) for h, s in ranked[:k]]
