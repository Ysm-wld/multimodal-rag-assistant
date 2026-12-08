import numpy as np
import pytest
from langchain_core.documents import Document

from ragassist.prompting import (
    ABSTAIN,
    CHAT_SYSTEM,
    GROUNDED_SYSTEM,
    build_messages,
    describe_source,
    format_sources,
    is_abstention,
    parse_citations,
)
from ragassist.retrieval import CrossEncoderReranker, Hit, VectorIndex, split_documents

DOCS = [
    Document(
        page_content="Mitochondria produce ATP for the cell.",
        metadata={"source": "bio.pdf", "page": 2},
    ),
    Document(
        page_content="Ethernet switches forward frames by MAC address.",
        metadata={"source": "net.pdf", "page": 7},
    ),
    Document(
        page_content="The waterfall model has sequential phases.",
        metadata={"source": "se.pdf", "page": 1},
    ),
]


def test_split_keeps_metadata_and_offsets():
    doc = Document(page_content="word " * 400, metadata={"source": "a.pdf", "page": 3})
    chunks = split_documents([doc], chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 1
    assert [c.metadata["chunk_id"] for c in chunks] == list(range(len(chunks)))
    for c in chunks:
        assert c.metadata["source"] == "a.pdf" and c.metadata["page"] == 3
        s = c.metadata["start_index"]
        assert doc.page_content[s : s + len(c.page_content)] == c.page_content


def test_index_returns_best_match_first_with_cosine_scores(fake_embeddings):
    idx = VectorIndex(fake_embeddings)
    assert idx.search("anything", 3) == []
    assert idx.add(DOCS[:2]) == 2
    idx.add(DOCS[2:])  # grows by merging
    hits = idx.search("which switches forward frames", 3)
    assert hits[0].doc.metadata["source"] == "net.pdf"
    assert all(-1.01 <= h.score <= 1.01 for h in hits)
    assert hits[0].score >= hits[1].score
    assert len(idx.search("x", 50)) == 3  # k is capped at the index size
    idx.clear()
    assert idx.n_chunks == 0 and idx.search("x", 3) == []


def test_reranker_reorders_and_truncates():
    rr = CrossEncoderReranker.__new__(CrossEncoderReranker)

    class Model:
        def predict(self, pairs):
            return np.array([float(len(text)) for _, text in pairs])  # longest text wins

    rr.model = Model()
    hits = [Hit(d, 0.5) for d in DOCS]
    out = rr.rerank("q", hits, k=2)
    assert [h.doc.metadata["source"] for h in out] == ["net.pdf", "se.pdf"]
    assert rr.rerank("q", [], k=2) == []


def test_sources_are_numbered_with_locations():
    hits = [Hit(DOCS[0], 0.9), Hit(DOCS[1], 0.8)]
    text = format_sources(hits)
    assert text.startswith("<sources>") and text.endswith("</sources>")
    assert "[1] (bio.pdf, p. 2)" in text and "[2] (net.pdf, p. 7)" in text
    assert describe_source({"source": "s.csv", "row": 4}) == "s.csv, row 4"


def test_grounded_vs_chat_prompt_and_history():
    msgs = build_messages(
        "What is ATP?", [Hit(DOCS[0], 0.9)], [("user", "hi"), ("assistant", "hello")]
    )
    assert msgs[0]["content"] == GROUNDED_SYSTEM
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert "<sources>" in msgs[-1]["content"] and msgs[-1]["content"].endswith(
        "Question: What is ATP?"
    )
    plain = build_messages("hi", [])
    assert plain[0]["content"] == CHAT_SYSTEM and plain[-1]["content"] == "hi"


def test_citation_parsing_ignores_out_of_range_and_duplicates():
    assert parse_citations("A [2]. B [1][2]. C [9]. D [0].", n_sources=3) == [2, 1]
    assert parse_citations("no citations", 3) == []


@pytest.mark.parametrize(
    "text, expected",
    [
        (ABSTAIN, True),
        ("I don’t know based on the provided documents", True),
        ("i dont know based on the provided documents.", True),
        ("The documents say ATP [1].", False),
        ("I don't know.", False),
    ],
)
def test_abstention_detection(text, expected):
    assert is_abstention(text) is expected
