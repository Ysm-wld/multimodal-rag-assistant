"""The evaluation's scoring functions: if these are wrong, every reported number is wrong."""

import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from common import (  # noqa: E402
    bootstrap_ci,
    contains_answer,
    normalize_answer,
    paired_bootstrap_diff,
    strip_citations,
    token_f1,
)
from retrieval_eval import contains_gold, first_rank  # noqa: E402

Q = {"doc_id": "Normans", "answers": [{"text": "10th and 11th centuries", "start": 100}]}


def chunk(doc_id, start, text):
    return Document(page_content=text, metadata={"doc_id": doc_id, "start_index": start})


def test_squad_normalisation():
    assert normalize_answer("The  Normans, in France!") == "normans in france"
    assert normalize_answer("an apple a day") == "apple day"


def test_token_f1():
    assert token_f1("the Normans", "Normans") == 1.0
    assert token_f1("Normans of France", "Normans") == pytest.approx(0.5)
    assert token_f1("Vikings", "Normans") == 0.0


def test_contains_answer_needs_whole_words():
    golds = ["10th and 11th centuries"]
    assert contains_answer("It happened in the 10th and 11th centuries [1].", golds)
    assert not contains_answer("In the 110th and 11th centuries.", golds)
    assert not contains_answer("anything", [""])


def test_strip_citations():
    assert strip_citations("Rollo [1][12] led them [3].") == "Rollo  led them ."


def test_chunk_must_contain_the_whole_answer_span():
    span = len("10th and 11th centuries")
    assert contains_gold(chunk("Normans", 90, "x" * (10 + span)), Q)
    assert not contains_gold(chunk("Normans", 90, "x" * (10 + span - 1)), Q)  # cut off
    assert not contains_gold(chunk("Normans", 101, "x" * 500), Q)  # starts after it
    assert not contains_gold(chunk("Other", 0, "x" * 500), Q)  # wrong article


def test_first_rank():
    good = chunk("Normans", 0, "x" * 200)
    bad = chunk("Other", 0, "x" * 200)
    assert first_rank([bad, bad, good], Q) == 3
    assert first_rank([bad], Q) is None


def test_bootstrap():
    m, lo, hi = bootstrap_ci([1, 0, 1, 1, 0, 1, 1, 1, 0, 1])
    assert m == pytest.approx(0.7) and lo < m < hi
    d, lo, hi = paired_bootstrap_diff([1, 1, 1, 1], [0, 0, 0, 0])
    assert (d, lo, hi) == (1.0, 1.0, 1.0)
