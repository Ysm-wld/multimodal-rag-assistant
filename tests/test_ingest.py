import pytest

from conftest import make_pdf
from ragassist.ingest import (
    IngestError,
    load_csv,
    load_pdf,
    load_text,
    load_upload,
    normalise_arxiv_id,
)


def test_pdf_is_loaded_page_by_page_with_page_numbers():
    docs = load_pdf(make_pdf(["Alpha page text", "", "Gamma page text"]), "notes.pdf")
    assert [d.metadata["page"] for d in docs] == [1, 3]  # empty page 2 skipped
    assert all(d.metadata["source"] == "notes.pdf" for d in docs)
    assert "Gamma" in docs[1].page_content


def test_pdf_without_text_raises():
    with pytest.raises(IngestError, match="no extractable text"):
        load_pdf(make_pdf(["", ""]), "scan.pdf")


@pytest.mark.parametrize("data", [b"", b"not a pdf at all", b"%PDF-1.4\ngarbage"])
def test_broken_pdf_raises_ingest_error(data):
    with pytest.raises(IngestError):
        load_pdf(data, "bad.pdf")


def test_csv_rows_become_documents():
    docs = load_csv(b"\xef\xbb\xbfname,score\nAda,9\nBob,\n", "s.csv")
    assert [d.page_content for d in docs] == ["name: Ada\nscore: 9", "name: Bob"]
    assert [d.metadata["row"] for d in docs] == [1, 2]


def test_csv_latin1_fallback():
    docs = load_csv("city\nZürich\n".encode("latin-1"), "c.csv")
    assert docs[0].page_content == "city: Zürich"


@pytest.mark.parametrize("data", [b"", b"only_header\n"])
def test_empty_csv_raises(data):
    with pytest.raises(IngestError):
        load_csv(data, "e.csv")


def test_empty_text_raises_instead_of_returning_message():
    with pytest.raises(IngestError):
        load_text("   ", "transcript")


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("2301.00001", "2301.00001"),
        ("arXiv:2301.00001v2", "2301.00001v2"),
        ("https://arxiv.org/abs/1706.03762", "1706.03762"),
        ("https://arxiv.org/pdf/1706.03762.pdf", "1706.03762"),
        ("hep-th/9901001", "hep-th/9901001"),
    ],
)
def test_arxiv_ids_are_normalised(raw, expected):
    assert normalise_arxiv_id(raw) == expected


@pytest.mark.parametrize("raw", ["", "attention is all you need", "../../etc/passwd"])
def test_invalid_arxiv_ids_are_rejected(raw):
    with pytest.raises(IngestError):
        normalise_arxiv_id(raw)


def test_load_upload_dispatch():
    assert load_upload(b"hello world", "a.txt")[0].page_content == "hello world"
    with pytest.raises(IngestError, match="Unsupported"):
        load_upload(b"x", "a.exe")
