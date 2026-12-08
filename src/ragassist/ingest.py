"""Turn uploaded files and arXiv papers into LangChain Documents with source metadata.

Every loader either returns at least one non-empty Document or raises `IngestError`; it never
returns an error message disguised as content. PDFs are loaded page by page so answers can
cite a page number.
"""

from __future__ import annotations

import csv
import io
import re
import tempfile
from pathlib import Path

from langchain_core.documents import Document

ARXIV_ID = re.compile(r"^(\d{4}\.\d{4,5}|[a-z\-]+(\.[A-Z]{2})?/\d{7})(v\d+)?$")


class IngestError(Exception):
    """A file could not be turned into text. The message is meant for the user."""


def load_pdf(data: bytes, name: str) -> list[Document]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise IngestError(f"{name} is password-protected.")
        pages = [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    except (PdfReadError, ValueError, OSError) as e:
        raise IngestError(f"{name} is not a readable PDF ({e}).") from e
    docs = [
        Document(page_content=text.strip(), metadata={"source": name, "page": number})
        for number, text in pages
        if text.strip()
    ]
    if not docs:
        raise IngestError(f"{name} has no extractable text (it may be a scanned image).")
    return docs


def load_csv(data: bytes, name: str) -> list[Document]:
    """One Document per row, formatted as 'column: value' lines (as LangChain's CSVLoader)."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise IngestError(f"{name} has no header row.")
    docs = []
    for i, row in enumerate(reader, start=1):
        lines = [f"{k}: {v}" for k, v in row.items() if k is not None and v not in (None, "")]
        if lines:
            docs.append(
                Document(page_content="\n".join(lines), metadata={"source": name, "row": i})
            )
    if not docs:
        raise IngestError(f"{name} has no data rows.")
    return docs


def load_text(text: str, name: str, **metadata) -> list[Document]:
    if not text or not text.strip():
        raise IngestError(f"{name} is empty.")
    return [Document(page_content=text.strip(), metadata={"source": name, **metadata})]


def normalise_arxiv_id(value: str) -> str:
    """Accept '2301.00001', 'arXiv:2301.00001v2' or an abs/pdf URL; return the bare id."""
    v = value.strip()
    v = re.sub(r"^(https?://)?(www\.)?arxiv\.org/(abs|pdf)/", "", v, flags=re.I)
    v = re.sub(r"^arxiv:", "", v, flags=re.I)
    v = re.sub(r"\.pdf$", "", v, flags=re.I)
    if not ARXIV_ID.match(v):
        raise IngestError(f"'{value}' is not a valid arXiv id (e.g. 2301.00001).")
    return v


def fetch_arxiv(value: str) -> list[Document]:
    """Download an arXiv paper's PDF and load it page by page."""
    import arxiv

    paper_id = normalise_arxiv_id(value)
    try:
        result = next(arxiv.Client().results(arxiv.Search(id_list=[paper_id])), None)
    except Exception as e:  # network errors surface as various exception types
        raise IngestError(f"Could not reach arXiv: {e}") from e
    if result is None:
        raise IngestError(f"No arXiv paper found for {paper_id}.")
    with tempfile.TemporaryDirectory() as tmp:
        try:
            path = Path(result.download_pdf(dirpath=tmp, filename="paper.pdf"))
        except Exception as e:
            raise IngestError(f"Could not download arXiv:{paper_id}: {e}") from e
        docs = load_pdf(path.read_bytes(), f"arXiv:{paper_id}")
    for d in docs:
        d.metadata["title"] = result.title
    return docs


def load_upload(data: bytes, name: str) -> list[Document]:
    """Dispatch on the file extension."""
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        return load_pdf(data, name)
    if suffix == ".csv":
        return load_csv(data, name)
    if suffix in (".txt", ".md"):
        try:
            return load_text(data.decode("utf-8"), name)
        except UnicodeDecodeError as e:
            raise IngestError(f"{name} is not UTF-8 text.") from e
    raise IngestError(f"Unsupported file type: {suffix or 'none'}")
