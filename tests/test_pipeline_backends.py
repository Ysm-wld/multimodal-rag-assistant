import io
import json
import urllib.error

import pytest
from langchain_core.documents import Document

from conftest import FakeLLM
from ragassist import llm as llm_mod
from ragassist import speech, vision
from ragassist.config import ORIGINAL, ConfigError, Settings
from ragassist.llm import GeminiLLM, LlamaCppLLM, LLMError
from ragassist.pipeline import RagPipeline
from ragassist.prompting import ABSTAIN, GROUNDED_SYSTEM

DOCS = [
    Document(
        page_content="Mitochondria produce ATP for the cell.",
        metadata={"source": "bio.pdf", "page": 2},
    ),
    Document(
        page_content="Ethernet switches forward frames by MAC address.",
        metadata={"source": "net.pdf", "page": 7},
    ),
]


def pipeline(fake_embeddings, reply="ATP comes from mitochondria [1]."):
    s = Settings(top_k=2, reranker_model=None)
    return RagPipeline(s, embeddings=fake_embeddings, llm=FakeLLM(reply))


def test_answer_is_grounded_and_citations_point_at_retrieved_chunks(fake_embeddings):
    p = pipeline(fake_embeddings)
    assert p.add_documents(DOCS) == 2
    ans = p.answer("What produces ATP?")
    assert ans.grounded and not ans.abstained
    assert p.llm.calls[0][0]["content"] == GROUNDED_SYSTEM
    assert [c.location for c in ans.citations] == ["bio.pdf, p. 2"]
    assert ans.citations[0].text == ans.retrieved[0].doc.page_content
    assert set(ans.seconds) == {"retrieve", "generate"}


def test_abstention_is_flagged(fake_embeddings):
    p = pipeline(fake_embeddings, reply=ABSTAIN)
    p.add_documents(DOCS)
    ans = p.answer("Who won the 1998 World Cup?")
    assert ans.abstained and ans.citations == []


def test_without_documents_it_is_plain_chat(fake_embeddings):
    p = pipeline(fake_embeddings, reply="Hello!")
    ans = p.answer("hi")
    assert not ans.grounded and ans.retrieved == [] and not ans.abstained


def test_indexing_needs_no_api_key(fake_embeddings, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    s = Settings(reranker_model=None)  # gemini backend, no key
    p = RagPipeline(s, embeddings=fake_embeddings)
    p.add_documents(DOCS)  # must not touch the LLM
    with pytest.raises(ConfigError, match="GOOGLE_API_KEY"):
        p.answer("q")


def test_settings_from_env_and_validation():
    s = Settings.from_env(
        {
            "RAG_CHUNK_SIZE": "500",
            "RAG_TOP_K": "3",
            "RAG_RERANKER_MODEL": "none",
            "RAG_TEMPERATURE": "0",
        }
    )
    assert (s.chunk_size, s.top_k, s.reranker_model, s.temperature) == (500, 3, None, 0.0)
    assert ORIGINAL.chunk_size == 1000 and ORIGINAL.chunk_overlap == 200 and ORIGINAL.top_k == 4
    for bad in ({"chunk_overlap": 1000}, {"llm_backend": "gpt"}, {"top_k": 30}):
        with pytest.raises(ConfigError):
            Settings(**bad)


# --- llama.cpp backend ---------------------------------------------------------------------

OK = {"choices": [{"message": {"content": " hi "}}]}


def _http(code):
    return urllib.error.HTTPError("u", code, "err", {}, io.BytesIO(b""))


def _patch(monkeypatch, responses):
    calls = []

    def fake_urlopen(req, timeout):
        calls.append(json.loads(req.data))
        r = responses[len(calls) - 1]
        if isinstance(r, Exception):
            raise r
        return io.BytesIO(json.dumps(r).encode())

    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    return calls


def test_llamacpp_request_and_single_retry(monkeypatch):
    calls = _patch(monkeypatch, [_http(500), OK])
    out = LlamaCppLLM("http://x:1/").chat(
        [{"role": "user", "content": "q"}], max_tokens=5, temperature=0
    )
    assert out == "hi" and len(calls) == 2
    assert calls[0]["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize("err", [_http(400), urllib.error.URLError("refused")])
def test_llamacpp_no_retry_on_client_or_connection_errors(monkeypatch, err):
    calls = _patch(monkeypatch, [err, OK])
    with pytest.raises(LLMError):
        LlamaCppLLM("http://x:1").chat([], max_tokens=5, temperature=0)
    assert len(calls) == 1


def test_gemini_requires_key(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ConfigError):
        GeminiLLM("gemini-2.5-flash")


# --- speech and vision ---------------------------------------------------------------------


def test_speakable_strips_markdown_and_citations():
    assert (
        speech.speakable("**ATP** comes from `mitochondria` [1][2].")
        == "ATP comes from mitochondria ."
    )


def test_failed_transcription_raises_instead_of_returning_text(monkeypatch):
    sr = pytest.importorskip("speech_recognition")

    class Rec:
        def record(self, source):
            return b""

        def recognize_google(self, data):
            raise sr.UnknownValueError()

    class AudioFile:
        def __init__(self, f):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(sr, "Recognizer", Rec)
    monkeypatch.setattr(sr, "AudioFile", AudioFile)
    with pytest.raises(speech.TranscriptionError):
        speech.transcribe(io.BytesIO(b"RIFF"))


def test_vision_reports_unreachable_ollama(monkeypatch):
    def refuse(req, timeout):
        raise urllib.error.URLError("refused")

    monkeypatch.setattr(vision.urllib.request, "urlopen", refuse)
    with pytest.raises(vision.VisionError, match="Cannot reach Ollama"):
        vision.ask_image(b"img", "what is this?")
