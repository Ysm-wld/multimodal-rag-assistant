<div align="center">

# multimodal-rag-assistant

**A chat assistant that answers questions from your own documents, cites the page it used, says when the documents don't contain the answer, and has been measured doing so.**

[![CI](https://github.com/Ysm-wld/multimodal-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/Ysm-wld/multimodal-rag-assistant/actions/workflows/ci.yml)
![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%E2%80%933.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

</div>

## Overview

### What it is

**JAYLZ AI** is a Streamlit assistant you can talk to about your own material. You load PDFs, CSV files, audio recordings or arXiv papers, and ask questions by typing or speaking. Each answer comes back with numbered citations that show which file and page it came from, and can be read aloud. A separate vision mode answers questions about images using a local LLaVA model. Answers can come from Google's Gemini or from a model running entirely on your own computer through llama.cpp.

### The problem

A language model on its own answers from what it memorised during training. It cannot see your documents, and when it does not know something it tends to produce a fluent guess. **Retrieval-augmented generation (RAG)** addresses this by searching your documents for the passages most related to a question and handing those passages to the model along with it. But a RAG system is only as good as two things that are easy to assume and rarely checked: whether the search actually finds the passage that holds the answer, and whether the model then sticks to what it was given.

### The approach

The project began as a university course project that worked but had never been measured. It was rebuilt as a tested Python package, with a thin Streamlit app on top. The rebuild also fixed defects in the original: failed transcriptions entering the knowledge base, sources being retrieved but never shown, and PDFs losing their page numbers. Then both halves of the system were evaluated on a public question-answering benchmark:

- **Retrieval:** 16 configurations (chunk size × embedding model × reranker), scored on whether the retrieved text really contains the answer.
- **Answers:** a local Qwen3.5-4B model answers questions with no documents, with the original settings and with the best ones. Each answer is checked for correctness, honest citations, and whether it refuses questions that the documents cannot answer.

### What it found

Retrieval is what makes the assistant useful, and its settings matter more than they look. On its own, a small local model answered **28 %** of the benchmark questions correctly. With documents and the original course settings it answered **78 %**, and with the settings chosen by the evaluation **90 %**, a significant improvement. The chosen settings are a better embedding model, shorter chunks and a reranker. They put the passage containing the answer in front of the model for 98 % of questions instead of 87 %, while sending it 39 % less text. When the model cites a source, that source really contains the answer 94 % (original) to 97 % (chosen) of the time.

The evaluation also exposed what still does not work well. On questions written to look answerable while the documents hold no answer, the model refused correctly only about half the time, and otherwise built a plausible answer from nearby text. That weakness is reported here as measured, not hidden.

## Highlights

| | |
|---|---|
| **Measured accuracy gain** | Local Qwen3.5-4B: 28 % correct alone → 78 % with the original RAG settings → **90 %** with the evaluated settings (+11.7 points over the original, 95 % CI +3.3 to +20.0) |
| **Better retrieval with less text** | The answer passage lands in the top 4 for 97 % of 500 questions (original 91 %), with 39 % less text sent to the model |
| **16-configuration ablation** | Chunk size × embedding model × cross-encoder reranker, with bootstrap CIs, paired tests and a selection rule fixed before the results |
| **Honest citations** | Every answer cites numbered sources with file and page; 97 % of cited sources really contain the answer |
| **Measured failure mode** | Correct refusal on unanswerable trick questions is only ~50 %, reported openly as the next thing to improve |
| **Runs fully offline** | Hosted Gemini or a local llama.cpp model behind one interface; vision via local LLaVA |
| **Production hygiene** | Tested package (49 tests, no models needed), typed errors instead of error text, locked environment, CI, no secrets in the repo |

**Stack:** Python · LangChain (core, text splitters) · FAISS · sentence-transformers · cross-encoder reranking · Google Gemini (`google-genai`) · llama.cpp (Qwen3.5-4B GGUF) · Ollama (LLaVA) · Streamlit · SpeechRecognition · gTTS · pypdf · arXiv API · pytest · ruff · uv · GitHub Actions

---

## Key concepts

| Term | Meaning here |
|---|---|
| **RAG** | Retrieval-augmented generation: find relevant passages first, then let the model answer from them. |
| **Chunk** | A piece of a document, here a few hundred characters with some overlap with its neighbours, so a sentence cut at a boundary still appears whole in one chunk. Each chunk remembers its file, page and position. |
| **Embedding** | A list of numbers that represents a text's meaning, so texts about the same thing get similar numbers. Computed by a small neural model (MiniLM or BGE-small). |
| **Vector index (FAISS)** | A data structure that finds the chunks whose embeddings are most similar to the question's embedding. Here similarity is cosine similarity, computed exactly. |
| **Reranker** | A second, slower model (a *cross-encoder*) that reads the question and each candidate chunk *together* and re-scores them. More accurate than comparing embeddings, so it is used only on the top 20 candidates. |
| **Grounded prompt** | The instructions given to the model: answer only from the numbered sources, cite them like `[2]`, treat source text as data rather than instructions, and say a fixed sentence when the answer is not there. |
| **Abstention** | The model declining to answer ("I don't know based on the provided documents."). Correct for unanswerable questions, a failure for answerable ones. |
| **SQuAD 2.0** | Stanford's question-answering benchmark on Wikipedia articles. Every answer is marked at an exact position in the text, and half the questions were written to *look* answerable while having no answer in the text. |
| **recall@k** | The share of questions for which a chunk containing the full answer is among the top *k* retrieved. recall@4 is what the model actually sees here. |
| **MRR** | Mean reciprocal rank: 1 if the right chunk is ranked first, ½ if second, and so on. Rewards putting the answer at the top. |
| **Bootstrap CI** | A 95 % confidence interval obtained by resampling the questions, showing how much a number could move with a different sample. |

## How the system works

```mermaid
flowchart LR
  subgraph Ingest
    PDF[PDF → one document per page] --> SPLIT
    CSV[CSV → one document per row] --> SPLIT
    AUD[Audio → speech-to-text] --> SPLIT
    ARX[arXiv id → PDF → pages] --> SPLIT
  end
  SPLIT[Chunking<br/>500 chars, 100 overlap] --> EMB[Embed<br/>BGE-small] --> IDX[(FAISS index)]
  Q[Question<br/>typed or spoken] --> SEARCH[Top 20 by cosine] --> RR[Cross-encoder<br/>rerank → top 4]
  IDX --> SEARCH
  RR --> PROMPT[Grounded prompt<br/>numbered sources] --> LLM{Gemini or<br/>local Qwen}
  LLM --> ANS[Answer + citations<br/>file, page] --> TTS[Optional speech]
```

1. **Ingestion.** PDFs are read page by page (with `pypdf`), so every chunk knows its page. CSVs become one document per row, audio is transcribed first, and arXiv papers are downloaded by id. A file that cannot be read raises a clear error instead of entering the index as error text.
2. **Chunking.** LangChain's recursive splitter cuts text at paragraph, then sentence, then word boundaries into 500-character chunks with 100 characters of overlap, recording each chunk's offset.
3. **Embedding and indexing.** `BAAI/bge-small-en-v1.5` turns each chunk into a normalised vector, stored in an exact FAISS inner-product index, where inner product equals cosine similarity.
4. **Retrieval and reranking.** The question is embedded and the 20 nearest chunks are retrieved. The cross-encoder `ms-marco-MiniLM-L-6-v2` re-scores them, and the best 4 go to the model.
5. **Grounded generation.** The 4 chunks are numbered and wrapped in `<sources>` tags. The model must answer only from them, cite them, and use a fixed refusal sentence if they do not contain the answer. Citations in the reply are parsed and shown with their file and page.
6. **Backends.** `GeminiLLM` uses Google's current `google-genai` SDK (default `gemini-2.5-flash`). `LlamaCppLLM` talks to a local `llama-server` over its OpenAI-compatible API, so the whole assistant can run offline.

Every one of these settings can be changed through environment variables (see [`.env.example`](.env.example)). The defaults are the configuration chosen by the evaluation below.

## Evaluation

### Data

15 Wikipedia articles from the SQuAD 2.0 development set (406,000 characters, 5,144 questions, of which 2,566 are answerable), chosen with a fixed seed by [`eval/build_squad_subset.py`](eval/build_squad_subset.py). Each article is indexed as one document, and every gold answer keeps its exact character position. That makes it possible to check mechanically whether a retrieved chunk contains the answer, instead of judging by eye.

### Retrieval: does the search find the answer?

500 answerable questions, 16 configurations. A question counts as found at rank *r* if the *r*-th chunk comes from the right article and contains the complete answer span. The rule for picking the winner was fixed before all results were in: **the highest recall@4 among configurations that send the model no more text than the original settings**, so a configuration cannot win simply by stuffing more text into the prompt.

| Configuration | recall@1 | recall@4 (95 % CI) | MRR@10 | context sent to the model | time per query |
|---|---|---|---|---|---|
| Original: MiniLM, 1000-char chunks, no reranker | 0.690 | 0.906 (0.880–0.930) | 0.786 | 2,881 chars | 11 ms |
| BGE-small, 500, no reranker | 0.732 | 0.918 (0.894–0.940) | 0.819 | 1,768 chars | 23 ms |
| **Chosen: BGE-small, 500, reranker** | **0.872** | **0.970 (0.954–0.984)** | **0.921** | **1,756 chars** | 425 ms |
| Best overall: either model, 1000, reranker | 0.91 | 0.976 | 0.942 | ~2,950 chars | ~740 ms |

The chosen configuration finds the answer in its top 4 for **+6.4 points** more questions than the original (paired difference 95 % CI +4.0 to +9.0), while sending the model **39 % less text**. All 16 rows are in [`results/retrieval/summary.csv`](results/retrieval/summary.csv).

![Recall@4 by chunk size, embedder and reranker](results/figures/retrieval_recall_at_4.png)

**What the ablation shows**

- **Reranking is the biggest single gain.** Across all eight embedder × chunk-size pairs, the cross-encoder lifts recall@1 by 0.10 to 0.26 and recall@4 by 0.04 to 0.09. The cost is latency: 0.2 to 1.2 s per query instead of 11 to 23 ms.
- **A better embedding model mainly improves the top result.** Without reranking, BGE-small beats MiniLM on recall@1 at every chunk size (+0.06 to +0.11). At 500 characters BGE-small matches the original's recall@4 with 39 % less context, though that difference alone is not significant (+0.012, CI −0.016 to +0.040).
- **Bigger chunks are not always better.** Both models do worse at 1,500 characters than at 1,000. For MiniLM part of the reason is measurable: the model reads at most 256 tokens, and 38 % of 1,500-character chunks exceed that and are truncated (against 0.5 % at 1,000), so their endings are never embedded. BGE-small reads up to 512 tokens and still drops, which suggests that long chunks mixing several topics are matched less precisely.

### Answers: does the model use the sources honestly?

90 questions (60 answerable, 30 unanswerable, fixed seed), answered by **Qwen3.5-4B** (4-bit GGUF) running locally through llama.cpp at temperature 0, about 12 seconds per answer on a laptop. Three setups were compared on the same questions:

- **closed book:** the model alone, no documents (answerable questions only, as a reference point);
- **original settings:** MiniLM, 1000-character chunks, no reranker, as in the course project;
- **chosen settings:** BGE-small, 500-character chunks, reranker (the retrieval winner above).

An answer counts as **correct** if it contains a gold answer as whole words after SQuAD's standard normalisation (lower-case, no punctuation or articles). A **citation is accurate** if the cited chunk contains a gold answer span. **Refusing** means replying with the fixed "I don't know based on the provided documents" sentence.

| | Closed book | Original settings | **Chosen settings** |
|---|---|---|---|
| Correct (answerable) | 0.28 (0.18–0.40) | 0.78 (0.68–0.88) | **0.90 (0.82–0.97)** |
| Answer passage among the 4 retrieved | n/a | 0.87 | **0.98** |
| Citation accurate (answered, cited) | n/a | 0.94 | **0.97** |
| Wrongly refused (answerable) | 0.02 | 0.08 | **0.00** |
| Correctly refused (unanswerable) | n/a | 0.57 (0.37–0.73) | 0.50 (0.33–0.67) |

Paired on the same questions, the chosen settings answer **+11.7 points** more questions correctly than the original (95 % CI +3.3 to +20.0). The change in correct refusals is not significant (−6.7, CI −23 to +13). Per-answer records: [`results/generation/`](results/generation/).

![Answer quality by setup](results/figures/generation_quality.png)

**What the answers show**

- **Retrieval turns a guess into a cited fact.** Asked *"Who argued that the USSR had itself become an imperialist power?"*, the model alone answered Trotsky, which is wrong. With retrieval it answered *"Mao Zedong argued that the Soviet Union had itself become an imperialist power while maintaining a socialist façade [1]."*, which is correct and points to the passage that says so.
- **Better retrieval is most of the gain.** The chosen settings put the right passage in front of the model for 98 % of answerable questions instead of 87 %, and accuracy follows. They also eliminated wrong refusals: all 5 of the original setup's refusals on answerable questions happened when the answer was missing from the retrieved chunks, so the model was right not to answer from what it was given.
- **Refusing is the weak spot.** SQuAD 2.0's unanswerable questions are deliberately close to real passages, and the 4B model answered about half of them anyway. For example, asked for *"a fourth possible source for tumor antigens"*, it presented a nearby sentence as the answer. Improving this (a relevance threshold on reranker scores, or a separate answerability check) is the clearest next step.
- **Why F1 is low.** Token F1 against SQuAD's short gold spans is 0.22 to 0.27, because the model answers in full sentences ("BSkyB has an operating license from Ofcom [1].") while the gold answer is one word ("Ofcom"). It is reported for completeness; the containment measure above is the meaningful one here.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 or 3.12.

```bash
git clone https://github.com/Ysm-wld/multimodal-rag-assistant && cd multimodal-rag-assistant
uv sync --extra app
cp .env.example .env            # then add your GOOGLE_API_KEY
uv run streamlit run app/streamlit_app.py
```

The first start downloads the embedding model and reranker (about 220 MB).

**Fully local (no API key).** Start a llama.cpp server with any chat GGUF model, for example Qwen3.5-4B, and point the assistant at it:

```bash
llama-server -m Qwen3.5-4B-Q4_K_M.gguf -c 4096 --port 8080
RAG_LLM_BACKEND=llamacpp uv run streamlit run app/streamlit_app.py
```

**Vision mode** needs [Ollama](https://ollama.com) with `ollama pull llava`. Voice input and spoken answers use Google's free web speech and gTTS services, so they need internet access.

**Use it as a library:**

```python
from ragassist.config import Settings
from ragassist.ingest import load_pdf
from ragassist.pipeline import RagPipeline

rag = RagPipeline(Settings.from_env())
rag.add_documents(load_pdf(open("paper.pdf", "rb").read(), "paper.pdf"))
answer = rag.answer("What dataset did the authors use?")
print(answer.text)
for c in answer.citations:
    print(c.number, c.location)  # e.g. 2 paper.pdf, p. 5
```

## Reproduce the evaluation

```bash
uv run python eval/build_squad_subset.py        # already committed; rebuilds data/squad_subset
uv run python eval/retrieval_eval.py            # 16 configurations, ~1 h on a laptop CPU
uv run python eval/generation_eval.py --start-server \
    --llama-server path/to/llama-server --gguf path/to/Qwen3.5-4B-Q4_K_M.gguf
uv run --group eval python eval/report.py       # figures
```

Answer runs save after every question and resume if interrupted. Per-answer records are in `results/generation/`.

## Testing

```bash
uv run pytest            # 49 tests, ~2 s: no models, network or API key needed
uv run ruff check . && uv run ruff format --check .
```

The tests use a deterministic fake embedder and a scripted fake LLM. They cover:

- page-level PDF loading (with a generated PDF), CSV rows and broken files;
- arXiv id normalisation;
- chunk offsets, index search and reranking order;
- prompt structure, citation parsing and abstention detection;
- that indexing works without an API key;
- the llama.cpp backend's retry behaviour;
- that failed transcriptions raise errors instead of returning text;
- the evaluation's own scoring functions.

CI runs lint, formatting and the tests on every push.

## Repository layout

```
src/ragassist/   config · ingest · retrieval (chunking, embeddings, FAISS, reranker)
                 · prompting · llm (Gemini, llama.cpp) · pipeline · speech · vision
app/             Streamlit UI (streamlit_app.py) and its stylesheet
eval/            dataset builder, retrieval ablation, answer evaluation, figures
data/            SQuAD 2.0 subset (CC BY-SA 4.0)
results/         retrieval and answer results, figures
tests/           unit tests with fake models
```

## Limitations

- **Evaluation scale.** The answer evaluation covers 90 questions with one model (Qwen3.5-4B), so its confidence intervals are wide. Gemini was not evaluated, so its numbers may differ.
- **Strict scoring.** Correctness is judged by string containment, which misses valid paraphrases: an answer of "Cnidaria" does not match the gold answer "cnidarians". This affects every setup in the same way, so comparisons hold, but absolute accuracy is somewhat understated.
- **Refusal.** The assistant refuses only about half of unanswerable questions (see above).
- **Benchmark vs real documents.** SQuAD articles are clean Wikipedia prose. Scanned PDFs (no OCR here), tables and slide decks will behave differently.
- **Latency.** The reranker adds about 0.4 s per question on a laptop CPU; set `RAG_RERANKER_MODEL=none` to trade some accuracy for speed.
- **Speech services.** Speech input uses Google's free web speech service and accepts WAV, FLAC or AIFF. Speech output uses gTTS. Both need internet access.
- **Session-only index.** The document index lives in memory for the session and is not saved between runs.

## Origins and credits

The project began as the final project of a university Selected Topics in AI course (December 2025): a Streamlit app combining LangChain, FAISS, MiniLM embeddings, Gemini 2.5 Flash, speech input and output, and LLaVA image questions. That version is preserved as the first commit of this repository. The rebuild kept its stack and interface and added the package structure, the fixes listed in the commit history, tests, a local LLM backend and the evaluation.

- **Original course project:** Yasmin Walid and Jasser Medhat.
- **Rebuild, evaluation and documentation:** Yasmin Walid.

## License

Code: [MIT](LICENSE). `data/squad_subset/`: CC BY-SA 4.0 (see its [LICENSE.md](data/squad_subset/LICENSE.md)).
