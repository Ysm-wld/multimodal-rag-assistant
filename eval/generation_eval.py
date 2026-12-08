"""Answer-quality evaluation with a local LLM (Qwen3.5-4B via llama.cpp).

Setups:
  closed_book  the LLM alone, no documents (answerable questions only; a reference point)
  original     the course project's retrieval settings
  best         the settings selected by the retrieval ablation

Per answerable question: correct (gold answer contained in the answer, not abstained), token F1,
whether it abstained, and whether its citations point at a chunk that really contains the gold
answer. Per unanswerable question: whether it correctly abstained.

Results are appended item by item, so an interrupted run resumes where it stopped.

    uv run python eval/generation_eval.py --start-server \
        --llama-server path/to/llama-server.exe --gguf path/to/Qwen3.5-4B-Q4_K_M.gguf
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

from langchain_core.documents import Document

from common import (
    RESULTS,
    ROOT,
    bootstrap_ci,
    contains_answer,
    load_jsonl,
    load_subset,
    normalize_answer,
    paired_bootstrap_diff,
    strip_citations,
    token_f1,
    write_jsonl,
)
from ragassist.config import Settings
from ragassist.llm import LlamaCppLLM
from ragassist.pipeline import RagPipeline
from ragassist.prompting import is_abstention

CLOSED_BOOK_SYSTEM = (
    "Answer the question concisely from your own knowledge in one or two sentences. "
    "If you do not know, reply exactly: I don't know based on the provided documents."
)


def start_server(exe: str, gguf: str, port: int, gpu_layers: int, log: Path) -> subprocess.Popen:
    cmd = [
        exe,
        "-m",
        gguf,
        "-c",
        "4096",
        "-np",
        "1",
        "-b",
        "256",
        "-ub",
        "256",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        str(gpu_layers),
        "--reasoning",
        "off",
    ]
    proc = subprocess.Popen(cmd, stdout=log.open("w"), stderr=subprocess.STDOUT)
    for _ in range(600):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited; see {log}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except OSError:
            pass
        time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("llama-server did not become ready")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def gold_in_chunk(meta: dict, text: str, q: dict) -> bool:
    if meta.get("doc_id") != q["doc_id"]:
        return False
    s = meta["start_index"]
    return any(
        s <= a["start"] and a["start"] + len(a["text"]) <= s + len(text) for a in q["answers"]
    )


def score(q: dict, text: str, abstained: bool, cited: list[tuple[dict, str]], retrieved) -> dict:
    row = {
        "qid": q["qid"],
        "is_impossible": q["is_impossible"],
        "answer": text,
        "abstained": abstained,
    }
    if q["is_impossible"]:
        return row
    golds = [a["text"] for a in q["answers"]]
    plain = strip_citations(text)
    row["correct"] = (not abstained) and contains_answer(plain, golds)
    row["f1"] = 0.0 if abstained else max(token_f1(plain, g) for g in golds)
    row["cited"] = bool(cited)
    row["citation_correct"] = any(gold_in_chunk(m, t, q) for m, t in cited)
    row["gold_retrieved"] = (
        None if retrieved is None else any(gold_in_chunk(m, t, q) for m, t in retrieved)
    )
    return row


def run_setup(name: str, settings: Settings | None, qs: list[dict], docs, llm, out: Path) -> None:
    done = {r["qid"] for r in load_jsonl(out)} if out.exists() else set()
    todo = [q for q in qs if q["qid"] not in done]
    if not todo:
        return
    pipe = None
    if settings is not None:
        pipe = RagPipeline(settings, llm=llm)
        pipe.add_documents(docs)
    for i, q in enumerate(todo, 1):
        t0 = time.perf_counter()
        if pipe is None:
            text = llm.chat(
                [
                    {"role": "system", "content": CLOSED_BOOK_SYSTEM},
                    {"role": "user", "content": q["question"]},
                ],
                max_tokens=192,
                temperature=0.0,
            )
            row = score(q, text, is_abstention(text), [], None)
        else:
            ans = pipe.answer(q["question"])
            cited = [(ans.retrieved[c.number - 1].doc.metadata, c.text) for c in ans.citations]
            retrieved = [(h.doc.metadata, h.doc.page_content) for h in ans.retrieved]
            row = score(q, ans.text, ans.abstained, cited, retrieved)
        row["seconds"] = round(time.perf_counter() - t0, 2)
        with out.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[{name}] {len(done) + i}/{len(qs)} {row['seconds']}s", flush=True)


def summarise(name: str, rows: list[dict]) -> dict:
    ans = [r for r in rows if not r["is_impossible"]]
    imp = [r for r in rows if r["is_impossible"]]
    out = {"setup": name, "n_answerable": len(ans), "n_unanswerable": len(imp)}

    def add(key, values):
        m, lo, hi = bootstrap_ci(values)
        out[key], out[f"{key}_lo"], out[f"{key}_hi"] = m, lo, hi

    add("accuracy", [r["correct"] for r in ans])
    add("f1", [r["f1"] for r in ans])
    add("false_abstention", [r["abstained"] for r in ans])
    if imp:
        add("correct_abstention", [r["abstained"] for r in imp])
    answered = [r for r in ans if not r["abstained"]]
    if answered and "cited" in answered[0] and name != "closed_book":
        add("citation_rate", [r["cited"] for r in answered])
        add("citation_accuracy", [r["citation_correct"] for r in answered if r["cited"]])
        add("gold_retrieved", [r["gold_retrieved"] for r in ans])
    out["seconds_per_answer"] = sum(r["seconds"] for r in rows) / max(len(rows), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answerable", type=int, default=60)
    ap.add_argument("--unanswerable", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--setups", default="closed_book,original,best")
    ap.add_argument(
        "--best",
        default="BAAI/bge-small-en-v1.5,500,1",
        help="embedder,chunk_size,rerank(0/1) chosen by retrieval_eval",
    )
    ap.add_argument("--url", default=None, help="use an already running llama-server")
    ap.add_argument("--start-server", action="store_true")
    ap.add_argument("--llama-server")
    ap.add_argument("--llama-server-cpu")
    ap.add_argument("--gguf")
    ap.add_argument("--gpu-layers", type=int, default=99)
    args = ap.parse_args()

    corpus, questions = load_subset()
    rng = random.Random(args.seed)
    ans = rng.sample([q for q in questions if not q["is_impossible"]], args.answerable)
    imp = rng.sample([q for q in questions if q["is_impossible"]], args.unanswerable)
    docs = [
        Document(page_content=d["text"], metadata={"doc_id": d["doc_id"], "source": d["title"]})
        for d in corpus
    ]

    out_dir = RESULTS / "generation"
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = None
    url = args.url
    if args.start_server:
        port = free_port()
        log = ROOT / "runs" / "llama-server.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        try:
            proc = start_server(args.llama_server, args.gguf, port, args.gpu_layers, log)
        except RuntimeError:
            if not args.llama_server_cpu:
                raise
            print("GPU build failed; falling back to the CPU build", flush=True)
            proc = start_server(args.llama_server_cpu, args.gguf, port, 0, log)
        url = f"http://127.0.0.1:{port}"
    llm = LlamaCppLLM(url)

    emb, size, rr = args.best.split(",")
    base = Settings(llm_backend="llamacpp", llamacpp_url=url, temperature=0.0, max_tokens=192)
    setups = {
        "closed_book": (None, ans),
        "original": (
            base.with_(
                embedding_model="sentence-transformers/all-MiniLM-L6-v2",
                chunk_size=1000,
                chunk_overlap=200,
                top_k=4,
            ),
            ans + imp,
        ),
        "best": (
            base.with_(
                embedding_model=emb,
                chunk_size=int(size),
                chunk_overlap=int(size) // 5,
                top_k=4,
                reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2" if rr == "1" else None,
            ),
            ans + imp,
        ),
    }
    try:
        for name in args.setups.split(","):
            settings, qs = setups[name]
            run_setup(name, settings, qs, docs, llm, out_dir / f"items_{name}.jsonl")
    finally:
        if proc:
            proc.terminate()

    rows = {n: load_jsonl(out_dir / f"items_{n}.jsonl") for n in args.setups.split(",")}
    summary = [summarise(n, r) for n, r in rows.items()]
    if "original" in rows and "best" in rows:
        by = {n: {r["qid"]: r for r in rs} for n, rs in rows.items()}
        common_a = [q["qid"] for q in ans if q["qid"] in by["original"] and q["qid"] in by["best"]]
        d = paired_bootstrap_diff(
            [by["best"][i]["correct"] for i in common_a],
            [by["original"][i]["correct"] for i in common_a],
        )
        common_i = [q["qid"] for q in imp if q["qid"] in by["original"] and q["qid"] in by["best"]]
        d2 = paired_bootstrap_diff(
            [by["best"][i]["abstained"] for i in common_i],
            [by["original"][i]["abstained"] for i in common_i],
        )
        (out_dir / "paired.json").write_text(
            json.dumps(
                {"accuracy_best_minus_original": d, "abstention_best_minus_original": d2}, indent=2
            )
        )
    with (out_dir / "summary.csv").open("w", newline="") as f:
        keys = sorted({k for s in summary for k in s}, key=lambda k: (k != "setup", k))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for s in summary:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in s.items()})
    write_jsonl(
        out_dir / "questions_used.jsonl",
        [{"qid": q["qid"], "is_impossible": q["is_impossible"]} for q in ans + imp],
    )
    print(json.dumps(summary, indent=2))
    _ = normalize_answer  # re-exported for notebook use


if __name__ == "__main__":
    main()
