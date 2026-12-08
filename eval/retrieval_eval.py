"""Retrieval ablation: chunk size × embedding model × reranker, on answerable SQuAD questions.

A question counts as retrieved at rank r if the r-th chunk comes from the right article and
contains a complete gold answer span (checked with character offsets). Writes per-question
ranks to runs/retrieval/ and the summary table to results/retrieval/.

    uv run python eval/retrieval_eval.py
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time

import numpy as np
from langchain_core.documents import Document

from common import RESULTS, ROOT, bootstrap_ci, load_subset, paired_bootstrap_diff
from ragassist.retrieval import (
    CrossEncoderReranker,
    SentenceTransformerEmbeddings,
    VectorIndex,
    split_documents,
)

KS = (1, 3, 4, 5, 10)
BASELINE = ("sentence-transformers/all-MiniLM-L6-v2", 1000, False)


def contains_gold(chunk: Document, q: dict) -> bool:
    if chunk.metadata["doc_id"] != q["doc_id"]:
        return False
    s = chunk.metadata["start_index"]
    e = s + len(chunk.page_content)
    return any(s <= a["start"] and a["start"] + len(a["text"]) <= e for a in q["answers"])


def first_rank(chunks: list[Document], q: dict) -> int | None:
    for r, c in enumerate(chunks, start=1):
        if contains_gold(c, q):
            return r
    return None


def summarise(name: dict, ranks: list[int | None], ctx_chars: list[int]) -> dict:
    row = dict(name)
    for k in KS:
        row[f"recall@{k}"] = float(np.mean([r is not None and r <= k for r in ranks]))
    m, lo, hi = bootstrap_ci([r is not None and r <= 4 for r in ranks])
    row.update({"recall@4_lo": lo, "recall@4_hi": hi})
    rr = [1.0 / r if r is not None and r <= 10 else 0.0 for r in ranks]
    m, lo, hi = bootstrap_ci(rr)
    row.update({"mrr@10": m, "mrr@10_lo": lo, "mrr@10_hi": hi})
    row["context_chars@4"] = float(np.mean(ctx_chars))
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--embedders",
        default="sentence-transformers/all-MiniLM-L6-v2,BAAI/bge-small-en-v1.5",
    )
    ap.add_argument("--chunk-sizes", default="250,500,1000,1500")
    ap.add_argument("--overlap", type=float, default=0.2, help="overlap as a fraction of size")
    ap.add_argument("--reranker", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--candidates", type=int, default=20)
    args = ap.parse_args()

    corpus, questions = load_subset()
    answerable = [q for q in questions if not q["is_impossible"]]
    qs = random.Random(args.seed).sample(answerable, args.questions)
    docs = [
        Document(page_content=d["text"], metadata={"doc_id": d["doc_id"], "source": d["title"]})
        for d in corpus
    ]
    reranker = CrossEncoderReranker(args.reranker) if args.reranker else None
    out_runs = ROOT / "runs" / "retrieval"
    out_runs.mkdir(parents=True, exist_ok=True)

    rows, per_q = [], {}
    for emb_name in args.embedders.split(","):
        emb = SentenceTransformerEmbeddings(emb_name)
        for size in map(int, args.chunk_sizes.split(",")):
            overlap = int(size * args.overlap)
            chunks = split_documents(docs, size, overlap)
            index = VectorIndex(emb)
            t0 = time.perf_counter()
            index.add(chunks)
            index_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            cand = [index.search(q["question"], args.candidates) for q in qs]
            query_ms = 1000 * (time.perf_counter() - t0) / len(qs)
            variants = [(False, cand, 0.0)]
            if reranker:
                t0 = time.perf_counter()
                rer = [
                    reranker.rerank(q["question"], c, args.candidates)
                    for q, c in zip(qs, cand, strict=True)
                ]
                rerank_ms = 1000 * (time.perf_counter() - t0) / len(qs)
                variants.append((True, rer, rerank_ms))

            for use_rr, hits, rr_ms in variants:
                ranks = [first_rank([h.doc for h in hs], q) for hs, q in zip(hits, qs, strict=True)]
                ctx = [sum(len(h.doc.page_content) for h in hs[:4]) for hs in hits]
                key = (emb_name, size, use_rr)
                per_q[key] = ranks
                name = {
                    "embedder": emb_name.split("/")[-1],
                    "chunk_size": size,
                    "overlap": overlap,
                    "reranker": use_rr,
                    "n_chunks": len(chunks),
                    "index_s": round(index_s, 2),
                    "query_ms": round(query_ms + rr_ms, 1),
                }
                row = summarise(name, ranks, ctx)
                rows.append(row)
                print(
                    f"{name['embedder']:<22} size={size:<5} rerank={use_rr!s:<5} "
                    f"R@1={row['recall@1']:.3f} R@4={row['recall@4']:.3f} "
                    f"MRR={row['mrr@10']:.3f} ctx={row['context_chars@4']:.0f} "
                    f"{name['query_ms']} ms/q",
                    flush=True,
                )
            with (out_runs / f"{emb_name.split('/')[-1]}_{size}.json").open("w") as f:
                json.dump(
                    {
                        "qids": [q["qid"] for q in qs],
                        "ranks": {str(k[2]): per_q[k] for k in per_q if k[:2] == (emb_name, size)},
                    },
                    f,
                )

    base = per_q[BASELINE]
    for row in rows:
        key = next(
            k
            for k in per_q
            if k[0].endswith(row["embedder"])
            and k[1] == row["chunk_size"]
            and k[2] == row["reranker"]
        )
        hit = [r is not None and r <= 4 for r in per_q[key]]
        hit_b = [r is not None and r <= 4 for r in base]
        d, lo, hi = paired_bootstrap_diff(hit, hit_b)
        row.update({"d_recall@4_vs_original": d, "d_lo": lo, "d_hi": hi})

    out = RESULTS / "retrieval"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    meta = {
        "questions": args.questions,
        "seed": args.seed,
        "candidates": args.candidates,
        "reranker_model": args.reranker,
        "baseline": list(BASELINE),
    }
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
