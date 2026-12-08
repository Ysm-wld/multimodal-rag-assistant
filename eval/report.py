"""Figures from the committed result tables.

uv run --group eval python eval/report.py
"""

from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RESULTS  # noqa: E402

FIG = RESULTS / "figures"


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def retrieval_figure() -> None:
    rows = read(RESULTS / "retrieval" / "summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, emb in zip(axes, sorted({r["embedder"] for r in rows}), strict=True):
        for rr, style in (("False", "o--"), ("True", "s-")):
            pts = sorted(
                (
                    int(r["chunk_size"]),
                    float(r["recall@4"]),
                    float(r["recall@4_lo"]),
                    float(r["recall@4_hi"]),
                )
                for r in rows
                if r["embedder"] == emb and r["reranker"] == rr
            )
            x = [p[0] for p in pts]
            y = [p[1] for p in pts]
            err = [[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]]
            ax.errorbar(
                x,
                y,
                yerr=err,
                fmt=style,
                capsize=3,
                label="with reranker" if rr == "True" else "embeddings only",
            )
        ax.set_title(emb)
        ax.set_xlabel("chunk size (characters)")
        ax.set_xticks([250, 500, 1000, 1500])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("recall@4 (95 % CI)")
    axes[0].legend()
    fig.suptitle("Retrieval: is the answer in the top 4 chunks? (500 SQuAD 2.0 questions)")
    fig.tight_layout()
    fig.savefig(FIG / "retrieval_recall_at_4.png", dpi=150)


def generation_figure() -> None:
    rows = {r["setup"]: r for r in read(RESULTS / "generation" / "summary.csv")}
    metrics = [
        ("accuracy", "accuracy\n(answerable)"),
        ("citation_accuracy", "citation accuracy\n(answered)"),
        ("correct_abstention", "correct refusal\n(unanswerable)"),
        ("false_abstention", "false refusal\n(answerable)"),
    ]
    setups = [s for s in ("closed_book", "original", "best") if s in rows]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    width = 0.8 / len(setups)
    for i, s in enumerate(setups):
        xs, ys, lo, hi = [], [], [], []
        for j, (m, _) in enumerate(metrics):
            if rows[s].get(m) not in (None, ""):
                v = float(rows[s][m])
                xs.append(j + i * width)
                ys.append(v)
                lo.append(v - float(rows[s][f"{m}_lo"]))
                hi.append(float(rows[s][f"{m}_hi"]) - v)
        label = {
            "closed_book": "closed book (no documents)",
            "original": "original settings",
            "best": "chosen settings",
        }[s]
        ax.bar(xs, ys, width, yerr=[lo, hi], capsize=3, label=label)
    ax.set_xticks([j + width * (len(setups) - 1) / 2 for j in range(len(metrics))])
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylim(0, 1)
    ax.set_ylabel("rate (95 % CI)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Answers from local Qwen3.5-4B")
    fig.tight_layout()
    fig.savefig(FIG / "generation_quality.png", dpi=150)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    if (RESULTS / "retrieval" / "summary.csv").exists():
        retrieval_figure()
    if (RESULTS / "generation" / "summary.csv").exists():
        generation_figure()
    print(f"figures in {FIG}")
