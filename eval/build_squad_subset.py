"""Build the evaluation subset from the SQuAD 2.0 development set (CC BY-SA 4.0).

Each selected Wikipedia article becomes one corpus document (its paragraphs joined by blank
lines). Every question keeps its gold answers with character offsets *in that document*, so a
retrieved chunk can be checked mechanically for whether it contains the answer.

    uv run python eval/build_squad_subset.py
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.request

from common import ROOT, SUBSET, write_jsonl

URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
RAW = ROOT / "data" / "raw" / "dev-v2.0.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--articles", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, RAW)
    data = json.loads(RAW.read_text(encoding="utf-8"))["data"]

    titles = sorted(a["title"] for a in data)
    chosen = set(random.Random(args.seed).sample(titles, args.articles))
    corpus, questions = [], []
    for art in data:
        if art["title"] not in chosen:
            continue
        doc_id = art["title"]
        text, offsets = "", []
        for p in art["paragraphs"]:
            if text:
                text += "\n\n"
            offsets.append(len(text))
            text += p["context"]
        corpus.append({"doc_id": doc_id, "title": art["title"].replace("_", " "), "text": text})
        for p, off in zip(art["paragraphs"], offsets, strict=True):
            for qa in p["qas"]:
                answers = []
                for a in qa["answers"]:
                    start = off + a["answer_start"]
                    assert text[start : start + len(a["text"])] == a["text"], qa["id"]
                    answers.append({"text": a["text"], "start": start})
                questions.append(
                    {
                        "qid": qa["id"],
                        "doc_id": doc_id,
                        "question": qa["question"],
                        "answers": answers,
                        "is_impossible": qa.get("is_impossible", False),
                    }
                )
    write_jsonl(SUBSET / "corpus.jsonl", corpus)
    write_jsonl(SUBSET / "questions.jsonl", questions)
    n_imp = sum(q["is_impossible"] for q in questions)
    chars = sum(len(d["text"]) for d in corpus)
    print(
        f"{len(corpus)} articles, {chars:,} characters; {len(questions)} questions "
        f"({len(questions) - n_imp} answerable, {n_imp} unanswerable)"
    )


if __name__ == "__main__":
    main()
