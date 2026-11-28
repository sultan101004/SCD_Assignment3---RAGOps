"""Measure retrieval on clean questions and the same questions with seeded typos."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from run_eval import audit_golden, load_golden, summarise

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "api"))

from app.config import get_settings  # noqa: E402
from app.retrieval.chroma import ChromaRetriever  # noqa: E402

METRICS = ("recall@3", "recall@5", "mrr", "ndcg@5")


def typo(question: str, rng: random.Random) -> str:
    swaps = [pos for word in re.finditer(r"[a-zA-Z]{5,}", question)
             for pos in range(word.start() + 1, word.end() - 1)
             if question[pos].lower() != question[pos + 1].lower()]
    if not swaps:
        return question
    pos = rng.choice(swaps)
    return question[:pos] + question[pos + 1] + question[pos] + question[pos + 2:]


def measure(retriever: ChromaRetriever, questions: list[dict], top_k: int,
            *, seed: int | None = None) -> dict:
    rng = random.Random(seed)
    rows = []
    for question in questions:
        original = question["question"]
        query = typo(original, rng) if seed is not None else original
        hits = retriever.retrieve(query, top_k)
        references = [{"chunk_id": hit.chunk_id, "source": hit.source, "page": hit.page,
                       "section": hit.section, "score": hit.score} for hit in hits]
        rows.append({"id": question["id"], "type": question["type"],
                     "must_abstain": question["must_abstain"], "relevant": question["relevant"],
                     "query": query, "response": {"retrieved": references}})
    summary = summarise(rows)
    details = []
    for row, score in zip(rows, summary["per_question"], strict=True):
        details.append({"id": row["id"], "query": row["query"], "relevant": row["relevant"],
                        "retrieved": row["response"]["retrieved"],
                        **{key: score[key] for key in METRICS if key != "mrr"},
                        "reciprocal_rank": score["reciprocal_rank"]})
    return {"metrics": {key: summary[key] for key in METRICS}, "questions": details}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=HERE / "golden.jsonl")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.top_k < 5:
        parser.error("--top-k must be at least 5 to measure recall@5 and nDCG@5")
    if args.golden.suffix.lower() != ".jsonl":
        parser.error("--golden must point to a JSONL file")
    questions = load_golden(args.golden)
    settings = get_settings()
    retriever = ChromaRetriever(settings)
    info = retriever.index_info(fresh=True)
    if info.embed_model != settings.embed_model or not info.count:
        raise SystemExit("Choose a populated collection built with the configured embedding model")
    clean = measure(retriever, questions, args.top_k)
    noisy = measure(retriever, questions, args.top_k, seed=args.seed)
    changes = {key: round(noisy["metrics"][key] - clean["metrics"][key], 4)
               if clean["metrics"][key] is not None and noisy["metrics"][key] is not None
               else None for key in METRICS}
    now = datetime.now(timezone.utc)
    result = {"timestamp": now.isoformat(), "golden": args.golden.name,
              "index_id": info.index_id, "collection": settings.collection,
              "embedding_model": info.embed_model, "top_k": args.top_k, "noise_seed": args.seed,
              "golden_audit": audit_golden(questions), "clean": clean,
              "with_typos": noisy, "delta": changes}
    output = args.out or HERE / "results" / f"part-b-retrieval-{now:%Y%m%dT%H%M%SZ}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{'metric':<12} {'clean':>9} {'with typos':>10} {'change':>9}")
    for key in METRICS:
        print(f"{key:<12} {str(clean['metrics'][key]):>9} {str(noisy['metrics'][key]):>10} "
              f"{str(changes[key]):>9}")
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
