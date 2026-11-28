#!/usr/bin/env python3
"""Measure retrieval alone, without generation, to tune three numbers with data:

1. chunk (size, overlap): recall@3/@5 on the golden set for each indexed collection;
2. RELEVANCE_FLOOR: the top-1 similarity of answerable vs must-abstain questions;
3. CACHE_THRESHOLD: similarity of paraphrase pairs (should hit) vs near-miss pairs that
   ask something different (must not hit).

It runs where the API's code and Chroma are reachable, e.g. inside the api image:

    docker run --rm --network <net> -v "$PWD:/repo" -e CHROMA_HOST=chroma \\
      -e OLLAMA_URL=http://host.docker.internal:11434 rahbar-api:<tag> \\
      python /repo/eval/tune_retrieval.py rahbar rahbar-c150 rahbar-c500

Output is printed and written to eval/tuning.json; docs/PIPELINE.md quotes it.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "api"))

from app.config import get_settings  # noqa: E402
from app.retrieval.chroma import ChromaRetriever  # noqa: E402
from app.services.cache import cosine  # noqa: E402

spec = importlib.util.spec_from_file_location("run_eval", HERE / "run_eval.py")
assert spec and spec.loader
run_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_eval)

def evaluate(collection: str, questions: list[dict], ks: tuple[int, ...]) -> dict:
    settings = dataclasses.replace(get_settings(), collection=collection, retriever="chroma")
    retriever = ChromaRetriever(settings)
    info = retriever.index_info(fresh=True)
    out: dict = {"collection": collection, "chunks": info.count, "by_k": {}}
    top1: dict[str, list[tuple[float, str]]] = {"answerable": [], "abstain": []}
    for k in ks:
        rows = []
        for q in questions:
            passages = retriever.retrieve(q["question"], k)
            retrieved = [{"source": p.source, "section": p.section, "page": p.page, "score": p.score}
                         for p in passages]
            rows.append({"id": q["id"], "type": q.get("type", "ordinary"),
                         "must_abstain": bool(q.get("must_abstain")),
                         "relevant": q.get("relevant") or [], "expect": None,
                         "response": {"retrieved": retrieved, "citations": [],
                                      "answered_from_context": False, "answer": ""}})
            if k == max(ks):
                best = max((p.score for p in passages if not p.lexical), default=0.0)
                lexical = any(p.lexical for p in passages)
                top1["abstain" if q.get("must_abstain") else "answerable"].append(
                    (round(best, 3), q["id"] + ("+lexical" if lexical else "")))
        s = run_eval.summarise(rows)
        out["by_k"][k] = {"recall@3": s["recall@3"], "recall@5": s["recall@5"],
                          "recall@5_by_type": s["recall@5_by_type"],
                          "misses@5": [p["id"] for p in s["per_question"]
                                       if p["recall@5"] is not None and p["recall@5"] < 1]}
    out["top1_similarity"] = {k: sorted(vals) for k, vals in top1.items()}
    return out


def cache_pairs(collection: str, pairs: dict, thresholds: list[float]) -> dict:
    settings = dataclasses.replace(get_settings(), collection=collection, retriever="chroma")
    emb = ChromaRetriever(settings).embedder
    same = [round(cosine(emb.embed_query(a), emb.embed_query(b)), 4)
            for a, b in pairs["paraphrase"]]
    diff = [round(cosine(emb.embed_query(a), emb.embed_query(b)), 4)
            for a, b in pairs["near_miss"]]
    table = {}
    for t in thresholds:
        table[str(t)] = {"true_hits": sum(s >= t for s in same),
                         "false_hits": sum(d >= t for d in diff)}
    return {"paraphrase": same, "near_miss": diff, "thresholds": table,
            "pairs": pairs}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collections", nargs="*", default=[get_settings().collection])
    parser.add_argument("--golden", type=Path, default=HERE / "golden.yaml")
    parser.add_argument("--pairs", type=Path, default=HERE / "cache_pairs.yaml")
    parser.add_argument("--top-k", type=int, nargs="+", default=[1, 3, 5, 8])
    parser.add_argument("--cache-thresholds", type=float, nargs="+", default=[0.90, 0.93, 0.95, 0.97])
    parser.add_argument("--out", type=Path, default=HERE / "tuning.json")
    args = parser.parse_args()
    if any(k < 1 for k in args.top_k) or any(not 0 <= t <= 1 for t in args.cache_thresholds):
        parser.error("top-k values must be positive; cache thresholds must be between 0 and 1")
    golden = run_eval.load_golden(args.golden)
    pairs = yaml.safe_load(args.pairs.read_text(encoding="utf-8"))
    report = {"configs": [evaluate(c, golden, tuple(args.top_k)) for c in args.collections],
              "cache": cache_pairs(args.collections[0], pairs, args.cache_thresholds)}
    for cfg in report["configs"]:
        print(f"\n== {cfg['collection']} ({cfg['chunks']} chunks)")
        for k, v in cfg["by_k"].items():
            print(f"  top_k={k}: recall@3={v['recall@3']} recall@5={v['recall@5']} "
                  f"by_type={v['recall@5_by_type']} misses={v['misses@5']}")
        print(f"  top-1 similarity: {cfg['top1_similarity']}")
    print(f"\n== cache: {json.dumps(report['cache']['thresholds'])}")
    print(f"   paraphrase={report['cache']['paraphrase']} near_miss={report['cache']['near_miss']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
