#!/usr/bin/env python3
"""E2/E4: how well do the golden questions cover the live queries?

For each live query the most similar golden question is found. Coverage = share of live queries
whose best similarity is >= --threshold. Exit code 1 when coverage < --min-coverage.

    python eval/coverage.py --golden eval/golden.jsonl --live eval/live_queries.jsonl \
        --threshold 0.30 --min-coverage 0.85 --method tfidf --out eval/results/coverage-before.json

--method tfidf  : word TF-IDF cosine, no model needed (what was run for the committed results).
--method ollama : nomic-embed-text through Ollama (the pipeline's own embedder); needs OLLAMA_URL.
The two methods give different score scales, so the threshold is only meaningful per method.
"""
import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

STOP = set("a an the is are of to in for on and or do does i my me can how what when which it be if at by with from this that there any".split())


def toks(t):
    return [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP]


def tfidf_vectors(texts):
    docs = [Counter(toks(t)) for t in texts]
    df = Counter(w for d in docs for w in d)
    n = len(docs)
    return [{w: c * (math.log((1 + n) / (1 + df[w])) + 1) for w, c in d.items()} for d in docs]


def cos(a, b):
    num = sum(v * b.get(k, 0) for k, v in a.items())
    den = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return num / den if den else 0.0


def ollama_vectors(texts):
    import httpx
    url = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    r = httpx.post(f"{url}/api/embed", json={"model": "nomic-embed-text",
                                              "input": ["search_query: " + t for t in texts]}, timeout=300)
    r.raise_for_status()
    return r.json()["embeddings"]


def dense_cos(a, b):
    num = sum(x * y for x, y in zip(a, b))
    return num / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def measure(golden, live, method):
    gq = [g["question"] for g in golden]
    lq = [q["query"] for q in live]
    vecs, sim = (ollama_vectors(gq + lq), dense_cos) if method == "ollama" else (tfidf_vectors(gq + lq), cos)
    gv, lv = vecs[:len(gq)], vecs[len(gq):]
    rows = []
    for q, v in zip(live, lv):
        best = max(range(len(gv)), key=lambda i: sim(v, gv[i]))
        rows.append({"id": q["id"], "domain": q["domain"], "query": q["query"],
                     "best_golden": golden[best]["id"], "similarity": round(sim(v, gv[best]), 4)})
    return rows


def share(rows, threshold, domain):
    sel = [r for r in rows if r["domain"] == domain]
    return round(sum(r["similarity"] >= threshold for r in sel) / max(1, len(sel)), 4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", type=Path, default=Path("eval/golden.jsonl"))
    ap.add_argument("--live", type=Path, default=Path("eval/live_queries.jsonl"))
    ap.add_argument("--threshold", type=float, required=True)
    ap.add_argument("--min-coverage", type=float, default=0.85)
    ap.add_argument("--method", choices=["tfidf", "ollama"], default="tfidf")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    golden = [json.loads(x) for x in a.golden.read_text(encoding="utf-8").splitlines() if x.strip()]
    live = [json.loads(x) for x in a.live.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = measure(golden, live, a.method)
    covered = [r for r in rows if r["similarity"] >= a.threshold]
    cov = round(len(covered) / len(rows), 4)
    report = {"method": a.method, "threshold": a.threshold, "min_coverage": a.min_coverage,
              "golden_questions": len(golden), "live_queries": len(rows), "covered": len(covered),
              "coverage": cov, "passed": cov >= a.min_coverage,
              "coverage_in_domain": share(rows, a.threshold, "in"),
              "coverage_out_of_domain": share(rows, a.threshold, "out"),
              "uncovered": [r for r in rows if r["similarity"] < a.threshold], "rows": rows}
    print(json.dumps({k: v for k, v in report.items() if k not in ("rows",)}, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
