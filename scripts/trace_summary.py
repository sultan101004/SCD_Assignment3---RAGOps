#!/usr/bin/env python3
"""D3: summarise the trace log over a time window.

    python scripts/trace_summary.py --dir traces [--since 2026-11-29T00:00:00] [--until ...] [--out file.json]
"""
import argparse, json, math, sys
from pathlib import Path


def pct(v: list[float], q: float):
    if not v: return None
    v = sorted(v); return v[max(0, math.ceil(q / 100 * len(v)) - 1)]


def summarise(recs: list[dict]) -> dict:
    n = len(recs)
    top1 = [max(r["retrieved"], key=lambda x: x["score"])["score"] for r in recs if r["retrieved"]]
    bins = {f"{lo:.1f}-{lo+0.1:.1f}": sum(lo <= t < lo + 0.1 + (t == 1.0) * 1 for t in top1) for lo in [i / 10 for i in range(3, 10)]}
    stages = {}
    for r in recs:
        for k, v in r["latency_ms"].items(): stages.setdefault(k, []).append(v)
    return {
        "queries": n,
        "top1_similarity": {"count": len(top1), "p50": pct(top1, 50), "min": min(top1, default=None), "histogram": bins},
        "abstention_rate": round(sum(not r["response"]["answered_from_context"] for r in recs) / n, 4) if n else None,
        "cache_hit_rate": round(sum(r["cache"] == "HIT" for r in recs) / n, 4) if n else None,
        "p95_latency_ms_per_stage": {k: pct(v, 95) for k, v in stages.items()},
        "injection_attempts_flagged": sum(len(r["guardrails"]) for r in recs),
        "decisions": {d: sum(r["decision"] == d for r in recs) for d in {r["decision"] for r in recs}},
    }


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="traces", type=Path)
    ap.add_argument("--since", default=""); ap.add_argument("--until", default="9999"); ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    recs = [json.loads(l) for f in a.dir.glob("*.jsonl") for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = [r for r in recs if a.since <= r["timestamp"] <= a.until]
    out = json.dumps(summarise(recs), indent=2); print(out)
    if a.out: a.out.write_text(out + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
