"""Compare completed Part B summaries for a prompt-only release."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import yaml

from checkpoints import save

DEFAULT_CONFIG = Path(__file__).with_name("release_gate.yaml")
IDENTITY = ("seed", "top_k", "collection", "index_id", "judge_model",
            "golden_sha256", "pairs_sha256")


def number(value: object, label: str, upper: float = math.inf) -> float:
    if (isinstance(value, bool) or not isinstance(value, (float, int))
            or not math.isfinite(value) or not 0 <= value <= upper):
        raise ValueError(f"Invalid or missing number for {label}")
    return float(value)


def compare(baseline: dict, candidate: dict, config: dict) -> dict:
    if any(baseline.get(key) is None or baseline.get(key) != candidate.get(key) for key in IDENTITY):
        raise ValueError("Use the same seed, retrieval settings, index, datasets and judge")
    before_variant = baseline.get("prompt_variant", "baseline")
    after_variant = candidate.get("prompt_variant")
    if before_variant != "baseline" or not after_variant or after_variant == before_variant:
        raise ValueError("A baseline summary and a named new prompt variant are required")
    if baseline["golden_audit"]["remaining"] or candidate["golden_audit"]["remaining"]:
        raise ValueError("Finish the golden-set audit before applying the release gate")
    if len(baseline["runs"]) != 2 or len(candidate["runs"]) != 2:
        raise ValueError("Both summaries need two complete repetitions")

    recall_drop = number(config.get("max_recall_at_5_drop"), "max_recall_at_5_drop", 1)
    min_faithfulness = number(config.get("min_faithfulness"), "min_faithfulness", 1)
    max_latency = number(config.get("max_latency_p95_s"), "max_latency_p95_s")
    citation_drop = number(config.get("max_citation_validity_drop"), "max_citation_validity_drop", 1)
    checks = []
    for run, (before, after) in enumerate(zip(baseline["runs"], candidate["runs"], strict=True), 1):
        base_recall = number(before["retrieval_clean"]["recall@5"], "baseline recall@5", 1)
        base_answers = before["answers"]
        answers = after["answers"]
        limits = [
            ("recall@5", after["retrieval_clean"]["recall@5"], max(0.0, base_recall - recall_drop), ">="),
            ("faithfulness", answers["faithfulness"], min_faithfulness, ">="),
            ("citation_validity", answers["citation_validity"],
             max(0.0, number(base_answers["citation_validity"], "baseline citation validity", 1) - citation_drop),
             ">="),
            ("abstention_correctness", answers["abstention_correctness"],
             number(base_answers["abstention_correctness"], "baseline abstention correctness", 1), ">="),
            ("factual_answers_judged", answers["factual_answers_judged"],
             number(base_answers["factual_answers_judged"], "baseline factual answer count"), ">="),
            ("latency_p95_s", answers["latency_p95_s"], max_latency, "<="),
        ]
        for metric, raw, bound, direction in limits:
            upper = math.inf if metric in {"latency_p95_s", "factual_answers_judged"} else 1
            observed = number(raw, metric, upper) if raw is not None else None
            passed = observed is not None and (observed >= bound if direction == ">=" else observed <= bound)
            checks.append({"run": run, "metric": metric, "value": observed, "operator": direction,
                           "bound": bound, "passed": passed})
    return {"candidate": after_variant, "baseline": before_variant, "index_id": baseline["index_id"],
            "passed": all(row["passed"] for row in checks), "thresholds": config, "checks": checks}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
        report = compare(baseline, candidate, yaml.safe_load(args.config.read_text(encoding="utf-8")))
    except (OSError, KeyError, TypeError, ValueError, AttributeError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    save(args.out, report)
    for row in report["checks"]:
        status = "PASS" if row["passed"] else "FAIL"
        value = "unavailable" if row["value"] is None else f"{row['value']:.4f}"
        print(f"Run {row['run']} {status} {row['metric']}: {value} "
              f"{row['operator']} {row['bound']:.4f}")
    print(f"Release gate {'passed' if report['passed'] else 'failed'}. Report: {args.out}")
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
