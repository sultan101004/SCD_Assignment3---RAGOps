#!/usr/bin/env python3
"""Compare two part-b-e2e-*.json files: aggregate metrics side by side, then the questions
whose answer, flag, citations, citation page correctness or abstention outcome differ.

    python eval/compare_runs.py RUN1.json RUN2.json [--out eval/results/part-b-run-comparison-<UTC>.md]

The script only reports differences. It does not explain them: a cause has to be shown from
other evidence (a cache HIT count, the temperature setting) or written as "cause not
established".
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

METRICS = ("recall@3", "recall@5", "mrr", "ndcg@5", "citation_validity", "citation_page_accuracy",
           "answers_with_all_citation_pages_correct", "abstention_correctness",
           "answer_rate_on_answerable", "expect_hit_rate", "latency_p50_s", "latency_p95_s",
           "cache_hits_excluded_from_latency", "citations_total")


def _citations(response: dict) -> list[tuple]:
    return sorted((c.get("source"), c.get("section"), c.get("page"))
                  for c in response.get("citations") or [])


def _by_id(run: dict) -> dict[str, dict]:
    return {row["id"]: row for row in run["responses"]}


def _page_flags(run: dict) -> dict[str, list | None]:
    return {q["id"]: q.get("citation_pages_correct") for q in run.get("per_question", [])}


def differences(first: dict, second: dict) -> list[dict]:
    """One entry per question id whose outcome differs, listing which aspects differ."""
    a_rows, b_rows = _by_id(first), _by_id(second)
    a_pages, b_pages = _page_flags(first), _page_flags(second)
    found = []
    for qid in sorted(set(a_rows) | set(b_rows)):
        a, b = a_rows.get(qid), b_rows.get(qid)
        if a is None or b is None:
            found.append({"id": qid, "aspects": ["missing from one run"], "a": a, "b": b})
            continue
        ra, rb = a["response"], b["response"]
        aspects = []
        if ra.get("answer") != rb.get("answer"):
            aspects.append("answer text")
        if bool(ra.get("answered_from_context")) != bool(rb.get("answered_from_context")):
            aspects.append("answered_from_context")
            if a["must_abstain"]:
                aspects.append("abstention outcome")
        if _citations(ra) != _citations(rb):
            aspects.append("citations")
        if a_pages.get(qid) != b_pages.get(qid):
            aspects.append("citation page correctness")
        if aspects:
            found.append({"id": qid, "aspects": aspects, "a": a, "b": b,
                          "cache": (a.get("cache"), b.get("cache"))})
    return found


def _fmt(value: object) -> str:
    return "n/a" if value is None else str(value)


def _delta(a: object, b: object) -> str:
    if isinstance(a, bool) or isinstance(b, bool):
        return ""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return f"{b - a:+.4g}"
    return ""


def _short(text: object, width: int = 90) -> str:
    text = " ".join(str(text or "").split()).replace("|", "/")
    return text if len(text) <= width else text[:width - 3] + "..."


def render(first: dict, second: dict, names: tuple[str, str]) -> str:
    lines = [f"# Run comparison: {names[0]} and {names[1]}", "",
             f"Seeds: {first.get('seed')} and {second.get('seed')}. "
             f"Questions: {first.get('questions')} and {second.get('questions')}.", "",
             "## Aggregate metrics", "",
             "| metric | run 1 | run 2 | difference |", "| --- | --- | --- | --- |"]
    for key in METRICS:
        a, b = first.get(key), second.get(key)
        lines.append(f"| {key} | {_fmt(a)} | {_fmt(b)} | {_delta(a, b)} |")
    for key in ("flag_and_wording_disagree",):
        a, b = first.get(key), second.get(key)
        lines.append(f"| {key} | {_fmt(a)} | {_fmt(b)} | {'same' if a == b else 'differs'} |")
    diffs = differences(first, second)
    lines += ["", f"## Questions that differ ({len(diffs)})", ""]
    if not diffs:
        lines.append("None: every answer, flag, citation set and citation page check is identical.")
    else:
        lines += ["| id | what differs | cache (run 1, run 2) | run 1 answer | run 2 answer |",
                  "| --- | --- | --- | --- | --- |"]
        for item in diffs:
            a, b = item["a"], item["b"]
            lines.append("| {} | {} | {} | {} | {} |".format(
                item["id"], ", ".join(item["aspects"]), item.get("cache", ""),
                _short((a or {}).get("response", {}).get("answer")),
                _short((b or {}).get("response", {}).get("answer"))))
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run1", type=Path)
    parser.add_argument("run2", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    first = json.loads(args.run1.read_text(encoding="utf-8"))
    second = json.loads(args.run2.read_text(encoding="utf-8"))
    text = render(first, second, (args.run1.name, args.run2.name))
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
