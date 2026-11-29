#!/usr/bin/env python3
"""Score a running RAHBAR against a golden set, and gate CI on the result (section 5).

    python eval/run_eval.py --api http://<ingress>                 # your corpus
    python eval/run_eval.py --api ... --golden eval/fixtures/golden.fixture.yaml
    python eval/run_eval.py --api ... --update-baseline            # after a deliberate improvement

Exit code 0 when every gate passes, 1 when any fails. CI relies on that exit code.

recall@k, citation validity, the summary and the gate are below; how sections are
matched is explained in docs/PIPELINE.md ("Evaluation method").
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import yaml

HERE = Path(__file__).resolve().parent

# The gate from section 5.4. Change these only with a reason written in docs/PIPELINE.md.
GATE_PATH = HERE / "gate.yaml"


def load_golden(path: Path) -> list[dict]:
    if path.suffix.lower() == ".jsonl":
        rows = []
        seen = set()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                validate_golden_row(row)
                if row["id"] in seen:
                    raise ValueError(f"repeated ID {row['id']}")
                seen.add(row["id"])
                rows.append(row)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
        if not rows:
            raise ValueError(f"no questions in {path}")
        return rows
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    questions = data.get("questions") or []
    if not questions:
        sys.exit(f"no questions in {path}")
    return questions


def validate_golden_row(row: object) -> None:
    if not isinstance(row, dict):
        raise ValueError("each line must be a question object")
    for key in ("id", "type", "question"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"{key} must be a nonempty string")
    if not 3 <= len(row["question"].strip()) <= 500:
        raise ValueError("question must contain 3 to 500 characters")
    if row.get("author") not in ("human", "synthetic"):
        raise ValueError("author must be human or synthetic")
    review = row.get("human_review")
    if review is not None and (not isinstance(review, dict) or review.get("status") != "approved"
                               or not isinstance(review.get("reviewer"), str)
                               or not review["reviewer"].strip()):
        raise ValueError("human_review must be null or include an approved status and reviewer")
    evidence = row.get("relevant")
    if type(row.get("must_abstain")) is not bool or not isinstance(evidence, list):
        raise ValueError("must_abstain must be boolean and relevant must be a list")
    if row["must_abstain"] == bool(evidence):
        raise ValueError("answerable questions need evidence; abstentions must have none")
    locations = set()
    for reference in evidence:
        if not isinstance(reference, dict) or not isinstance(reference.get("source"), str) \
                or not reference["source"].strip() or type(reference.get("page")) is not int \
                or reference["page"] < 1:
            raise ValueError("each evidence reference needs a filename and positive page number")
        location = (reference["source"], reference["page"])
        if location in locations:
            raise ValueError("duplicate evidence filename and page")
        locations.add(location)


def audit_golden(questions: list[dict]) -> dict[str, dict[str, int]]:
    counts = {
        "questions": len(questions),
        "answerable": sum(not row["must_abstain"] for row in questions),
        "unanswerable": sum(row["must_abstain"] for row in questions),
        "hard": sum(row["type"] == "hard" for row in questions),
        "human_authored": sum(row["author"] == "human" for row in questions),
        "synthetic_reviewed": sum(row["author"] == "synthetic" and row.get("human_review") is not None
                                  for row in questions),
    }
    minimum = {"questions": 25, "answerable": 15, "unanswerable": 5, "hard": 5,
               "human_authored": 8, "synthetic_reviewed": 8}
    return {"counts": counts, "remaining": {key: amount - counts[key]
                                            for key, amount in minimum.items()
                                            if counts[key] < amount}}


def ask(client: httpx.Client, api: str, question: str) -> dict:
    """POST one question and return the AskResponse as a dict (see api/app/schemas.py)."""
    response = client.post(f"{api.rstrip('/')}/api/ask", json={"question": question})
    response.raise_for_status()
    return response.json()


def ask_timed(client: httpx.Client, api: str, question: str) -> tuple[dict, str | None, float]:
    """Like ask(), but also return the X-Cache header (HIT or MISS) and the seconds taken."""
    started = time.perf_counter()
    response = client.post(f"{api.rstrip('/')}/api/ask", json={"question": question})
    response.raise_for_status()
    return response.json(), response.headers.get("X-Cache"), round(time.perf_counter() - started, 2)


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile: the smallest value with at least pct percent of the values
    at or below it. None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


# The wording the API itself uses when it declines (api/app/services/grounding.py). A reply
# that carries this wording but sets answered_from_context=true, or the reverse, is suspect.
# A model-written refusal in other words is not recognised, so this is a prompt for review,
# not a verdict.
_CANNED_PHRASES = (
    "i could not find this in the",
    "i could not produce an answer whose sources",
    "i could not produce a verified answer",
)


def canned_abstention(answer: object) -> bool:
    text = " ".join(str(answer or "").lower().split())
    return any(phrase in text for phrase in _CANNED_PHRASES)


def _norm(text: object) -> str:
    return re.sub(r"[^a-z0-9.%]+", " ", str(text or "").lower()).strip()


def matches(relevant: dict, hit: dict) -> bool:
    """A retrieved passage satisfies a golden entry when its source is the golden source (or
    one of a list of sources carrying the same text) and the golden section is a substring of
    the section the chunker recorded. Substring, not equality: the chunker's labels can carry
    more than the heading (docs/PIPELINE.md, "Evaluation method")."""
    sources = relevant.get("source")
    sources = sources if isinstance(sources, list) else [sources]
    if _norm(hit.get("source")) not in {_norm(s) for s in sources}:
        return False
    page = relevant.get("page")
    if page is not None and hit.get("page") != page:
        return False
    want = _norm(relevant.get("section"))
    return want in _norm(hit.get("section")) if want else page is not None


def recall_at_k(relevant: list[dict], retrieved: list[dict], k: int) -> float | None:
    """Fraction of the relevant (source, section) pairs found in the top k retrieved.
    Return None when the question has no relevant passages (must-abstain questions)."""
    if not relevant:
        return None
    top = retrieved[:k]
    found = sum(1 for rel in relevant if any(matches(rel, hit) for hit in top))
    return found / len(relevant)


def ranked_metrics(relevant: list[dict], retrieved: list[dict]) -> tuple[float | None, float | None]:
    """Reciprocal rank and nDCG@5, counting each evidence reference once."""
    if not relevant:
        return None, None
    unmatched = list(relevant)
    reciprocal = gain = 0.0
    for rank, passage in enumerate(retrieved, start=1):
        match = next((ref for ref in unmatched if matches(ref, passage)), None)
        if match is None:
            continue
        unmatched.remove(match)
        if reciprocal == 0.0:
            reciprocal = 1.0 / rank
        if rank <= 5:
            gain += 1.0 / math.log2(rank + 1)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(5, len(relevant)) + 1))
    return reciprocal, gain / ideal


def _valid(citation: dict, retrieved: list[dict]) -> bool:
    return any(_norm(citation.get("source")) == _norm(r.get("source"))
               and _norm(citation.get("section")) == _norm(r.get("section"))
               and citation.get("page") == r.get("page") for r in retrieved)


def citation_validity(response: dict) -> float | None:
    """Fraction of the response's citations that match a passage in response['retrieved'].
    Return None when there are no citations."""
    citations = response.get("citations") or []
    if not citations:
        return None
    retrieved = response.get("retrieved") or []
    return sum(1 for c in citations if _valid(c, retrieved)) / len(citations)


def citation_pages(response: dict) -> list[tuple[str, int | None]]:
    """The (source, page) of each citation in a response."""
    return [(_norm(c.get("source")), c.get("page")) for c in response.get("citations") or []]


def citation_page_correct(response: dict, relevant: list[dict]) -> list[bool]:
    """For each citation, whether its (source, page) is one of the golden pages. This is a
    different question from citation_validity, which only asks whether the citation matches
    a passage that was retrieved."""
    gold = {(_norm(ref.get("source")), ref.get("page")) for ref in relevant
            if ref.get("page") is not None and not isinstance(ref.get("source"), list)}
    return [pair in gold for pair in citation_pages(response)]


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def summarise(rows: list[dict]) -> dict:
    """Overall recall@3, recall@5, citation validity and abstention correctness, plus
    recall@5 broken down by question type. This dict becomes results.json."""
    per_question = []
    by_type: dict[str, list[float]] = {}
    r3: list[float] = []
    r5: list[float] = []
    reciprocal_ranks: list[float] = []
    discounted_gains: list[float] = []
    cited = valid = 0
    abstain_total = abstain_ok = 0
    answerable = answered = expect_total = expect_hit = 0
    page_cited = page_right = 0
    answers_cited = answers_all_right = 0
    disagree: list[str] = []
    for row in rows:
        resp = row["response"]
        retrieved = resp.get("retrieved") or []
        rec3 = recall_at_k(row["relevant"], retrieved, 3)
        rec5 = recall_at_k(row["relevant"], retrieved, 5)
        reciprocal, gain = ranked_metrics(row["relevant"], retrieved)
        if reciprocal is not None and gain is not None:
            reciprocal_ranks.append(reciprocal)
            discounted_gains.append(gain)
        if rec5 is not None and rec3 is not None:
            r3.append(rec3)
            r5.append(rec5)
            by_type.setdefault(row["type"], []).append(rec5)
        citations = resp.get("citations") or []
        cited += len(citations)
        valid += sum(1 for c in citations if _valid(c, retrieved))
        declined = not resp.get("answered_from_context")
        if bool(resp.get("answered_from_context")) == canned_abstention(resp.get("answer")):
            disagree.append(row["id"])
        page_flags = citation_page_correct(resp, row["relevant"]) \
            if not row["must_abstain"] and row["relevant"] else []
        page_cited += len(page_flags)
        page_right += sum(page_flags)
        if page_flags:
            answers_cited += 1
            answers_all_right += int(all(page_flags))
        if row["must_abstain"]:
            abstain_total += 1
            abstain_ok += int(declined)
        else:
            answerable += 1
            answered += int(not declined)
            if row.get("expect"):
                expect_total += 1
                expect_hit += int(_norm(row["expect"]) in _norm(resp.get("answer")))
        per_question.append({
            "id": row["id"], "type": row["type"], "recall@3": rec3, "recall@5": rec5,
            "reciprocal_rank": reciprocal, "ndcg@5": gain,
            "answered_from_context": not declined, "must_abstain": row["must_abstain"],
            "citations": len(citations), "citation_validity": citation_validity(resp),
            "citation_pages_correct": page_flags or None,
            "cache": row.get("cache"),
            "expect_found": (_norm(row["expect"]) in _norm(resp.get("answer")))
            if row.get("expect") else None,
            "top_scores": [r.get("score") for r in retrieved[:5]],
            "seconds": row.get("seconds"),
        })
    hits = [r for r in rows if r.get("cache") == "HIT"]
    seconds = [r["seconds"] for r in rows
               if r.get("cache") != "HIT" and r.get("seconds") is not None]
    return {
        "recall@3": _mean(r3),
        "recall@5": _mean(r5),
        "mrr": _mean(reciprocal_ranks),
        "ndcg@5": _mean(discounted_gains),
        "recall@5_by_type": {t: _mean(v) for t, v in sorted(by_type.items())},
        "citation_validity": round(valid / cited, 4) if cited else None,
        "citations_total": cited,
        "abstention_correctness": round(abstain_ok / abstain_total, 4) if abstain_total else None,
        "answer_rate_on_answerable": round(answered / answerable, 4) if answerable else None,
        "expect_hit_rate": round(expect_hit / expect_total, 4) if expect_total else None,
        "citation_page_accuracy": round(page_right / page_cited, 4) if page_cited else None,
        "citation_pages_total": page_cited,
        "answers_with_all_citation_pages_correct":
            round(answers_all_right / answers_cited, 4) if answers_cited else None,
        "flag_and_wording_disagree": disagree,
        "latency_p50_s": percentile(seconds, 50),
        "latency_p95_s": percentile(seconds, 95),
        "cache_hits_excluded_from_latency": len(hits),
        "per_question": per_question,
    }


def load_gate(path: Path) -> dict[str, float]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings = {}
    for name in ("max_recall5_drop", "min_citation_validity", "min_abstention_correctness"):
        value = raw.get(name) if isinstance(raw, dict) else None
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"{path}: {name} must be a number between 0 and 1")
        settings[name] = float(value)
    return settings


def gate(results: dict, baseline: dict | None, settings: dict[str, float] | None = None) -> list[str]:
    """Return one message per failed gate (section 5.4); an empty list means pass."""
    failures: list[str] = []
    settings = load_gate(GATE_PATH) if settings is None else settings
    max_drop = settings["max_recall5_drop"]
    recall5 = results.get("recall@5")
    if baseline and baseline.get("recall@5") is not None and recall5 is not None:
        floor = baseline["recall@5"] - max_drop
        if recall5 < floor - 1e-9:
            failures.append(f"recall@5 {recall5:.3f} is more than {max_drop:.0%} "
                            f"below the baseline {baseline['recall@5']:.3f}")
    abstention = results.get("abstention_correctness")
    min_abstention = settings["min_abstention_correctness"]
    if abstention is not None and abstention < min_abstention:
        wrong = [q["id"] for q in results.get("per_question", [])
                 if q["must_abstain"] and q["answered_from_context"]]
        failures.append(f"must-abstain questions answered from context: {wrong} "
                        f"(abstention correctness {abstention:.0%}, required {min_abstention:.0%})")
    validity = results.get("citation_validity")
    min_citations = settings["min_citation_validity"]
    if validity is not None and validity < min_citations:
        failures.append(f"citation validity {validity:.1%} is below "
                        f"{min_citations:.0%}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate RAHBAR against a golden set.")
    parser.add_argument("--api", help="base URL of a running RAHBAR API")
    parser.add_argument("--host", help="Host header, when your Ingress rule names a host")
    parser.add_argument("--golden", type=Path, default=HERE / "golden.yaml")
    parser.add_argument("--baseline", type=Path, default=HERE / "baseline.json")
    parser.add_argument("--out", type=Path, default=HERE / "results.json")
    parser.add_argument("--gate-config", type=Path, default=GATE_PATH)
    parser.add_argument("--audit-golden", action="store_true",
                        help="validate a JSONL golden set and report outstanding requirements")
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--pace", type=float, default=0.0,
                        help="seconds to wait between questions (hosted free-tier rate limits)")
    parser.add_argument("--seed", type=int,
                        help="shuffle the question order with this seed and record it; "
                             "this does not seed the model")
    parser.add_argument("--results-dir", type=Path,
                        help="also write part-b-e2e-<UTC>.json here, with the raw responses")
    parser.add_argument("--update-baseline", action="store_true",
                        help="write these results as the new baseline")
    args = parser.parse_args()
    if args.audit_golden:
        if args.golden.suffix.lower() != ".jsonl":
            parser.error("--audit-golden expects --golden pointing to a JSONL file")
        try:
            audit = audit_golden(load_golden(args.golden))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(json.dumps(audit, indent=2))
        return int(bool(audit["remaining"]))
    if args.api is None:
        parser.error("--api is required when running the evaluation")
    try:
        gate_settings = load_gate(args.gate_config)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))

    questions = load_golden(args.golden)
    if args.seed is not None:
        random.Random(args.seed).shuffle(questions)
    rows = []
    headers = {"Host": args.host} if args.host else {}
    with httpx.Client(timeout=args.request_timeout, headers=headers) as client:
        for q in questions:
            response, cache, elapsed = ask_timed(client, args.api, q["question"])
            rows.append({
                "id": q["id"], "question": q["question"], "type": q.get("type", "ordinary"),
                "must_abstain": bool(q.get("must_abstain", False)),
                "relevant": q.get("relevant") or [],
                "expect": q.get("expect"),
                "response": response,
                "seconds": elapsed, "cache": cache,
            })
            print(f"  {q['id']:<5} {rows[-1]['seconds']:>6.2f}s  {q['question'][:60]}")
            if args.pace:
                time.sleep(args.pace)

    try:
        results = summarise(rows)
        baseline = json.loads(args.baseline.read_text()) if args.baseline.exists() else None
        failures = gate(results, baseline, gate_settings)
    except NotImplementedError as exc:
        print(f"\nnot implemented yet: {exc}")
        return 2

    results["golden"] = str(args.golden)
    results["questions"] = len(rows)
    results["gate_thresholds"] = gate_settings
    results["gate_failures"] = failures
    results["seed"] = args.seed
    for key in ("recall@3", "recall@5", "mrr", "ndcg@5", "recall@5_by_type", "citation_validity",
                "citation_page_accuracy", "answers_with_all_citation_pages_correct",
                "abstention_correctness", "answer_rate_on_answerable", "expect_hit_rate",
                "latency_p50_s", "latency_p95_s", "cache_hits_excluded_from_latency",
                "flag_and_wording_disagree"):
        print(f"  {key:<26} {results[key]}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nresults written to {args.out}")
    if args.results_dir:
        now = datetime.now(timezone.utc)
        full = args.results_dir / f"part-b-e2e-{now:%Y%m%dT%H%M%SZ}.json"
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(json.dumps({**results, "timestamp": now.isoformat(), "api": args.api,
                                    "responses": rows}, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
        print(f"full run written to {full}")
    if args.update_baseline:
        args.baseline.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"baseline updated: {args.baseline}")

    if failures:
        print("\nGATE FAILED")
        for message in failures:
            print(f"  - {message}")
        return 1
    print("\ngate passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
