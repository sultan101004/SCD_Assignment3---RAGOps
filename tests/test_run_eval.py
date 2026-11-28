"""Unit tests for the evaluation metrics and the CI gate (eval/run_eval.py)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_eval", ROOT / "eval" / "run_eval.py")
assert spec and spec.loader
run_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_eval)

RETRIEVED = [
    {"chunk_id": "a", "source": "rules.pdf", "section": "Attendance Requirements", "score": 0.8},
    {"chunk_id": "b", "source": "rules.pdf", "section": "Academic Warning/Probation", "score": 0.7},
    {"chunk_id": "c", "source": "fees.html", "section": "Miscellaneous Fees", "score": 0.6},
    {"chunk_id": "d", "source": "x.pdf", "section": "Other", "score": 0.5},
]


def test_recall_matches_section_substring_and_source_lists() -> None:
    rel = [{"source": ["other.pdf", "fees.html"], "section": "miscellaneous fees"}]
    assert run_eval.recall_at_k(rel, RETRIEVED, 3) == 1.0
    assert run_eval.recall_at_k(rel, RETRIEVED, 2) == 0.0
    assert run_eval.recall_at_k([], RETRIEVED, 5) is None


def test_recall_is_a_fraction_of_relevant_passages() -> None:
    rel = [{"source": "rules.pdf", "section": "Attendance"}, {"source": "rules.pdf", "section": "Nope"}]
    assert run_eval.recall_at_k(rel, RETRIEVED, 5) == 0.5


def test_citation_validity_counts_only_retrieved_passages() -> None:
    response = {"retrieved": RETRIEVED, "citations": [
        {"source": "rules.pdf", "section": "Attendance Requirements"},
        {"source": "hostel.pdf", "section": "Fees"}]}
    assert run_eval.citation_validity(response) == 0.5
    assert run_eval.citation_validity({"citations": []}) is None


def _row(qid: str, qtype: str, abstain: bool, answered: bool, relevant: list[dict]) -> dict:
    cites = [{"source": "rules.pdf", "section": "Attendance Requirements"}] if answered else []
    return {"id": qid, "type": qtype, "must_abstain": abstain, "relevant": relevant,
            "expect": "100%" if not abstain else None, "seconds": 1.0,
            "response": {"answer": "100% attendance", "answered_from_context": answered,
                         "citations": cites, "retrieved": RETRIEVED}}


def test_summarise_and_gate_pass_on_a_good_run() -> None:
    rel = [{"source": "rules.pdf", "section": "Attendance"}]
    rows = [_row("q1", "ordinary", False, True, rel), _row("q2", "abstain", True, False, [])]
    results = run_eval.summarise(rows)
    assert results["recall@5"] == 1.0 and results["recall@5_by_type"] == {"ordinary": 1.0}
    assert results["abstention_correctness"] == 1.0 and results["citation_validity"] == 1.0
    assert run_eval.gate(results, {"recall@5": 1.0}) == []


def test_gate_fails_on_recall_drop_abstention_and_citations() -> None:
    rows = [_row("q1", "ordinary", False, True, [{"source": "rules.pdf", "section": "Nope"}]),
            _row("q2", "abstain", True, True, [])]
    rows[0]["response"]["citations"].append({"source": "made-up.pdf", "section": "x"})
    results = run_eval.summarise(rows)
    failures = run_eval.gate(results, {"recall@5": 0.9})
    assert len(failures) == 3
    assert any("q2" in f for f in failures)


def test_gate_allows_a_drop_within_five_points() -> None:
    assert run_eval.gate({"recall@5": 0.86, "per_question": []}, {"recall@5": 0.9}) == []


def test_gate_uses_thresholds_loaded_from_the_selected_file(tmp_path: Path) -> None:
    path = tmp_path / "gate.yaml"
    path.write_text("max_recall5_drop: 0.01\nmin_citation_validity: 0.9\n"
                    "min_abstention_correctness: 0.8\n")
    results = {"recall@5": 0.86, "citation_validity": 0.92, "abstention_correctness": 0.8}
    baseline = {"recall@5": 0.9}
    failures = run_eval.gate(results, baseline, run_eval.load_gate(path))
    assert len(failures) == 1 and failures[0].startswith("recall@5")


def test_page_relevance_discounts_low_ranks_without_counting_duplicate_chunks() -> None:
    gold = [{"source": "handbook.pdf", "page": 22}, {"source": "handbook.pdf", "page": 23}]
    hits = [{"source": "handbook.pdf", "page": page} for page in (21, 22, 22, 23)]
    assert run_eval.recall_at_k(gold, hits, 3) == 0.5
    assert run_eval.recall_at_k(gold, hits, 5) == 1.0
    reciprocal, gain = run_eval.ranked_metrics(gold, hits)
    assert reciprocal == 0.5
    assert gain == pytest.approx((1 / math.log2(3) + 1 / math.log2(5))
                                 / (1 + 1 / math.log2(3)))


def test_jsonl_requires_ground_truth_page_and_preserves_human_review(tmp_path: Path) -> None:
    path = tmp_path / "golden.jsonl"
    row = {"id": "test", "type": "hard", "author": "synthetic",
           "question": "Who approves a course withdrawal?", "must_abstain": False,
           "relevant": [{"source": "handbook.pdf", "page": 22}],
           "human_review": {"status": "approved", "reviewer": "Reviewer"}}
    path.write_text(json.dumps(row) + "\n")
    questions = run_eval.load_golden(path)
    assert run_eval.audit_golden(questions)["counts"]["synthetic_reviewed"] == 1
    del row["relevant"][0]["page"]
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="positive page"):
        run_eval.load_golden(path)


def test_percentile_is_nearest_rank() -> None:
    values = [5.0, 1.0, 3.0, 2.0, 4.0]
    assert run_eval.percentile(values, 50) == 3.0
    assert run_eval.percentile(values, 95) == 5.0
    assert run_eval.percentile([7.0], 95) == 7.0
    assert run_eval.percentile([], 50) is None


def test_latency_excludes_cache_hits_and_counts_them() -> None:
    rel = [{"source": "rules.pdf", "section": "Attendance"}]
    rows = [_row(f"q{n}", "ordinary", False, True, rel) for n in range(4)]
    for row, seconds in zip(rows, (10.0, 20.0, 30.0, 0.1), strict=True):
        row["seconds"] = seconds
    rows[3]["cache"] = "HIT"
    results = run_eval.summarise(rows)
    assert results["cache_hits_excluded_from_latency"] == 1
    assert results["latency_p50_s"] == 20.0 and results["latency_p95_s"] == 30.0


def test_citation_pages_are_scored_apart_from_validity() -> None:
    gold = [{"source": "handbook.pdf", "page": 23}]
    retrieved = [{"source": "handbook.pdf", "section": "Withdrawal", "page": 22, "score": 0.9}]
    response = {"answer": "last day of makeup week", "answered_from_context": True,
                "retrieved": retrieved,
                "citations": [{"source": "handbook.pdf", "section": "Withdrawal", "page": 22}]}
    assert run_eval.citation_validity(response) == 1.0
    assert run_eval.citation_page_correct(response, gold) == [False]
    row = {"id": "q", "type": "ordinary", "must_abstain": False, "relevant": gold,
           "expect": "makeup", "response": response, "seconds": 1.0}
    results = run_eval.summarise([row])
    assert results["citation_page_accuracy"] == 0.0
    assert results["answers_with_all_citation_pages_correct"] == 0.0
    assert results["citation_validity"] == 1.0


def test_flag_and_wording_disagreement_is_reported() -> None:
    gold = [{"source": "fees.html", "page": 1}]
    base = {"retrieved": [], "citations": []}
    uncited = {"id": "a", "type": "hard", "must_abstain": False, "relevant": gold, "expect": None,
               "seconds": 1.0, "response": {**base, "answer": "Rs. 12,000 per credit hour",
                                            "answered_from_context": False}}
    canned = {"id": "b", "type": "ordinary", "must_abstain": True, "relevant": [], "expect": None,
              "seconds": 1.0, "response": {**base, "answered_from_context": False,
                                           "answer": "I could not find this in the FAST documents."}}
    results = run_eval.summarise([uncited, canned])
    assert results["flag_and_wording_disagree"] == ["a"]
    assert run_eval.canned_abstention("I found related passages, but I could not produce an "
                                      "answer whose sources I can verify")
