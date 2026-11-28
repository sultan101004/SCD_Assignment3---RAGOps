"""Unit tests for eval/compare_runs.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("compare_runs", ROOT / "eval" / "compare_runs.py")
assert spec and spec.loader
compare_runs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare_runs)


def _run(answer: str, flag: bool, page: int, cache: str = "MISS", p50: float = 40.0) -> dict:
    cite = [{"source": "h.pdf", "section": "S", "page": page}] if flag else []
    return {"seed": 42, "questions": 1, "recall@5": 1.0, "latency_p50_s": p50,
            "flag_and_wording_disagree": [],
            "per_question": [{"id": "q1", "citation_pages_correct": [page == 23] if flag else None}],
            "responses": [{"id": "q1", "must_abstain": False, "cache": cache,
                           "response": {"answer": answer, "answered_from_context": flag,
                                        "citations": cite}}]}


def test_identical_runs_have_no_differences() -> None:
    run = _run("same", True, 23)
    assert compare_runs.differences(run, run) == []
    assert "None: every answer" in compare_runs.render(run, run, ("a", "b"))


def test_differences_name_what_changed() -> None:
    first, second = _run("makeup week", True, 22), _run("makeup week.", True, 23, cache="HIT")
    (item,) = compare_runs.differences(first, second)
    assert item["aspects"] == ["answer text", "citations", "citation page correctness"]
    assert item["cache"] == ("MISS", "HIT")


def test_flag_change_and_metric_delta_are_rendered() -> None:
    first, second = _run("x", True, 23), _run("x", False, 23, p50=45.0)
    assert "answered_from_context" in compare_runs.differences(first, second)[0]["aspects"]
    text = compare_runs.render(first, second, ("a", "b"))
    assert "| latency_p50_s | 40.0 | 45.0 | +5 |" in text
