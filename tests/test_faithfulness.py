"""Unit tests for eval/faithfulness.py (no model, no Chroma)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("faithfulness", ROOT / "eval" / "faithfulness.py")
assert spec and spec.loader
faithfulness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(faithfulness)

TEXTS = {"c1": "Minimum CGPA is 2.00.", "c2": "Unrelated.", "c3": "Below floor."}


def _row(qid: str, answered: bool = True) -> dict:
    return {"id": qid, "question": f"question {qid}", "response": {
        "answer": f"answer {qid}", "answered_from_context": answered,
        "retrieved": [{"chunk_id": "c1", "source": "a.pdf", "page": 1, "score": 0.9},
                      {"chunk_id": "c3", "source": "a.pdf", "page": 2, "score": 0.5}]}}


def test_passages_below_the_floor_are_not_shown_to_the_judge() -> None:
    passages = faithfulness.passages_for(_row("q"), 0.70, TEXTS)
    assert [p["chunk_id"] for p in passages] == ["c1"]
    assert "Below floor" not in faithfulness.build_prompt("q", "a", passages)


def test_parse_verdict_accepts_json_and_rejects_the_rest() -> None:
    assert faithfulness.parse_verdict('{"supported": true}')["supported"] is True
    with pytest.raises(ValueError):
        faithfulness.parse_verdict('{"supported": "yes"}')
    with pytest.raises(ValueError):
        faithfulness.parse_verdict("not json")


def test_judge_run_skips_abstentions_and_counts_errors() -> None:
    replies = iter(['{"supported": true}', "garbage"])
    run = {"responses": [_row("q1"), _row("q2"), _row("q3", answered=False)]}
    report = faithfulness.judge_run(run, lambda prompt: next(replies), TEXTS, 0.70)
    assert report["answers_judged"] == 1 and report["judge_errors"] == 1
    assert report["faithfulness_rate"] == 1.0
    assert [j["id"] for j in report["judged"]] == ["q1", "q2"]


def test_sheet_is_seeded_and_leaves_the_human_fields_empty() -> None:
    judged = {"judged": [{"id": f"q{n}", "question": "?", "answer": "a", "chunk_ids": ["c1"],
                          "supported": True} for n in range(10)]}
    first = faithfulness.make_sheet({}, judged, TEXTS, 4, seed=42)
    again = faithfulness.make_sheet({}, judged, TEXTS, 4, seed=42)
    assert first == again and len(first) == 4
    assert all(r["human_label"] is None and r["labeller"] is None and "supported" not in r
               for r in first)


def test_agreement_and_kappa() -> None:
    judged = {"judged": [{"id": i, "supported": v} for i, v in
                         (("a", True), ("b", True), ("c", False), ("d", False))]}
    labels = [{"id": i, "human_label": v, "labeller": "R"} for i, v in
              (("a", "supported"), ("b", "unsupported"), ("c", "unsupported"), ("d", "unsupported"))]
    result = faithfulness.agreement(judged, labels)
    assert result["agreement"] == 0.75 and result["cohens_kappa"] == 0.5
    assert result["disagreeing_ids"] == ["b"]


def test_agreement_refuses_unlabelled_rows() -> None:
    judged = {"judged": [{"id": "a", "supported": True}]}
    with pytest.raises(ValueError, match="human_label"):
        faithfulness.agreement(judged, [{"id": "a", "human_label": None, "labeller": None}])


def test_sheet_file_round_trips(tmp_path: Path) -> None:
    rows = faithfulness.make_sheet({}, {"judged": [{"id": "a", "question": "?", "answer": "x",
                                                    "chunk_ids": ["c1"], "supported": False}]},
                                   TEXTS, 8, 1)
    path = tmp_path / "labels.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert json.loads(path.read_text())["passages"][0]["text"] == TEXTS["c1"]
