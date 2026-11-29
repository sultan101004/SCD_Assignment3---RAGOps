#!/usr/bin/env python3
"""Faithfulness of RAHBAR's answers: is every claim in an answer supported by the passages?

    judge  ask a local model whether each answer is supported by the passages it was given
    sheet  write a sample of the judged answers for a person to label by hand
    agree  compare the person's labels with the judge's: agreement and Cohen's kappa

    python eval/faithfulness.py judge --run eval/results/part-b-e2e-<UTC>.json \
        --model llama3.2:3b --ollama-url http://localhost:11434 --floor 0.70 --seed 42
    python eval/faithfulness.py sheet --run <e2e file> --judged <faithfulness file> --count 8 --seed 42
    python eval/faithfulness.py agree --judged <faithfulness file> --labels <labels file>

The judge is the same small model that writes the answers, so it is a weak, correlated check.
That is why `agree` exists: a person labels a sample and the agreement is reported next to the
judge's rate. The judge never sees the passages below the relevance floor, matching what the
API treats as evidence. Passage text is read from Chroma by the chunk ids the API returned.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import httpx

HERE = Path(__file__).resolve().parent

PROMPT = """You check whether an answer is supported by the passages it was written from.

Passages:
{passages}

Question: {question}

Answer: {answer}

Decide whether EVERY factual claim in the answer (numbers, dates, conditions, names) is stated
in the passages above. A claim that is not in the passages, or that contradicts them, makes the
answer unsupported. Reply with JSON only:
{{"supported": true or false, "unsupported_claims": ["short quote of each unsupported claim"]}}"""


def passages_for(row: dict, floor: float, texts: dict[str, str]) -> list[dict]:
    """The retrieved passages at or above the floor, with their text, in rank order."""
    out = []
    for ref in row["response"].get("retrieved") or []:
        if ref.get("score", 0) < floor:
            continue
        text = texts.get(ref["chunk_id"])
        if text:
            out.append({"chunk_id": ref["chunk_id"], "source": ref.get("source"),
                        "page": ref.get("page"), "text": text})
    return out


def build_prompt(question: str, answer: str, passages: list[dict]) -> str:
    block = "\n\n".join(f"[{n}] ({p['source']}, page {p['page']})\n{p['text']}"
                        for n, p in enumerate(passages, start=1))
    return PROMPT.format(passages=block, question=question, answer=answer)


def parse_verdict(raw: str) -> dict:
    """Parse the judge's JSON reply; raise ValueError if it is not usable."""
    data = json.loads(raw)
    if not isinstance(data, dict) or type(data.get("supported")) is not bool:
        raise ValueError("reply has no boolean 'supported'")
    claims = data.get("unsupported_claims") or []
    return {"supported": data["supported"],
            "unsupported_claims": [str(c) for c in claims] if isinstance(claims, list) else []}


def ollama_judge(model: str, url: str, seed: int, timeout: float) -> Callable[[str], str]:
    def call(prompt: str) -> str:
        response = httpx.post(
            f"{url.rstrip('/')}/api/chat", timeout=timeout,
            json={"model": model, "stream": False, "format": "json",
                  "messages": [{"role": "user", "content": prompt}],
                  "options": {"temperature": 0, "seed": seed}})
        response.raise_for_status()
        return response.json()["message"]["content"]
    return call


def chroma_texts(ids: list[str]) -> dict[str, str]:
    """Chunk text by id from the collection the API uses (same variables as api/app/config.py)."""
    import chromadb

    client = chromadb.HttpClient(host=os.environ.get("CHROMA_HOST", "localhost"),
                                 port=int(os.environ.get("CHROMA_PORT", "8000")))
    collection = client.get_collection(os.environ.get("CHROMA_COLLECTION", "rahbar"))
    found = collection.get(ids=ids)
    return dict(zip(found["ids"], found["documents"], strict=True))


def judge_run(run: dict, judge: Callable[[str], str], texts: dict[str, str], floor: float) -> dict:
    """Judge every answer that claims to come from the context."""
    judged = []
    for row in run["responses"]:
        response = row["response"]
        if not response.get("answered_from_context"):
            continue
        passages = passages_for(row, floor, texts)
        item = {"id": row["id"], "question": row.get("question"),
                "answer": response.get("answer"), "chunk_ids": [p["chunk_id"] for p in passages]}
        if not passages:
            item.update(error="no passage text at or above the floor", supported=None)
        else:
            try:
                item.update(parse_verdict(judge(build_prompt(
                    row.get("question") or "", response.get("answer") or "", passages))))
            except (ValueError, KeyError, httpx.HTTPError) as exc:
                item.update(error=f"{type(exc).__name__}: {exc}", supported=None)
        judged.append(item)
    ok = [j for j in judged if j["supported"] is not None]
    return {"judged": judged, "answers_judged": len(ok),
            "judge_errors": len(judged) - len(ok),
            "supported": sum(j["supported"] for j in ok),
            "faithfulness_rate": round(sum(j["supported"] for j in ok) / len(ok), 4) if ok else None}


def make_sheet(run: dict, judged: dict, texts: dict[str, str], count: int, seed: int) -> list[dict]:
    """A seeded sample of judged answers, without the judge's verdict, for hand labelling."""
    usable = [j for j in judged["judged"] if j["supported"] is not None]
    sample = random.Random(seed).sample(usable, min(count, len(usable)))
    rows = []
    for item in sorted(sample, key=lambda j: j["id"]):
        rows.append({"id": item["id"], "question": item["question"], "answer": item["answer"],
                     "passages": [{"chunk_id": c, "text": texts.get(c)} for c in item["chunk_ids"]],
                     "human_label": None, "labeller": None, "note": None})
    return rows


def agreement(judged: dict, labels: list[dict]) -> dict:
    """Percent agreement and Cohen's kappa between the judge and the person's labels."""
    verdict = {j["id"]: j["supported"] for j in judged["judged"] if j["supported"] is not None}
    pairs = []
    for row in labels:
        if row.get("human_label") not in ("supported", "unsupported") or not row.get("labeller"):
            raise ValueError(f"{row.get('id')}: set human_label to supported or unsupported "
                             "and fill in labeller")
        if row["id"] not in verdict:
            raise ValueError(f"{row['id']}: no judge verdict for this id")
        pairs.append((verdict[row["id"]], row["human_label"] == "supported"))
    if not pairs:
        raise ValueError("no labels")
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    judge_yes = sum(a for a, _ in pairs) / n
    human_yes = sum(b for _, b in pairs) / n
    expected = judge_yes * human_yes + (1 - judge_yes) * (1 - human_yes)
    kappa = None if expected == 1 else round((observed - expected) / (1 - expected), 4)
    return {"labelled": n, "agreement": round(observed, 4), "cohens_kappa": kappa,
            "disagreeing_ids": [r["id"] for r, (a, b) in zip(labels, pairs, strict=True) if a != b]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    j = sub.add_parser("judge")
    j.add_argument("--run", type=Path, required=True)
    j.add_argument("--model", default="llama3.2:3b")
    j.add_argument("--ollama-url", default="http://localhost:11434")
    j.add_argument("--floor", type=float, default=0.70)
    j.add_argument("--seed", type=int, default=42)
    j.add_argument("--timeout", type=float, default=300.0)
    j.add_argument("--out", type=Path)
    s = sub.add_parser("sheet")
    s.add_argument("--run", type=Path, required=True)
    s.add_argument("--judged", type=Path, required=True)
    s.add_argument("--count", type=int, default=8)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out", type=Path, default=HERE / "results" / "faithfulness-labels.jsonl")
    a = sub.add_parser("agree")
    a.add_argument("--judged", type=Path, required=True)
    a.add_argument("--labels", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "agree":
        judged = json.loads(args.judged.read_text(encoding="utf-8"))
        labels = [json.loads(line) for line in args.labels.read_text(encoding="utf-8").splitlines()
                  if line.strip()]
        try:
            print(json.dumps(agreement(judged, labels), indent=2))
        except ValueError as exc:
            print(f"cannot compute agreement: {exc}", file=sys.stderr)
            return 1
        return 0

    run = json.loads(args.run.read_text(encoding="utf-8"))
    if args.command == "judge":
        wanted = [r["chunk_id"] for row in run["responses"]
                  for r in row["response"].get("retrieved") or []]
        texts = chroma_texts(sorted(set(wanted)))
        report = judge_run(run, ollama_judge(args.model, args.ollama_url, args.seed, args.timeout),
                           texts, args.floor)
        now = datetime.now(timezone.utc)
        report.update(timestamp=now.isoformat(), run=args.run.name, model=args.model,
                      floor=args.floor, seed=args.seed,
                      collection=os.environ.get("CHROMA_COLLECTION", "rahbar"))
        out = args.out or HERE / "results" / f"part-b-faithfulness-{now:%Y%m%dT%H%M%SZ}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"judged {report['answers_judged']}, errors {report['judge_errors']}, "
              f"faithfulness {report['faithfulness_rate']}\nwritten to {out}")
        return 0

    judged = json.loads(args.judged.read_text(encoding="utf-8"))
    ids = sorted({c for item in judged["judged"] for c in item["chunk_ids"]})
    rows = make_sheet(run, judged, chroma_texts(ids), args.count, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                        encoding="utf-8")
    print(f"{len(rows)} answers to label written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
