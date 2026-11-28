"""Run the three Part B checks twice on the same inputs and compare the results."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run_check(script: str, arguments: list[str], path: Path, env: dict[str, str]) -> dict:
    subprocess.run([sys.executable, str(HERE / script), *arguments, "--out", str(path)],
                   check=True, env=env)
    return json.loads(path.read_text(encoding="utf-8"))


def summary(run: dict) -> dict:
    module, retrieval, answers = (run[key] for key in ("embedding", "retrieval", "answers"))
    return {
        "embedding": {
            **module["mean_cosine"],
            "mean_gap": module["mean_gap"],
            "milliseconds_per_chunk": module["timing"]["milliseconds_per_chunk"],
            "max_absolute_difference": module["determinism"]["max_absolute_difference"],
        },
        "retrieval_clean": retrieval["clean"]["metrics"],
        "retrieval_with_typos": retrieval["with_typos"]["metrics"],
        "answers": answers["metrics"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--golden", type=Path, default=HERE / "golden.jsonl")
    parser.add_argument("--pairs", type=Path, default=HERE / "embedding_pairs.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--human-labels", type=Path)
    parser.add_argument("--include-context", action="store_true",
                        help="include the exact passages for a local manual review")
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    if args.seed < 0 or args.top_k < 5:
        parser.error("use a non-negative seed and retrieve at least five passages")

    start = datetime.now(timezone.utc)
    result_dir = args.out_dir / ("part-b-suite-" + start.strftime("%Y%m%dT%H%M%S%fZ"))
    result_dir.mkdir(parents=True)
    seed = ["--seed", str(args.seed)]
    golden = ["--golden", str(args.golden)]
    gold_hash = hashlib.sha256(args.golden.read_bytes()).hexdigest()
    pair_hash = hashlib.sha256(args.pairs.read_bytes()).hexdigest()
    env = dict(os.environ, CHROMA_COLLECTION=args.collection, PYTHONHASHSEED=str(args.seed),
               QUERY_EMBED_CACHE_SIZE="0")
    answer_args = [*golden, *seed, "--api", args.api, "--judge-model", args.judge_model]
    if args.human_labels:
        answer_args.extend(["--human-labels", str(args.human_labels)])
    if args.include_context:
        answer_args.append("--include-context")

    runs = []
    index_id = None
    for number in (1, 2):
        print(f"Part B run {number}/2 · seed {args.seed} · results {result_dir}", flush=True)
        embedding = run_check("embedding_eval.py", [
            *seed, "--pairs", str(args.pairs), "--timing-collection", args.collection,
        ], result_dir / f"embedding-{number}.json", env)
        retrieval = run_check("retrieval_eval.py", [
            *golden, *seed, "--top-k", str(args.top_k),
        ], result_dir / f"retrieval-{number}.json", env)
        index_id = index_id or embedding["timing"]["index_id"]
        if (not index_id or embedding["timing"]["index_id"] != index_id
                or retrieval["index_id"] != index_id or embedding["pair_dataset_sha256"] != pair_hash):
            raise RuntimeError("Embedding inputs or the Chroma index changed during the suite")
        answers = run_check("answer_eval.py", answer_args, result_dir / f"answers-{number}.json", env)
        if (answers["index_id"] != index_id or answers["golden_sha256"] != gold_hash
                or hashlib.sha256(args.golden.read_bytes()).hexdigest() != gold_hash):
            raise RuntimeError("The golden set or Chroma index changed during the suite")
        runs.append(summary({"embedding": embedding, "retrieval": retrieval, "answers": answers}))

    changes: dict[str, dict[str, float | None]] = {}
    print(f"\n{'Metric':<44} {'Run 1':>12} {'Run 2':>12} {'Difference':>12}")
    for stage, first in runs[0].items():
        changes[stage] = {}
        for metric, value in first.items():
            second = runs[1][stage][metric]
            change = (round(second - value, 8)
                      if type(value) in (int, float) and type(second) in (int, float) else None)
            changes[stage][metric] = change
            print(f"{stage + '.' + metric:<44} {str(value):>12.12} {str(second):>12.12} "
                  f"{str(change):>12.12}")
    result = {
        "timestamp": start.isoformat(), "seed": args.seed, "top_k": args.top_k,
        "collection": args.collection, "index_id": index_id, "judge_model": args.judge_model,
        "golden_sha256": gold_hash, "pairs_sha256": pair_hash,
        "golden_audit": retrieval["golden_audit"], "runs": runs, "difference": changes,
    }
    output = result_dir / "summary.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
