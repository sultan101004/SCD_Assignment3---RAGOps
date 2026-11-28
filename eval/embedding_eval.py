"""Part B module check for the real embedding model used by the indexer."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "indexer"))

from pipeline.config import IndexerSettings, get_settings  # noqa: E402
from pipeline.embed import document_prefix, embed  # noqa: E402
from pipeline.store import current_collection, get_client  # noqa: E402

LABELS = ("paraphrase", "unrelated")


def load_pairs(path: Path) -> list[dict[str, str]]:
    rows = []
    seen: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or any(
                not isinstance(row.get(key), str) or not row[key].strip()
                for key in ("id", "label", "left", "right")
            ):
                raise ValueError("expected nonempty id, label, left, and right strings")
            if row["label"] not in LABELS or row["id"] in seen:
                raise ValueError("expected paraphrase/unrelated label and unique ID")
            if row["left"].strip() == row["right"].strip():
                raise ValueError("a pair must contain two different texts")
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
        seen.add(row["id"])
        rows.append(row)
    if any(sum(row["label"] == label for row in rows) < 15 for label in LABELS):
        raise ValueError(f"{path}: need at least 15 paraphrase and 15 unrelated pairs")
    return rows


def cosine(left: list[float], right: list[float]) -> float:
    scale = math.hypot(*left) * math.hypot(*right)
    if not 0 < scale < math.inf:
        raise ValueError("expected finite, nonzero embedding vectors")
    score = math.fsum(a * b for a, b in zip(left, right, strict=True)) / scale
    return max(-1.0, min(1.0, score))


def indexed_sample(settings: IndexerSettings, collection_name: str,
                   count: int, seed: int) -> tuple[list[tuple[str, str]], dict]:
    collection = current_collection(get_client(settings), collection_name)
    if collection is None or not collection.count():
        raise ValueError(f"No chunks in {collection_name}")
    metadata = collection.metadata or {}
    if metadata.get("embed_model") != settings.embed_model:
        raise ValueError(f"{collection_name} was built with a different embedding model")

    ids: list[str] = []
    while True:
        page = collection.get(include=[], offset=len(ids), limit=settings.write_batch_size)
        ids.extend(page["ids"])
        if len(page["ids"]) < settings.write_batch_size:
            break
    ordered_ids = sorted(set(ids))
    if not ordered_ids:
        raise ValueError(f"No readable chunk IDs in {collection_name}")
    sample_ids = random.Random(seed).sample(ordered_ids, min(count, len(ordered_ids)))
    text = collection.get(ids=sample_ids, include=["documents"])
    chunks = dict(zip(text["ids"], text["documents"], strict=True))
    if len(chunks) != len(sample_ids) or any(not words for words in chunks.values()):
        raise ValueError("Could not read the complete indexed timing sample")
    return [(chunk_id, chunks[chunk_id]) for chunk_id in sample_ids], {
        "source": "chroma_chunks", "collection": collection_name,
        "index_id": metadata.get("index_id"), "seed": seed,
    }


def evaluate(pairs: list[dict[str, str]], settings: IndexerSettings,
             sample: list[tuple[str, str]], timing_source: dict) -> dict:
    unique = list(dict.fromkeys(pair[key] for pair in pairs for key in ("left", "right")))
    vectors = dict(zip(unique, embed(unique, settings), strict=True))
    scores = [{"id": pair["id"], "label": pair["label"],
               "cosine": cosine(vectors[pair["left"]], vectors[pair["right"]])}
              for pair in pairs]
    groups = {label: [row["cosine"] for row in scores if row["label"] == label]
              for label in LABELS}
    averages = {label: statistics.fmean(values) for label, values in groups.items()}

    started = time.perf_counter()
    timed = embed([text for _, text in sample], settings)
    elapsed_ms = (time.perf_counter() - started) * 1000
    if len(timed) != len(sample):
        raise RuntimeError("Ollama returned a different number of vectors than timed chunks")

    sample_id, repeated = sample[0]
    # Separate requests use the production embedder and do not pass through the query cache.
    first, = embed([repeated], settings)
    second, = embed([repeated], settings)
    difference = max(abs(a - b) for a, b in zip(first, second, strict=True))
    prefix = (document_prefix(settings.embed_model) if settings.embedding_prefix is None
              else settings.embedding_prefix)
    return {
        "embedding_model": settings.embed_model,
        "document_prefix": prefix,
        "dimensions": len(first),
        "pair_counts": {label: len(values) for label, values in groups.items()},
        "mean_cosine": averages,
        "mean_gap": averages["paraphrase"] - averages["unrelated"],
        "pairs": scores,
        "timing": {**timing_source, "mode": "warm_wall_clock",
                   "sample_ids": [item[0] for item in sample], "chunk_count": len(sample),
                   "batch_size": settings.embedding_batch_size, "total_ms": elapsed_ms,
                   "milliseconds_per_chunk": elapsed_ms / len(sample)},
        "determinism": {"sample_id": sample_id, "separate_embedding_requests": 2,
                        "text_sha256": hashlib.sha256(repeated.encode()).hexdigest(),
                        "max_absolute_difference": difference},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=HERE / "embedding_pairs.jsonl")
    parser.add_argument("--timing-collection", help="measure indexed chunks from this collection")
    parser.add_argument("--timing-chunks", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.timing_chunks < 1:
        parser.error("--timing-chunks must be positive")
    try:
        settings = get_settings()
        pairs = load_pairs(args.pairs)
        if args.timing_collection:
            sample, timing_source = indexed_sample(settings, args.timing_collection,
                                                   args.timing_chunks, args.seed)
        else:
            texts: dict[str, str] = {}
            for row in pairs:
                for key in ("left", "right"):
                    texts.setdefault(row[key], f"{row['id']}-{key}")
            sample = [(sample_id, text) for text, sample_id in
                      list(texts.items())[:args.timing_chunks]]
            timing_source = {"source": "pair_texts"}
        result = evaluate(pairs, settings, sample, timing_source)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    now = datetime.now(timezone.utc)
    result.update(timestamp=now.isoformat(), pair_dataset=args.pairs.name,
                  pair_dataset_sha256=hashlib.sha256(args.pairs.read_bytes()).hexdigest())
    output = args.out or HERE / "results" / f"part-b-embedding-{now:%Y%m%dT%H%M%SZ}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for label in LABELS:
        print(f"{label:<12} {result['pair_counts'][label]} pairs · "
              f"mean cosine {result['mean_cosine'][label]:.4f}")
    print(f"Mean gap: {result['mean_gap']:.4f}")
    print(f"Warm embedding time: {result['timing']['milliseconds_per_chunk']:.2f} ms/chunk")
    print(f"Maximum repeated-vector difference: {result['determinism']['max_absolute_difference']:.8g}")
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
