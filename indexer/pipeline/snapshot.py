"""A receipt hashes corpus files, declared metadata, and indexing settings."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from .config import IndexerSettings

CorpusEntry = tuple[str, dict[str, object], str | None]


def capture_corpus(
    root: Path, inputs: Sequence[tuple[Path, Mapping[str, object]]],
) -> list[CorpusEntry]:
    entries = []
    for path, metadata in inputs:
        try:
            with path.open("rb") as document:
                digest = hashlib.file_digest(document, "sha256").hexdigest()
        except FileNotFoundError:
            digest = None
        entries.append((str(path.relative_to(root)), dict(metadata), digest))
    return entries


def signature(entries: list[CorpusEntry], settings: IndexerSettings) -> str:
    config = asdict(settings)
    for name in ("corpus_dir", "collection", "chroma_host", "chroma_port", "write_batch_size",
                 "embedding_batch_size", "embedding_attempts", "embedding_timeout_s"):
        del config[name]
    payload = json.dumps({"format": 1, "inputs": entries, "configuration": config},
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()
