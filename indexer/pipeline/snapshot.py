"""A receipt hashes corpus files, declared metadata, and indexing settings."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from .config import IndexerSettings

CorpusEntry = tuple[str, dict[str, object], str | None]


def file_sha256(path: Path) -> str:
    with path.open("rb") as document:
        return hashlib.file_digest(document, "sha256").hexdigest()


def document_signature(file: str, digest: str, doc_id: str, version: str, superseded: bool) -> str:
    payload = json.dumps([file, digest, doc_id, version, superseded], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def capture_corpus(
    root: Path, inputs: Sequence[tuple[Path, Mapping[str, object]]],
) -> list[CorpusEntry]:
    entries = []
    for path, metadata in inputs:
        try:
            digest = file_sha256(path)
        except FileNotFoundError:
            digest = None
        entries.append((str(path.relative_to(root)), dict(metadata), digest))
    return entries


def signature(entries: list[CorpusEntry], settings: IndexerSettings,
              restored: Mapping[str, str] | None = None) -> str:
    config = asdict(settings)
    for name in ("corpus_dir", "collection", "chroma_host", "chroma_port", "write_batch_size",
                 "embedding_batch_size", "embedding_attempts", "embedding_timeout_s"):
        del config[name]
    # Collections from before format 2 lack per-document fingerprints.
    snapshot = {"format": 2, "inputs": entries, "configuration": config}
    if restored:
        snapshot["restored_versions"] = dict(restored)
    payload = json.dumps(snapshot,
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()
