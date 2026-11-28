"""Check extracted documents before they reach the chunker."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from math import hypot
from pathlib import Path

from .config import IndexerSettings
from .models import Document
from .snapshot import signature


@dataclass(frozen=True)
class Check:
    passed: bool
    reason: str


def check_quality(document: Document | None, extraction_error: str | None,
                  max_damaged_fraction: float) -> Check:
    if document is None:
        return Check(False, f"Extraction failed: {extraction_error}")

    text = "\n".join(page.text for page in document.pages)
    characters = [character for character in text if not character.isspace()]
    if not any(character.isalnum() for character in characters):
        return Check(False, "No extracted text containing letters or numbers")

    damaged = sum(character == "\ufffd" or not character.isprintable()
                  for character in characters)
    if damaged / len(characters) > max_damaged_fraction:
        return Check(False, f"Suspected garbled text: {damaged}/{len(characters)} "
                            "non-whitespace characters are replacement or control characters "
                            f"(maximum {max_damaged_fraction:.1%})")
    return Check(True, "Text contains letters or numbers and passes the character check")


def check_completeness(document: Document | None, metadata: Mapping[str, object]) -> Check:
    problems = []
    for name in ("source", "title", "version"):
        value = metadata.get(name)
        if not isinstance(value, str) or value.strip().lower() in {"", "unknown"}:
            problems.append(f"missing {name}")

    expected_pages = metadata.get("page_count")
    if isinstance(expected_pages, str) and expected_pages.isascii() and expected_pages.isdecimal():
        expected_pages = int(expected_pages)
    if type(expected_pages) is not int or expected_pages < 1:
        problems.append("missing or invalid expected page count")
    elif document is None:
        problems.append(f"expected {expected_pages} pages, extraction yielded no page count")
    elif len(document.pages) != expected_pages:
        problems.append(f"expected {expected_pages} pages, found {len(document.pages)}")

    if problems:
        return Check(False, "; ".join(problems))
    return Check(True, f"Required metadata present and all {expected_pages} pages extracted")


def check_exact_uniqueness(digest: str | None, original: str | None) -> Check:
    if digest is None:
        return Check(False, "Could not read the file to calculate its SHA-256 hash")
    if original is not None:
        return Check(False, f"Exact duplicate of {original} (matching SHA-256)")
    return Check(True, "No accepted document in this run has the same SHA-256")


def version_key(version: str) -> tuple[int, ...]:
    """Compare component numbers in a version or ISO-style date."""
    if not re.fullmatch(r"[0-9]+(?:[.-][0-9]+)*", version):
        return ()
    return tuple(int(part) for part in re.split(r"[.-]", version))


def document_sample(document: Document, max_chars: int) -> str:
    """Use text from across long documents while keeping embedding input bounded."""
    text = "\n\n".join(page.text for page in document.pages if page.text)
    if len(text) <= max_chars:
        return text
    if max_chars < 8:
        return text[:max_chars]
    edge = (max_chars - 4) * 3 // 8
    middle_size = max_chars - 4 - 2 * edge
    middle_start = (len(text) - middle_size) // 2
    return "\n\n".join((text[:edge], text[middle_start:middle_start + middle_size], text[-edge:]))


def normalize_vector(vector: list[float]) -> tuple[float, ...]:
    length = hypot(*vector)
    if not 0 < length < float("inf"):
        raise ValueError("Document embedding must have a finite, non-zero length")
    return tuple(component / length for component in vector)


def sample_vectors(samples: dict[str, str], settings: IndexerSettings,
                   state: Path) -> dict[str, tuple[float, ...]]:
    """Reuse verification vectors only when the model and sampling settings still match."""
    from .embed import embed

    if len(samples) < 2:
        return {}
    path = state / f"verification-vectors-{signature([], settings)}.json"
    try:
        previous = json.loads(path.read_text(encoding="utf-8"))
        vectors = {digest: tuple(previous[digest]) for digest in samples if digest in previous}
    except (OSError, ValueError, TypeError):
        previous = {}
        vectors = {}
    missing = {digest: text for digest, text in samples.items() if digest not in vectors}
    if missing:
        vectors.update((digest, normalize_vector(vector)) for digest, vector in
                       zip(missing, embed(list(missing.values()), settings), strict=True))
    if missing or set(previous) != set(samples):
        state.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=state,
                                         delete=False) as temporary:
            try:
                json.dump(vectors, temporary, separators=(",", ":"))
                temporary.close()
                os.replace(temporary.name, path)
            finally:
                Path(temporary.name).unlink(missing_ok=True)
    return vectors
