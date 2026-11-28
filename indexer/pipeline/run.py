"""The indexer Job's entry point. It runs once and exits (section 4.2).

    python -m pipeline.run --dummy    # week 1: three fake chunks, no model needed
    python -m pipeline.run            # the real pipeline: extract, clean, chunk, embed, store

Exit code 0 means the index was written; anything else fails the Job, and
Kubernetes retries it up to the Job's backoffLimit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import IndexerSettings, get_settings
from .models import Chunk, Document
from .verify import (
    Check,
    check_completeness,
    check_exact_uniqueness,
    check_quality,
    document_sample,
    normalize_vector,
    version_key,
)


@dataclass
class Candidate:
    path: Path
    doc_id: str
    version: str
    revision: tuple[int, ...]
    digest: str | None
    document: Document | None
    quality: Check
    completeness: Check


def log(msg: str, **fields: object) -> None:
    print(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                      "logger": "rahbar.indexer", "msg": msg, **fields}), flush=True)


def _front_matter(path: Path) -> dict[str, str]:
    """Read `key: value` lines between leading '---' markers (used by eval/fixtures)."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    meta: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            break
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta


def discover(corpus_dir: str) -> list[tuple[Path, Mapping[str, object]]]:
    """List each input file and its declared metadata.

    corpus/fetch.py writes _index.json next to the files it downloads; use it when
    present. Otherwise read Markdown front matter (the CI fixtures work this way).
    """
    root = Path(corpus_dir).resolve()
    index = root / "_index.json"
    if index.exists():
        entries = json.loads(index.read_text(encoding="utf-8"))
        inputs: list[tuple[Path, Mapping[str, object]]] = []
        seen: set[Path] = set()
        for entry in entries:
            relative = Path(entry["file"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Invalid corpus path: {relative}")
            path = root / relative
            resolved = path.resolve()
            if not resolved.is_relative_to(root) or resolved in seen:
                raise ValueError(f"Invalid or repeated corpus path: {entry['file']}")
            seen.add(resolved)
            inputs.append((path, {
                **entry,
                "source": entry.get("source", entry.get("url")),
                "title": entry.get("title", entry.get("name")),
            }))
        return inputs
    found: list[tuple[Path, Mapping[str, object]]] = []
    for path in sorted(root.glob("*")):
        if path.suffix.lower() not in {".pdf", ".md", ".html", ".txt"}:
            continue
        if path.name.lower().startswith("readme") or not path.is_file():
            continue
        if not path.resolve().is_relative_to(root):
            continue
        meta = _front_matter(path) if path.suffix.lower() == ".md" else {}
        found.append((path, meta))
    return found


def scan_candidate(path: Path, metadata: Mapping[str, object], settings: IndexerSettings) -> Candidate:
    from .clean import clean
    from .extract import ExtractionUnavailable, extract

    version = "unknown"
    for key in ("doc_version", "version", "date"):
        declared = metadata.get(key)
        if isinstance(declared, str) and declared.strip().lower() not in {"", "unknown"}:
            version = declared.strip()
            break
    declared_id = metadata.get("doc_id")
    doc_id = declared_id.strip() if isinstance(declared_id, str) else ""
    superseded = str(metadata.get("superseded", False)).lower() == "true"
    document = None
    extraction_error = None
    digest = None
    try:
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        document = extract(str(path), version, superseded, settings)
    except (ExtractionUnavailable, ImportError):
        raise
    except Exception as exc:
        extraction_error = f"{type(exc).__name__}: {exc}"
    quality = check_quality(document, extraction_error, settings.max_damaged_fraction)
    completeness = check_completeness(document, {**metadata, "version": version})
    return Candidate(path, doc_id, version, version_key(version), digest,
                     clean(document, settings.repeated_line_fraction) if document is not None
                     else None, quality, completeness)


def verify_inputs(settings: IndexerSettings) -> list[Document]:
    from .embed import embed

    threshold = settings.near_duplicate_threshold
    inputs = discover(settings.corpus_dir)
    corpus = Path(settings.corpus_dir).resolve()
    groups: dict[tuple[str, str], list[Candidate]] = {}
    samples: dict[str, str] = {}
    for path, metadata in inputs:
        candidate = scan_candidate(path, metadata, settings)
        family = ("id", candidate.doc_id) if candidate.doc_id else ("path", str(path))
        groups.setdefault(family, []).append(candidate)
        if (candidate.quality.passed and candidate.completeness.passed
                and (candidate.revision or not candidate.doc_id)
                and candidate.digest is not None and candidate.document is not None):
            samples.setdefault(candidate.digest,
                               document_sample(candidate.document, settings.document_sample_chars))

    vectors = {}
    if len(samples) > 1:
        vectors = {digest: normalize_vector(vector) for digest, vector in
                   zip(samples, embed(list(samples.values()), settings), strict=True)}

    state = Path(os.environ.get("INGEST_STATE_DIR", str(corpus / "_ingestion")))
    report_dir = state / "verification"
    report_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run = Path(tempfile.mkdtemp(prefix=f"{timestamp}-", dir=report_dir))
    rows = []
    verified = []
    originals_by_hash: dict[str, str] = {}
    active_by_id: dict[str, Candidate] = {}
    candidates = (candidate for group in groups.values()
                  for candidate in sorted(group, key=lambda item: item.revision, reverse=True))
    for candidate in candidates:
        path = candidate.path
        digest = candidate.digest
        relative_path = path.relative_to(corpus)
        active = active_by_id.get(candidate.doc_id)
        archive = (active is not None and bool(candidate.revision)
                   and candidate.revision < active.revision)
        recency = Check(True, "No newer accepted version")
        if candidate.doc_id and not candidate.revision:
            recency = Check(False, "Use a numeric version or ISO-style date for a named document")
        elif archive and active is not None:
            recency = Check(True, f"Superseded by {active.version}; archive this version")
        elif active is not None and active.digest != digest:
            recency = Check(False, f"Different contents for the same document version {candidate.version}")

        original = originals_by_hash.get(digest) if digest is not None else None
        uniqueness = check_exact_uniqueness(digest, original)
        similarity = None
        if archive and active is not None:
            uniqueness = Check(True, f"Older version of {candidate.doc_id}; retained in the archive")
        elif uniqueness.passed and digest is not None and digest in vectors and originals_by_hash:
            vector = vectors[digest]
            similarity, closest = max(
                (sum(a * b for a, b in zip(vector, vectors[previous], strict=True)), name)
                for previous, name in originals_by_hash.items()
            )
            if similarity >= threshold:
                uniqueness = Check(False, f"Near duplicate of {closest} "
                                         f"(cosine {similarity:.4f}, threshold {threshold:.4f})")

        checks = {"quality": asdict(candidate.quality), "completeness": asdict(candidate.completeness),
                  "uniqueness": asdict(uniqueness), "recency": asdict(recency)}
        row = {"file": str(relative_path), "sha256": digest, "checks": checks,
               "doc_id": candidate.doc_id or str(relative_path), "version": candidate.version,
               "near_duplicate_score": similarity}
        passed = all(check.passed for check in (candidate.quality, candidate.completeness,
                                               uniqueness, recency))
        if passed and not archive and candidate.document is not None and digest is not None:
            verified.append(candidate.document)
            originals_by_hash[digest] = str(relative_path)
            if candidate.doc_id:
                active_by_id[candidate.doc_id] = candidate
            row["status"] = "accepted"
        elif path.is_file():
            folder = "archive" if passed and archive else "quarantine"
            destination = state / folder / run.name / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            path.rename(destination)
            if folder == "archive":
                row.update(status="archived", archive_path=str(destination))
            else:
                row.update(status="quarantined", quarantine_path=str(destination))
        else:
            row["status"] = "unavailable"
        rows.append(row)
        log("document verification", **row)

    report = run / "report.json"
    report.write_text(json.dumps({"run_id": run.name, "near_duplicate_threshold": threshold,
                                  "max_damaged_text_fraction": settings.max_damaged_fraction,
                                  "document_sample_chars": settings.document_sample_chars,
                                  "documents": rows}, indent=2) + "\n",
                      encoding="utf-8")
    log("verification report", path=str(report), accepted=len(verified),
        archived=sum(row["status"] == "archived" for row in rows),
        quarantined=sum(row["status"] == "quarantined" for row in rows),
        unavailable=sum(row["status"] == "unavailable" for row in rows))
    return verified


def run_pipeline(settings: IndexerSettings) -> int:
    from .chunk import chunk, fixed_chunks
    from .embed import embed
    from .store import store

    documents = verify_inputs(settings)
    if not documents:
        raise SystemExit(f"no documents passed verification in {settings.corpus_dir}")
    all_chunks: list[Chunk] = []
    original_words = 0
    for doc in documents:
        original_words += sum(len(p.text.split()) for p in doc.pages)
        splitter = fixed_chunks if settings.chunk_strategy == "fixed" else chunk
        pieces = splitter(doc, settings.chunk_size, settings.chunk_overlap)
        log("chunked", source=doc.source, chunks=len(pieces), doc_version=doc.doc_version,
            superseded=doc.superseded, ocr_pages=sum(1 for p in doc.pages if p.ocr))
        all_chunks.extend(pieces)
    stored_words = sum(len(c.text.split()) for c in all_chunks)
    log("chunking summary", chunks=len(all_chunks), strategy=settings.chunk_strategy,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap, original_words=original_words,
        stored_words=stored_words,
        amplification=round(stored_words / max(1, original_words), 3))
    vectors = embed([c.text for c in all_chunks], settings)
    return store(all_chunks, vectors, settings)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the RAHBAR index, then exit.")
    parser.add_argument("--dummy", action="store_true", help="write three fake chunks")
    args = parser.parse_args()
    settings = get_settings()
    log("indexer starting", dummy=args.dummy, embed_model=settings.embed_model,
        collection=settings.collection, chroma=f"{settings.chroma_host}:{settings.chroma_port}",
        pod=os.environ.get("HOSTNAME", "-"))
    started = time.perf_counter()
    try:
        if args.dummy:
            from .dummy import write_dummy_index
            from .store import get_client

            count = write_dummy_index(settings, get_client(settings))
        else:
            count = run_pipeline(settings)
    except NotImplementedError as exc:
        log("indexer stage not implemented yet", error=str(exc))
        return 2
    log("indexer finished", chunks=count, seconds=round(time.perf_counter() - started, 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
