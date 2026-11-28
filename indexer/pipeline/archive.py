"""Restore a verified archived edition with an explicit active-version selection."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .snapshot import file_sha256


@dataclass(frozen=True)
class ArchivedEdition:
    doc_id: str
    version: str
    file: str
    sha256: str
    report: str
    archive: Path


def selections(state: Path) -> dict[str, str]:
    path = state / "restored-versions.json"
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(result, dict) or any(not isinstance(value, str) for value in result.values()):
        raise ValueError(f"Invalid restored-version state: {path}")
    return result


def save_selections(state: Path, selected: dict[str, str]) -> None:
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=state,
                                     delete=False) as temporary:
        try:
            json.dump(selected, temporary, indent=2)
            temporary.close()
            os.replace(temporary.name, state / "restored-versions.json")
        finally:
            Path(temporary.name).unlink(missing_ok=True)


def find_edition(state: Path, doc_id: str, version: str) -> ArchivedEdition:
    archive = (state / "archive").resolve()
    for report in sorted((state / "verification").glob("*/report.json"), reverse=True):
        data = json.loads(report.read_text(encoding="utf-8"))
        if data.get("reused_verification_run"):
            continue
        for row in data["documents"]:
            if (row["status"], row["doc_id"], row["version"]) != ("archived", doc_id, version):
                continue
            relative = Path(row["file"])
            source = (archive / report.parent.name / relative).resolve()
            if relative.is_absolute() or ".." in relative.parts or not source.is_relative_to(archive):
                raise ValueError(f"Invalid archive path for {doc_id} version {version}")
            if not source.is_file():
                continue
            if file_sha256(source) != row["sha256"]:
                raise ValueError(f"Archive checksum failed for {doc_id} version {version}")
            return ArchivedEdition(doc_id, version, str(relative), row["sha256"],
                                   report.parent.name, source)
    raise ValueError(f"No archived file for {doc_id} version {version}")


def restore_file(edition: ArchivedEdition, corpus: Path) -> bool:
    """Copy verified bytes back to the inbox without overwriting an existing file."""
    target = corpus / edition.file
    if not target.resolve().is_relative_to(corpus) or target.is_symlink():
        raise ValueError(f"Invalid restore destination: {target}")
    if target.exists():
        if file_sha256(target) != edition.sha256:
            raise ValueError(f"Restore would overwrite a different file: {target}")
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
        copy = Path(temporary.name)
        try:
            with edition.archive.open("rb") as source:
                shutil.copyfileobj(source, temporary)
            temporary.close()
            if file_sha256(copy) != edition.sha256:
                raise ValueError(f"Archive changed during restore: {edition.file}")
            os.link(copy, target)
        finally:
            copy.unlink(missing_ok=True)
    return True
