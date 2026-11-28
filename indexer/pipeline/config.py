"""Indexer configuration, from the same ConfigMap the API reads (section 4.1)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class IndexerSettings:
    embed_model: str        # EMBED_MODEL: must equal the API's value (section 4.4)
    chroma_host: str
    chroma_port: int
    collection: str
    corpus_dir: str         # where the documents and _index.json sit inside the Job's pod
    chunk_size: int
    chunk_overlap: int
    chunk_strategy: str     # structure (shipped) | fixed (Stage B failure demo only)
    ollama_url: str
    near_duplicate_threshold: float = 0.97
    max_damaged_fraction: float = 0.02
    document_sample_chars: int = 4000
    embedding_batch_size: int = 32
    embedding_timeout_s: float = 300.0
    embedding_attempts: int = 3
    embedding_prefix: str | None = None
    write_batch_size: int = 128
    min_pdf_text_chars: int = 40
    ocr_dpi: int = 200
    ocr_language: str = "eng"
    repeated_line_fraction: float = 0.4

    def __post_init__(self) -> None:
        for name, value in (
            ("DOCUMENT_SAMPLE_CHARS", self.document_sample_chars),
            ("INDEX_EMBED_BATCH_SIZE", self.embedding_batch_size),
            ("INDEX_EMBED_TIMEOUT_S", self.embedding_timeout_s),
            ("INDEX_EMBED_ATTEMPTS", self.embedding_attempts),
            ("CHROMA_WRITE_BATCH_SIZE", self.write_batch_size),
            ("MIN_PDF_TEXT_CHARS", self.min_pdf_text_chars),
            ("OCR_DPI", self.ocr_dpi),
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be greater than 0")
        if not 0 < self.near_duplicate_threshold <= 1:
            raise ValueError("NEAR_DUPLICATE_THRESHOLD must be greater than 0 and at most 1")
        if not 0 <= self.max_damaged_fraction <= 1:
            raise ValueError("MAX_DAMAGED_TEXT_FRACTION must be between 0 and 1")
        if not 0 < self.repeated_line_fraction <= 1:
            raise ValueError("REPEATED_LINE_FRACTION must be greater than 0 and at most 1")


def get_settings() -> IndexerSettings:
    return IndexerSettings(
        embed_model=os.environ.get("EMBED_MODEL", "nomic-embed-text"),
        chroma_host=os.environ.get("CHROMA_HOST", "chroma"),
        chroma_port=int(os.environ.get("CHROMA_PORT", 8000)),
        collection=os.environ.get("CHROMA_COLLECTION", "rahbar"),
        corpus_dir=os.environ.get("CORPUS_DIR", "/corpus"),
        chunk_size=int(os.environ.get("CHUNK_SIZE", 300)),
        chunk_overlap=int(os.environ.get("CHUNK_OVERLAP", 40)),
        chunk_strategy=os.environ.get("CHUNK_STRATEGY", "structure"),
        ollama_url=os.environ.get("OLLAMA_URL", "http://host.minikube.internal:11434"),
        near_duplicate_threshold=float(os.environ.get("NEAR_DUPLICATE_THRESHOLD", "0.97")),
        max_damaged_fraction=float(os.environ.get("MAX_DAMAGED_TEXT_FRACTION", "0.02")),
        document_sample_chars=int(os.environ.get("DOCUMENT_SAMPLE_CHARS", "4000")),
        embedding_batch_size=int(os.environ.get("INDEX_EMBED_BATCH_SIZE", "32")),
        embedding_timeout_s=float(os.environ.get("INDEX_EMBED_TIMEOUT_S", "300")),
        embedding_attempts=int(os.environ.get("INDEX_EMBED_ATTEMPTS", "3")),
        embedding_prefix=os.environ.get("EMBED_DOCUMENT_PREFIX"),
        write_batch_size=int(os.environ.get("CHROMA_WRITE_BATCH_SIZE", "128")),
        min_pdf_text_chars=int(os.environ.get("MIN_PDF_TEXT_CHARS", "40")),
        ocr_dpi=int(os.environ.get("OCR_DPI", "200")),
        ocr_language=os.environ.get("OCR_LANGUAGE", "eng"),
        repeated_line_fraction=float(os.environ.get("REPEATED_LINE_FRACTION", "0.4")),
    )
