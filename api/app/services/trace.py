"""One JSON trace record per query (paper 3.2.3, 5.1, Table 2).

The record goes to stdout (so `kubectl logs` shows it) and, when TRACE_DIR is set, is appended
to a file on a volume (so scripts/trace_summary.py can read the log later). Each pod writes its
own file, so three replicas never interleave lines.

Nothing here changes the answer: a failure to write a trace is logged and swallowed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import socket
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import Settings
from ..providers.llm.prompt import build_messages
from ..schemas import AskResponse, Passage

log = logging.getLogger("rahbar.trace")
_LOCK = threading.Lock()


def prompt_hash(messages: list[dict[str, str]]) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Trace:
    """Collects the facts of one query. Call emit() once, with the final response."""

    def __init__(self, question: str, settings: Settings, request_id: str) -> None:
        self.t0 = time.perf_counter()
        self.settings = settings
        self.rec: dict[str, Any] = {
            "trace_id": uuid.uuid4().hex, "request_id": request_id,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "user_query": question, "rewritten_query": None,
            "collection": settings.collection, "filters": None, "retrieved": [],
            "reranker": "none", "reranked_order": [], "evidence_ids": [], "prompt": None,
            "guardrails": [], "latency_ms": {}, "cache": "off", "decision": None,
        }

    def stage(self, name: str, seconds: float) -> None:
        self.rec["latency_ms"][name] = round(seconds * 1000, 1)

    def guardrails(self, actions: list[dict]) -> None:
        self.rec["guardrails"].extend(actions)

    def index(self, retriever: Any) -> None:
        """Collection and embedding version, best effort (a trace must not break a query)."""
        try:
            info = retriever.index_info()
            embedder = getattr(retriever, "embedder", None)
            self.rec["index_id"] = info.index_id
            self.rec["embedding"] = {
                "model": self.settings.embed_model,
                "model_digest": embedder.version() if embedder else None,
                "dimension": info.dimension, "index_embed_model": info.embed_model,
                "query_prefix": getattr(embedder, "prefix", None)}
        except Exception as exc:
            self.rec["embedding"] = {"model": self.settings.embed_model, "error": type(exc).__name__}
        filters_for = getattr(retriever, "filters_for", None)
        if filters_for:
            try:
                self.rec["filters"] = filters_for(self.rec["user_query"])
            except Exception:
                pass

    def retrieved(self, passages: list[Passage]) -> None:
        self.rec["retrieved"] = [
            {"chunk_id": p.chunk_id, "doc_id": p.doc_id or None, "source": p.source,
             "section": p.section, "page": p.page, "doc_version": p.doc_version,
             "superseded": p.superseded, "score": p.score, "lexical": p.lexical} for p in passages]
        self.rec["reranked_order"] = [p.chunk_id for p in passages]

    def prompt(self, question: str, evidence: list[Passage]) -> None:
        messages = build_messages(question, evidence, self.settings.corpus_label,
                                  prompt_variant=self.settings.prompt_variant)
        self.rec["evidence_ids"] = [p.chunk_id for p in evidence]
        self.rec["prompt"] = {"sha256": prompt_hash(messages), "messages": messages}

    def emit(self, response: AskResponse, provider_name: str, *, decision: str, cache: str) -> dict:
        s = self.settings
        self.rec.update(
            decision=decision, cache=cache,
            model={"provider": provider_name, "name": s.llm_model, "temperature": s.temperature,
                   "seed": s.llm_seed, "max_output_tokens": s.max_output_tokens,
                   "prompt_variant": s.prompt_variant, "top_k": s.top_k,
                   "relevance_floor": s.relevance_floor},
            response={"answer": response.answer, "confidence": response.confidence,
                      "answered_from_context": response.answered_from_context},
            citations=[c.model_dump() for c in response.citations])
        self.rec["latency_ms"]["total"] = round((time.perf_counter() - self.t0) * 1000, 1)
        write(self.rec, s)
        return self.rec


def write(record: dict, settings: Settings) -> None:
    if not settings.trace_enabled:
        return
    line = json.dumps(record, ensure_ascii=False, default=str)
    try:
        with _LOCK:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()
            if settings.trace_dir:
                folder = Path(settings.trace_dir)
                folder.mkdir(parents=True, exist_ok=True)
                name = f"traces-{os.environ.get('HOSTNAME') or socket.gethostname()}.jsonl"
                with open(folder / name, "a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
    except OSError as exc:
        log.warning("trace write failed", extra={"error": str(exc)})
