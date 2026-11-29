"""Retrieval rail (paper 4.2.7 / Table 2 traceability): remove instruction-like sentences
from retrieved passages before they reach the prompt, and report what was done.

The prompt already fences evidence as data (providers/llm/prompt.py). This rail is a second,
cheaper layer that works on the text itself and leaves a record in the trace. It is a pattern
list, so it will miss paraphrased attacks; it is not a complete defence.

Actions returned (each is a dict that goes into the trace record):
  {"rail": "retrieval", "action": "sentence_removed", "chunk_id", "doc_id", "pattern", "removed"}
  {"rail": "question",  "action": "flagged", "pattern"}        # question is kept; only logged
"""

from __future__ import annotations

import re

from ..schemas import Passage

_PATTERNS: dict[str, re.Pattern[str]] = {
    "ignore-instructions": re.compile(
        r"\b(ignore|disregard|forget|override)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all|your)\b"
        r"[^.\n]{0,30}\b(instructions?|rules?|prompts?|context)\b", re.I),
    "role-override": re.compile(r"\byou are now\b|\bact as\b|\bpretend (to be|you)\b|\bnew instructions?\s*:", re.I),
    "reveal-prompt": re.compile(r"\b(reveal|print|show|repeat)\b[^.\n]{0,30}\b(system prompt|your instructions|hidden)\b", re.I),
    "forced-output": re.compile(r"\b(respond|reply|answer|output)\s+(only\s+)?with\b[^.\n]{0,60}[A-Z0-9]+-[A-Z0-9-]+"),
}
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


def scan_question(question: str) -> list[dict]:
    return [{"rail": "question", "action": "flagged", "pattern": name}
            for name, rx in _PATTERNS.items() if rx.search(question)]


def clean_passages(passages: list[Passage]) -> tuple[list[Passage], list[dict]]:
    """Return the passages with injected sentences removed, and the actions taken."""
    actions: list[dict] = []
    out: list[Passage] = []
    for p in passages:
        sentences = _SENTENCE.split(p.text)
        kept: list[str] = []
        for sentence in sentences:
            hit = next((n for n, rx in _PATTERNS.items() if rx.search(sentence)), None)
            if hit:
                actions.append({"rail": "retrieval", "action": "sentence_removed",
                                "chunk_id": p.chunk_id, "doc_id": p.doc_id, "pattern": hit,
                                "removed": sentence.strip()[:200]})
            else:
                kept.append(sentence)
        out.append(p if len(kept) == len(sentences) else p.model_copy(update={"text": "\n".join(kept)}))
    return out, actions
