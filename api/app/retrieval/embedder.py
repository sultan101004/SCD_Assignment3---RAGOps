"""Query embedding with the pinned model (EMBED_MODEL), through Ollama.

The indexer embeds documents with the same model and the matching document prefix
(indexer/pipeline/embed.py). Two models' vectors are not comparable, and the failure is
silent, so the model name is checked against the index at startup and on every /readyz
(app/services/readiness.py).
"""

from __future__ import annotations

from collections import OrderedDict

import httpx

from ..config import Settings


def query_prefix(model: str) -> str:
    return "search_query: " if "nomic" in model else ""


class OllamaEmbedder:
    def __init__(self, settings: Settings, cache_size: int | None = None) -> None:
        self.model = settings.embed_model
        self.url = f"{settings.ollama_url.rstrip('/')}/api/embed"
        self.client = httpx.Client(timeout=settings.query_embed_timeout_s)
        self.prefix = (query_prefix(self.model) if settings.query_embed_prefix is None
                       else settings.query_embed_prefix)
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_size = settings.query_embed_cache_size if cache_size is None else cache_size

    def embed_query(self, text: str) -> list[float]:
        """One vector for one question. Memoised: the cache and the retriever both need
        the same vector for the same request."""
        if text in self._cache:
            self._cache.move_to_end(text)
            return self._cache[text]
        r = self.client.post(self.url, json={"model": self.model,
                                             "input": [self.prefix + text]})
        r.raise_for_status()
        vector = [float(x) for x in r.json()["embeddings"][0]]
        self._cache[text] = vector
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return vector

    def version(self) -> str | None:
        """The model's digest as Ollama reports it (best effort, fetched once)."""
        if not hasattr(self, "_version"):
            self._version: str | None = None
            try:
                tags = self.client.get(self.url.rsplit("/api/", 1)[0] + "/api/tags", timeout=3).json()
                for item in tags.get("models", []):
                    if item.get("name", "").split(":")[0] == self.model.split(":")[0]:
                        self._version = str(item.get("digest", ""))[:12] or None
            except Exception:
                self._version = None
        return self._version
