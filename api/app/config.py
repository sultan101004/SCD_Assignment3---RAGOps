"""Runtime configuration, read once from environment variables.

On the cluster these variables come from your ConfigMap and Secret (section 4.1).
Nothing here is baked into the image, so one image runs in every environment.
Add your own keys (relevance floor, cache settings, ...) the same way.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from math import isfinite


DEFAULT_CORPUS = "FAST-NUCES"
DEFAULT_CONTACT = "the Academic Office"
PROMPT_VARIANTS = ("baseline", "claim-check", "claim-source-check")


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass(frozen=True)
class Settings:
    # Which implementations to load. "stub" needs no cluster, no model, no network.
    retriever: str = "stub"          # RETRIEVER: stub | chroma
    llm_provider: str = "stub"       # LLM_PROVIDER: stub | ollama-host | ollama-incluster | hosted

    # The embedding pin (section 4.4). The indexer reads the same ConfigMap key.
    embed_model: str = "nomic-embed-text"

    # Vector store
    chroma_host: str = "chroma"
    chroma_port: int = 8000
    collection: str = "rahbar"

    # Retrieval and generation
    top_k: int = 5
    temperature: float = 0.2
    llm_model: str = "llama3.2:3b"
    prompt_variant: str = "baseline"
    ollama_url: str = "http://host.minikube.internal:11434"
    hosted_base_url: str = ""        # e.g. an OpenAI-compatible endpoint
    llm_api_key: str = field(default="", repr=False)   # from the Secret; never log it
    llm_timeout_s: float = 90.0      # a hung model call must not hold a worker forever
    max_output_tokens: int = 700
    llm_seed: int | None = None
    eval_mode: bool = False
    llm_connect_timeout_s: float = 5.0
    llm_rate_limit_retries: int = 2
    llm_rate_limit_max_wait_s: float = 30.0
    reasoning_effort: str = ""       # hosted reasoning models only (low | medium | high)
    corpus_label: str = DEFAULT_CORPUS
    corpus_contact: str = DEFAULT_CONTACT

    # Grounding (3.4): a passage below this cosine similarity is not evidence.
    relevance_floor: float = 0.70
    index_info_ttl_s: float = 15.0
    exact_term_limit: int = 3
    query_embed_timeout_s: float = 30.0
    query_embed_cache_size: int = 256
    query_embed_prefix: str | None = None

    # Semantic cache (3.3). Empty REDIS_URL disables the cache (unit tests, local dev).
    redis_url: str = ""
    cache_threshold: float = 0.93
    cache_ttl_s: int = 86400
    cache_max_entries: int = 500

    # Traces (Part D): one JSON line per query on stdout and, if TRACE_DIR is set, in a file
    trace_dir: str = ""
    trace_enabled: bool = True

    log_level: str = "INFO"

    def __post_init__(self) -> None:
        if self.prompt_variant not in PROMPT_VARIANTS:
            raise ValueError(f"PROMPT_VARIANT must be one of {', '.join(PROMPT_VARIANTS)}")
        if self.llm_seed is not None and self.llm_seed < 0:
            raise ValueError("LLM_SEED must be non-negative")
        for name, value in (
            ("LLM_CONNECT_TIMEOUT_S", self.llm_connect_timeout_s),
            ("QUERY_EMBED_TIMEOUT_S", self.query_embed_timeout_s),
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be greater than 0")
        for name, value in (
            ("LLM_RATE_LIMIT_RETRIES", self.llm_rate_limit_retries),
            ("LLM_RATE_LIMIT_MAX_WAIT_S", self.llm_rate_limit_max_wait_s),
            ("INDEX_INFO_TTL_S", self.index_info_ttl_s),
            ("EXACT_TERM_LIMIT", self.exact_term_limit),
            ("QUERY_EMBED_CACHE_SIZE", self.query_embed_cache_size),
        ):
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be non-negative")


def get_settings() -> Settings:
    seed = os.environ.get("LLM_SEED")
    return Settings(
        retriever=os.environ.get("RETRIEVER", "stub"),
        llm_provider=os.environ.get("LLM_PROVIDER", "stub"),
        embed_model=os.environ.get("EMBED_MODEL", "nomic-embed-text"),
        chroma_host=os.environ.get("CHROMA_HOST", "chroma"),
        chroma_port=_int("CHROMA_PORT", 8000),
        collection=os.environ.get("CHROMA_COLLECTION", "rahbar"),
        top_k=_int("TOP_K", 5),
        temperature=_float("TEMPERATURE", 0.2),
        llm_model=os.environ.get("LLM_MODEL", "llama3.2:3b"),
        prompt_variant=os.environ.get("PROMPT_VARIANT", "baseline"),
        ollama_url=os.environ.get("OLLAMA_URL", "http://host.minikube.internal:11434"),
        hosted_base_url=os.environ.get("HOSTED_BASE_URL", ""),
        llm_api_key=os.environ.get("LLM_API_KEY", ""),
        llm_timeout_s=_float("LLM_TIMEOUT_S", 90.0),
        max_output_tokens=_int("MAX_OUTPUT_TOKENS", 700),
        llm_seed=int(seed) if seed else None,
        eval_mode=os.environ.get("EVAL_MODE", "").lower() in {"1", "true"},
        llm_connect_timeout_s=_float("LLM_CONNECT_TIMEOUT_S", 5.0),
        llm_rate_limit_retries=_int("LLM_RATE_LIMIT_RETRIES", 2),
        llm_rate_limit_max_wait_s=_float("LLM_RATE_LIMIT_MAX_WAIT_S", 30.0),
        reasoning_effort=os.environ.get("LLM_REASONING_EFFORT", ""),
        corpus_label=os.environ.get("CORPUS_LABEL", DEFAULT_CORPUS),
        corpus_contact=os.environ.get("CORPUS_CONTACT", DEFAULT_CONTACT),
        relevance_floor=_float("RELEVANCE_FLOOR", 0.70),
        index_info_ttl_s=_float("INDEX_INFO_TTL_S", 15.0),
        exact_term_limit=_int("EXACT_TERM_LIMIT", 3),
        query_embed_timeout_s=_float("QUERY_EMBED_TIMEOUT_S", 30.0),
        query_embed_cache_size=_int("QUERY_EMBED_CACHE_SIZE", 256),
        query_embed_prefix=os.environ.get("EMBED_QUERY_PREFIX"),
        redis_url=os.environ.get("REDIS_URL", ""),
        cache_threshold=_float("CACHE_THRESHOLD", 0.93),
        cache_ttl_s=_int("CACHE_TTL_S", 86400),
        cache_max_entries=_int("CACHE_MAX_ENTRIES", 500),
        trace_dir=os.environ.get("TRACE_DIR", ""),
        trace_enabled=os.environ.get("TRACE_ENABLED", "true").lower() not in {"0", "false"},
        log_level=os.environ.get("LOG_LEVEL", "INFO"),
    )
