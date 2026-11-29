"""POST /api/ask. The Ingress sends /api/* here unchanged, so the prefix stays."""

from __future__ import annotations

import json

from fastapi import APIRouter, Request, Response

from ..schemas import AskRequest, AskResponse
from ..services.answer import run

router = APIRouter(prefix="/api")


@router.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, request: Request, response: Response) -> AskResponse:
    state = request.app.state
    settings = state.settings
    outcome = run(body.question, state.retriever, state.provider, settings,
                  None if settings.eval_mode else state.cache)
    response.headers["X-Trace-ID"] = outcome.trace_id
    response.headers["X-Cache"] = "HIT" if outcome.cached else "MISS"
    if settings.eval_mode:
        response.headers["X-RAHBAR-Decision"] = outcome.decision
        response.headers["X-RAHBAR-Evidence"] = json.dumps(outcome.evidence_ids, separators=(",", ":"))
        response.headers["X-RAHBAR-Collection"] = settings.collection
        response.headers["X-RAHBAR-Model"] = settings.llm_model
        response.headers["X-RAHBAR-Prompt"] = settings.prompt_variant
        if state.provider.name == "ollama" and settings.llm_seed is not None:
            response.headers["X-RAHBAR-Seed"] = str(settings.llm_seed)
    return outcome.response
