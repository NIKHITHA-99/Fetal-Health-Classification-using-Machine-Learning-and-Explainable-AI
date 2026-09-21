"""Case-grounded explanation assistant backed by a local Ollama server (CB1).

Everything stays on the machine: no external API, no key, no data leaving the
host. If Ollama is not running the endpoint returns HTTP 200 with
`ollama_available: false` so the rest of the page keeps working.
"""

import logging
import os
import time

import httpx
from fastapi import APIRouter

from chat_prompt import build_system_prompt
from schemas import ChatRequest, ChatResponse, features_to_row

router = APIRouter(tags=["chat"])

# Default is the local Ollama server. Inside a container "localhost" is the
# container itself, so docker-compose overrides OLLAMA_HOST with
# host.docker.internal to reach Ollama running on the host machine.
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
OLLAMA_URL = f"{OLLAMA_HOST}/api/chat"
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
TIMEOUT_S = 120.0

UNAVAILABLE_MSG = (
    "The local assistant (Ollama) isn't running. Start it with `ollama serve` "
    "to enable explanations. Everything else on this page keeps working."
)

log = logging.getLogger("uvicorn")


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    """Explain the current case's model output in plain language.

    The case context is echoed from the frontend rather than recomputed, so the
    assistant can only describe what the user is already looking at.
    """
    row = features_to_row(payload.features)
    system = build_system_prompt(row, payload.case)

    messages = [{"role": "system", "content": system}]
    messages += [{"role": m.role, "content": m.content} for m in payload.messages]

    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=TIMEOUT_S) as client:
            r = client.post(
                OLLAMA_URL,
                json={
                    "model": OLLAMA_MODEL,
                    "messages": messages,
                    "stream": False,
                    # Low temperature: this is an explanation task over fixed
                    # numbers, not a creative one.
                    "options": {"temperature": 0.2},
                },
            )
            r.raise_for_status()
            body = r.json()
        reply = (body.get("message") or {}).get("content", "").strip()
        elapsed = (time.perf_counter() - t0) * 1000.0
        if not reply:
            return ChatResponse(
                reply="The local assistant returned an empty response. Try asking again.",
                ollama_available=True, model=OLLAMA_MODEL, elapsed_ms=round(elapsed, 1),
            )
        return ChatResponse(
            reply=reply, ollama_available=True, model=OLLAMA_MODEL,
            elapsed_ms=round(elapsed, 1),
        )

    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout) as exc:
        # Ollama down or too slow: a normal, expected state -- not a 500.
        log.warning("Ollama unreachable at %s: %s", OLLAMA_URL, exc)
        return ChatResponse(
            reply=UNAVAILABLE_MSG, ollama_available=False, model=OLLAMA_MODEL,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )
    except httpx.HTTPStatusError as exc:
        log.warning("Ollama returned %s: %s", exc.response.status_code, exc)
        detail = (
            f"The local assistant returned HTTP {exc.response.status_code}. "
            f"Check that the model `{OLLAMA_MODEL}` is pulled: "
            f"`ollama pull {OLLAMA_MODEL}`."
        )
        return ChatResponse(
            reply=detail, ollama_available=False, model=OLLAMA_MODEL,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )
