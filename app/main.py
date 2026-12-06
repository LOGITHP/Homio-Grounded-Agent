"""FastAPI backend serving the multi-agent research API, SSE stream, and observability UI."""

import asyncio
import json
from collections.abc import AsyncIterable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.fixtures.demo_topics import DEMO_TOPICS
from app.memory.budget import BudgetExceededError
from app.orchestrator import PipelineOrchestrator
from app.schemas import PipelineResult, RunRequest, TraceEvent

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Multi-agent research pipeline with schema-gated planning, metered/cached tools, and sentence-level grounding verification.",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """Serve the single-page observability UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health_check() -> dict[str, str]:
    """Health check endpoint for container and Render liveness probes."""
    return {"status": "ok", "mode": settings.app_mode}


@app.get("/api/config")
def get_ui_config() -> dict[str, Any]:
    """Return sample topics, default thresholds, and non-secret provider presets."""
    return {
        "default_mode": settings.app_mode,
        "demo_topics": DEMO_TOPICS,
        "defaults": {
            "max_tasks": settings.max_plan_tasks,
            "strict_blocking": settings.strict_block_on_ungrounded,
            "enable_revision": settings.enable_auditor_revision,
            "lexical_threshold": settings.lexical_overlap_threshold,
            "semantic_threshold": settings.semantic_overlap_threshold,
            "llm_base_url": settings.llm_base_url,
            "llm_model": settings.llm_model,
        },
        "budgets": {
            "max_calls_per_agent": settings.max_calls_per_agent,
            "max_calls_per_run": settings.max_calls_per_run,
            "max_tokens_per_agent": settings.max_tokens_per_agent,
            "max_tokens_per_run": settings.max_tokens_per_run,
        },
        "provider_presets": [
            {
                "id": "ollama",
                "label": "Ollama (Local)",
                "base_url": "http://localhost:11434/v1",
                "model": "llama3.2",
            },
            {
                "id": "groq",
                "label": "Groq (Free Tier)",
                "base_url": "https://api.groq.com/openai/v1",
                "model": "llama-3.3-70b-versatile",
            },
            {
                "id": "openrouter",
                "label": "OpenRouter (Free Tier)",
                "base_url": "https://openrouter.ai/api/v1",
                "model": "meta-llama/llama-3.3-70b-instruct:free",
            },
        ],
    }


@app.post("/api/run")
async def run_pipeline(request: RunRequest) -> PipelineResult:
    """Execute the full multi-agent pipeline synchronously and return the audited result."""
    orchestrator = PipelineOrchestrator(settings=settings)
    try:
        return await orchestrator.run(request)
    except BudgetExceededError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {exc}") from exc


def _sse_frame(event_name: str, payload: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"


@app.post("/api/run/stream")
async def stream_pipeline(request: RunRequest) -> StreamingResponse:
    """Stream real-time execution states, metrics, and final audit report via SSE."""
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
    orchestrator = PipelineOrchestrator(settings=settings)

    async def on_event(evt: TraceEvent, snapshot: dict[str, Any]) -> None:
        await queue.put(
            ("progress", {"event": evt.model_dump(), "snapshot": snapshot})
        )

    async def worker() -> None:
        try:
            result = await orchestrator.run(request, on_event=on_event)
            await queue.put(("complete", {"result": result.model_dump()}))
        except Exception as exc:
            await queue.put(("error", {"detail": str(exc)}))
        finally:
            await queue.put(None)

    async def event_generator() -> AsyncIterable[str]:
        task = asyncio.create_task(worker())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                event_name, payload = item
                yield _sse_frame(event_name, payload)
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
