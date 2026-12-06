"""Integration tests for deterministic pipeline scenarios and FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.orchestrator import PipelineOrchestrator
from app.schemas import RunRequest


@pytest.mark.asyncio
async def test_pipeline_clean_demo_approves_grounded_report() -> None:
    orch = PipelineOrchestrator()
    res = await orch.run(
        RunRequest(
            question="How does the EU AI Act regulate general-purpose AI models?",
            mode="demo",
            demo_scenario="clean",
        )
    )
    assert res.status == "approved"
    assert res.audit.passed is True
    assert res.audit.grounding_rate == 1.0
    assert len(res.sources) >= 2
    assert res.metrics.total_calls > 0
    assert res.metrics.total_tokens > 0


@pytest.mark.asyncio
async def test_pipeline_fault_recovery_demonstrates_schema_retry_and_revision() -> None:
    orch = PipelineOrchestrator()
    res = await orch.run(
        RunRequest(
            question="How does Kubernetes HorizontalPodAutoscaler prevent replica thrashing?",
            mode="demo",
            demo_scenario="fault_recovery",
        )
    )
    assert res.plan.retries_used == 1
    assert res.plan.deduplicated_count >= 1
    assert res.revision_attempted is True
    assert res.initial_audit is not None
    assert res.initial_audit.counts["uncited"] >= 1
    assert res.status == "approved"
    assert res.audit.passed is True


@pytest.mark.asyncio
async def test_pipeline_ungrounded_block_blocks_delivery() -> None:
    orch = PipelineOrchestrator()
    res = await orch.run(
        RunRequest(
            question="How does the EU AI Act regulate general-purpose AI models?",
            mode="demo",
            demo_scenario="ungrounded_block",
            strict_blocking=True,
        )
    )
    assert res.status == "blocked"
    assert res.audit.passed is False
    assert res.audit.counts["uncited"] >= 1
    assert res.audit.counts["unknown_id"] >= 1
    assert res.audit.counts["unsupported"] >= 1
    assert "Blocked by Grounding Auditor" in res.final_report


def test_fastapi_routes_and_sse_stream() -> None:
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "Homio Agent" in home.text

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    cfg = client.get("/api/config")
    assert cfg.status_code == 200
    assert len(cfg.json()["demo_topics"]) == 3

    run_resp = client.post(
        "/api/run",
        json={
            "question": "How do multi-agent RAG systems enforce citation grounding?",
            "mode": "demo",
            "demo_scenario": "clean",
        },
    )
    assert run_resp.status_code == 200
    data = run_resp.json()
    assert data["status"] == "approved"

    with client.stream(
        "POST",
        "/api/run/stream",
        json={
            "question": "How does the EU AI Act regulate general-purpose AI models?",
            "mode": "demo",
            "demo_scenario": "clean",
        },
    ) as stream_resp:
        assert stream_resp.status_code == 200
        body = "".join(chunk for chunk in stream_resp.iter_text())
        assert "event: progress" in body
        assert "event: complete" in body
