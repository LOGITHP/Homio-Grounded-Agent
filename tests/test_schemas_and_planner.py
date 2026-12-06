"""Unit tests for Planner Schema Gate, question deduplication, and task limits."""

import json

import pytest
from pydantic import ValidationError

from app.agents.planner import PlannerAgent, PlannerSchemaError
from app.llm.client import BaseLLMClient, LLMResponse
from app.schemas import ResearchTask


class SequenceMockLLM(BaseLLMClient):
    """Returns a scripted sequence of raw responses to test schema retries."""

    def __init__(self, outputs: list[str]) -> None:
        self.outputs = list(outputs)
        self.prompts_seen: list[str] = []

    async def generate(
        self,
        agent_id: str,
        role: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> LLMResponse:
        self.prompts_seen.append(user_prompt)
        content = self.outputs.pop(0)
        return LLMResponse(content=content, prompt_tokens=50, completion_tokens=40)


def test_research_task_schema_validation() -> None:
    task = ResearchTask(
        id="T1",
        question="  How does EU AI Act Article 53 regulate GPAI models?  ",
        why="  Establish baseline transparency obligations. ",
    )
    assert task.question == "How does EU AI Act Article 53 regulate GPAI models?"
    assert task.why == "Establish baseline transparency obligations."

    with pytest.raises(ValidationError):
        ResearchTask(id="bad id!", question="Valid length question?", why="Valid why clause.")

    with pytest.raises(ValidationError):
        ResearchTask(id="T2", question="short", why="Valid why clause.")


@pytest.mark.asyncio
async def test_planner_retries_with_targeted_schema_feedback() -> None:
    malformed_json = '{"tasks": [{"id": "T1", "question": "Too short"}]}'
    valid_json = json.dumps(
        {
            "tasks": [
                {
                    "id": "T1",
                    "question": "What transparency duties does Article 53 impose on GPAI providers?",
                    "why": "Identify core documentation and copyright requirements.",
                },
                {
                    "id": "T2",
                    "question": "What compute threshold defines systemic risk GPAI models?",
                    "why": "Establish the 10^25 FLOPs trigger and safety duties.",
                },
            ]
        }
    )
    llm = SequenceMockLLM([malformed_json, valid_json])
    planner = PlannerAgent(llm=llm, min_tasks=2, max_tasks=4, max_retries=2)

    result = await planner.plan("How does the EU AI Act regulate GPAI?")
    assert result.attempts_used == 2
    assert result.retries_used == 1
    assert len(result.tasks) == 2
    assert "SCHEMA FEEDBACK FROM PREVIOUS ATTEMPT" in llm.prompts_seen[1]
    assert "why" in llm.prompts_seen[1]


@pytest.mark.asyncio
async def test_planner_deduplicates_questions_and_enforces_max_tasks() -> None:
    payload = json.dumps(
        {
            "tasks": [
                {
                    "id": "T1",
                    "question": "How does Kubernetes HPA stabilization window prevent replica thrashing?",
                    "why": "Check default scale-down cooldown behavior.",
                },
                {
                    "id": "T2",
                    "question": "How does Kubernetes HPA stabilization window prevent replica flapping?",
                    "why": "Near-duplicate question that should be deduplicated.",
                },
                {
                    "id": "T3",
                    "question": "How does the HPA tolerance band filter small metric fluctuations?",
                    "why": "Verify the 10% deadband rule.",
                },
                {
                    "id": "T4",
                    "question": "How do readiness probes interact with HPA CPU initialization?",
                    "why": "Protect against cold-start skew.",
                },
                {
                    "id": "T5",
                    "question": "What metrics APIs support custom scaling targets in Kubernetes?",
                    "why": "Exceeds max_tasks=3 so should be truncated.",
                },
            ]
        }
    )
    llm = SequenceMockLLM([payload])
    planner = PlannerAgent(llm=llm, min_tasks=2, max_tasks=3, dedup_threshold=0.60)

    result = await planner.plan("Explain Kubernetes HPA stability controls")
    assert result.deduplicated_count == 1
    assert result.truncated_count == 1
    assert [t.id for t in result.tasks] == ["T1", "T3", "T4"]


@pytest.mark.asyncio
async def test_planner_raises_when_retries_exhausted() -> None:
    llm = SequenceMockLLM(["not json", "still {bad json"])
    planner = PlannerAgent(llm=llm, max_retries=1)

    with pytest.raises(PlannerSchemaError):
        await planner.plan("Explain Kubernetes HPA")
