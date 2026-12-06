"""Planner Agent with Pydantic Schema Gate, question deduplication, and targeted retry feedback."""

import json
import re
from typing import Any

from pydantic import ValidationError

from app.llm.client import BaseLLMClient
from app.schemas import (
    PlannerAttemptLog,
    PlannerGateResult,
    PlanOutput,
    ResearchTask,
)
from app.utils.text_similarity import question_similarity

PLANNER_SYSTEM_PROMPT = (
    "You are a research planner. Decompose the user's technical or policy question "
    "into scoped, non-overlapping sub-tasks. Respond ONLY with valid JSON matching: "
    '{"tasks": [{"id": "T1", "question": "...", "why": "..."}]}.'
)


def extract_json_payload(raw_text: str) -> Any:
    """Extract JSON object from raw LLM output, tolerating markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        brace_start = cleaned.find("{")
        brace_end = cleaned.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            cleaned = cleaned[brace_start : brace_end + 1]
    return json.loads(cleaned)


def deduplicate_tasks(
    tasks: list[ResearchTask], similarity_threshold: float = 0.65
) -> tuple[list[ResearchTask], list[str]]:
    """Remove duplicate or near-duplicate research sub-questions while preserving order."""
    kept: list[ResearchTask] = []
    removed: list[str] = []
    seen_ids: set[str] = set()

    for task in tasks:
        if task.id in seen_ids:
            removed.append(f"{task.id}: duplicate task id")
            continue

        duplicate_of: str | None = None
        for prev in kept:
            if task.question.lower() == prev.question.lower():
                duplicate_of = prev.id
                break
            if question_similarity(task.question, prev.question) >= similarity_threshold:
                duplicate_of = prev.id
                break

        if duplicate_of is not None:
            removed.append(f"{task.id} overlaps with {duplicate_of}: {task.question}")
            continue

        seen_ids.add(task.id)
        kept.append(task)

    return kept, removed


class PlannerSchemaError(RuntimeError):
    """Raised when planner fails Schema Gate after exhausting retries."""


class PlannerAgent:
    """Generates and schema-gates scoped research sub-tasks."""

    def __init__(
        self,
        llm: BaseLLMClient,
        min_tasks: int = 2,
        max_tasks: int = 4,
        max_retries: int = 3,
        dedup_threshold: float = 0.65,
    ) -> None:
        self.llm = llm
        self.min_tasks = min_tasks
        self.max_tasks = max_tasks
        self.max_retries = max_retries
        self.dedup_threshold = dedup_threshold

    async def plan(self, question: str, agent_id: str = "planner") -> PlannerGateResult:
        """Run Planner with Schema Gate retry loop and question deduplication."""
        attempt_logs: list[PlannerAttemptLog] = []
        feedback: str | None = None
        total_attempts = self.max_retries + 1

        for attempt in range(1, total_attempts + 1):
            user_prompt = (
                f"Research Question: {question}\n"
                f"Produce between {self.min_tasks} and {self.max_tasks} distinct sub-tasks."
            )
            if feedback:
                user_prompt += f"\n\nSCHEMA FEEDBACK FROM PREVIOUS ATTEMPT (fix all issues):\n{feedback}"

            response = await self.llm.generate(
                agent_id=agent_id,
                role="planner",
                system_prompt=PLANNER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.1,
            )

            errors: list[str] = []
            removed_dups: list[str] = []

            try:
                parsed = extract_json_payload(response.content)
                plan_obj = PlanOutput.model_validate(parsed)
                deduped, removed_dups = deduplicate_tasks(
                    plan_obj.tasks, similarity_threshold=self.dedup_threshold
                )

                if len(deduped) < self.min_tasks:
                    errors.append(
                        f"After deduplication only {len(deduped)} unique tasks remain; "
                        f"at least {self.min_tasks} distinct tasks are required."
                    )

                if not errors:
                    truncated_count = max(0, len(deduped) - self.max_tasks)
                    final_tasks = deduped[: self.max_tasks]
                    attempt_logs.append(
                        PlannerAttemptLog(
                            attempt=attempt,
                            valid=True,
                            removed_duplicates=removed_dups,
                        )
                    )
                    return PlannerGateResult(
                        tasks=final_tasks,
                        attempts_used=attempt,
                        retries_used=attempt - 1,
                        deduplicated_count=len(removed_dups),
                        truncated_count=truncated_count,
                        attempt_logs=attempt_logs,
                    )
            except json.JSONDecodeError as exc:
                errors.append(f"Invalid JSON syntax: {exc.msg} (line {exc.lineno}, col {exc.colno})")
            except ValidationError as exc:
                for err in exc.errors():
                    loc = ".".join(str(part) for part in err.get("loc", []))
                    errors.append(f"Field '{loc}': {err.get('msg')}")

            feedback = "; ".join(errors)
            attempt_logs.append(
                PlannerAttemptLog(
                    attempt=attempt,
                    valid=False,
                    errors=errors,
                    removed_duplicates=removed_dups,
                    feedback_sent=feedback,
                )
            )

        raise PlannerSchemaError(
            f"Planner failed schema validation after {total_attempts} attempts: {feedback}"
        )
