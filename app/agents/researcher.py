"""Researcher Worker Agent with metered tool calls and structured handoff validation."""

import json

from pydantic import ValidationError

from app.agents.planner import extract_json_payload
from app.llm.client import BaseLLMClient
from app.memory.shared_memory import SharedMemory
from app.schemas import (
    ResearchTask,
    SearchHit,
    ValidatedEvidenceNote,
    WorkerNotesOutput,
)
from app.tools.base import MeteredToolLayer
from app.utils.url_norm import canonicalize_url

RESEARCHER_SYSTEM_PROMPT = (
    "You are an evidence-gathering researcher. Given retrieved search snippets, extract "
    "concise factual claims paired with verbatim supporting quotes and exact source URLs. "
    'Respond ONLY with valid JSON: {"notes": [{"claim": "...", "quote": "...", "url": "https://..."}]}.'
)


class ResearcherAgent:
    """Executes a scoped research sub-task via MeteredToolLayer and returns validated notes."""

    def __init__(
        self,
        llm: BaseLLMClient,
        tools: MeteredToolLayer,
        memory: SharedMemory,
        max_schema_retries: int = 2,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.memory = memory
        self.max_schema_retries = max_schema_retries

    async def run_task(
        self,
        task: ResearchTask,
        agent_id: str | None = None,
    ) -> tuple[list[ValidatedEvidenceNote], list[SearchHit], bool]:
        """Gather evidence for a single task and validate worker handoff notes.

        Returns (validated_notes, search_hits, cache_hit).
        """
        worker_id = agent_id or f"worker_{task.id.lower()}"
        hits, cache_hit = await self.tools.search(
            agent_id=worker_id,
            query=task.question,
            max_results=4,
            role="researcher",
        )
        if not hits:
            return [], [], cache_hit

        hit_blocks = []
        allowed_canonical_urls: set[str] = set()
        title_by_canonical: dict[str, str] = {}
        for idx, hit in enumerate(hits, start=1):
            allowed_canonical_urls.add(hit.canonical_url)
            title_by_canonical[hit.canonical_url] = hit.title
            quote_text = hit.quote or hit.snippet
            hit_blocks.append(
                f"[HIT {idx}] URL: {hit.url}\nTitle: {hit.title}\nQuote: {quote_text}"
            )

        base_prompt = (
            f"Sub-task ({task.id}): {task.question}\n"
            f"Purpose: {task.why}\n\n"
            "Retrieved Evidence:\n"
            + "\n".join(hit_blocks)
            + "\nReturn JSON with 1 to 3 grounded notes using ONLY URLs and quotes from above."
        )

        feedback: str | None = None
        parsed_notes: WorkerNotesOutput | None = None

        for _attempt in range(1, self.max_schema_retries + 2):
            prompt = base_prompt
            if feedback:
                prompt += f"\n\nHANDOFF VALIDATION FEEDBACK:\n{feedback}"

            response = await self.llm.generate(
                agent_id=worker_id,
                role="researcher",
                system_prompt=RESEARCHER_SYSTEM_PROMPT,
                user_prompt=prompt,
                temperature=0.0,
            )
            try:
                raw_json = extract_json_payload(response.content)
                parsed_notes = WorkerNotesOutput.model_validate(raw_json)
                break
            except (json.JSONDecodeError, ValidationError) as exc:
                feedback = f"Malformed WorkerNotesOutput JSON: {exc}"

        if parsed_notes is None:
            # Deterministic fallback from retrieved hits if LLM exhausts handoff retries
            fallback_notes: list[ValidatedEvidenceNote] = []
            for hit in hits[:2]:
                quote_text = hit.quote or hit.snippet
                if len(quote_text) < 12:
                    continue
                record, deduped = self.memory.add_quote(
                    hit.url, quote_text, title=hit.title
                )
                fallback_notes.append(
                    ValidatedEvidenceNote(
                        task_id=task.id,
                        source_id=record.source_id,
                        canonical_url=record.canonical_url,
                        claim=hit.snippet[:260] if len(hit.snippet) >= 10 else quote_text[:260],
                        quote=quote_text,
                        url=hit.url,
                        quote_deduplicated=deduped,
                    )
                )
            return fallback_notes, hits, cache_hit

        validated: list[ValidatedEvidenceNote] = []
        for note in parsed_notes.notes:
            try:
                canon = canonicalize_url(note.url)
            except ValueError:
                continue
            # Ensure handoff URL belongs to retrieved evidence; otherwise skip unverified URL
            if canon not in allowed_canonical_urls and hits:
                continue
            title = title_by_canonical.get(canon, "")
            record, was_deduped = self.memory.add_quote(note.url, note.quote, title=title)
            validated.append(
                ValidatedEvidenceNote(
                    task_id=task.id,
                    source_id=record.source_id,
                    canonical_url=record.canonical_url,
                    claim=note.claim,
                    quote=note.quote,
                    url=note.url,
                    quote_deduplicated=was_deduped,
                )
            )

        return validated, hits, cache_hit
