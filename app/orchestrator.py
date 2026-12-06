"""End-to-end multi-agent pipeline orchestrator with live trace event streaming."""

import time
import uuid
from collections.abc import Awaitable, Callable

from app.agents.auditor import GroundingAuditor
from app.agents.planner import PlannerAgent, PlannerSchemaError
from app.agents.researcher import ResearcherAgent
from app.agents.synthesizer import SynthesizerAgent
from app.config import Settings, get_settings
from app.llm.client import BaseLLMClient
from app.llm.demo_llm import DeterministicDemoLLMClient
from app.llm.openai_compat import OpenAICompatibleLLMClient
from app.memory.budget import BudgetExceededError, BudgetManager
from app.memory.cache import DeduplicatedResultCache
from app.memory.shared_memory import SharedMemory
from app.schemas import (
    AuditReport,
    PipelineResult,
    PlannerGateResult,
    RunMetrics,
    RunRequest,
    SearchHit,
    TaskExecutionState,
    TraceEvent,
    ValidatedEvidenceNote,
)
from app.tools.base import MeteredToolLayer

EventCallback = Callable[[TraceEvent, dict], Awaitable[None]]


class PipelineOrchestrator:
    """Coordinates Planner -> Researchers -> Synthesizer -> Grounding Auditor."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def _build_llm(
        self, request: RunRequest, budget: BudgetManager
    ) -> BaseLLMClient:
        if request.mode == "demo":
            return DeterministicDemoLLMClient(
                budget=budget,
                scenario=request.demo_scenario,
            )
        base_url = request.llm_base_url or self.settings.llm_base_url
        model = request.llm_model or self.settings.llm_model
        api_key = request.llm_api_key or self.settings.llm_api_key
        return OpenAICompatibleLLMClient(
            base_url=base_url,
            model=model,
            api_key=api_key,
            budget=budget,
            timeout_seconds=self.settings.llm_timeout_seconds,
        )

    async def run(
        self,
        request: RunRequest,
        on_event: EventCallback | None = None,
    ) -> PipelineResult:
        """Execute the full multi-agent pipeline and return complete audit + observability result."""
        started = time.perf_counter()
        run_id = uuid.uuid4().hex[:10]
        trace: list[TraceEvent] = []

        budget = BudgetManager(
            max_calls_per_agent=self.settings.max_calls_per_agent,
            max_calls_per_run=self.settings.max_calls_per_run,
            max_tokens_per_agent=self.settings.max_tokens_per_agent,
            max_tokens_per_run=self.settings.max_tokens_per_run,
        )
        cache: DeduplicatedResultCache[list[SearchHit]] = DeduplicatedResultCache()
        memory = SharedMemory()
        tools = MeteredToolLayer(
            budget=budget,
            cache=cache,
            memory=memory,
            mode=request.mode,
            search_provider=self.settings.search_provider,
            timeout_seconds=self.settings.search_timeout_seconds,
        )
        llm = self._build_llm(request, budget)

        task_states: list[TaskExecutionState] = [
            TaskExecutionState(
                id="planner",
                label="Planner & Schema Gate",
                stage="planner",
                status="running",
                detail="Decomposing question into scoped sub-tasks...",
            )
        ]

        async def emit(
            stage: str,
            agent_id: str,
            event_type: str,
            message: str,
            payload: dict | None = None,
        ) -> None:
            evt = TraceEvent(
                stage=stage,  # type: ignore[arg-type]
                agent_id=agent_id,
                event_type=event_type,
                message=message,
                payload=payload or {},
            )
            trace.append(evt)
            if on_event is not None:
                snapshot = {
                    "tasks": [t.model_dump() for t in task_states],
                    "metrics": self._build_metrics(budget, tools, cache, memory, started).model_dump(),
                }
                await on_event(evt, snapshot)

        await emit("system", "orchestrator", "run_started", f"Started {request.mode} run {run_id}")

        # 1. Planner & Schema Gate
        planner = PlannerAgent(
            llm=llm,
            min_tasks=min(self.settings.min_plan_tasks, request.max_tasks),
            max_tasks=request.max_tasks,
            max_retries=self.settings.max_schema_retries,
            dedup_threshold=self.settings.plan_dedup_similarity_threshold,
        )
        try:
            plan_result: PlannerGateResult = await planner.plan(request.question)
        except (PlannerSchemaError, BudgetExceededError) as exc:
            task_states[0].status = "failed"
            task_states[0].detail = str(exc)
            await emit("planner", "planner", "plan_failed", str(exc))
            raise

        planner_spend = budget.get_agent_spend("planner")
        task_states[0].status = "completed"
        task_states[0].tokens_used = planner_spend.total_tokens if planner_spend else 0
        task_states[0].detail = (
            f"{len(plan_result.tasks)} tasks | {plan_result.retries_used} retries | "
            f"{plan_result.deduplicated_count} duplicates removed"
        )
        await emit(
            "planner",
            "planner",
            "plan_completed",
            task_states[0].detail,
            {"plan": plan_result.model_dump()},
        )

        # Register worker states
        worker_states: dict[str, TaskExecutionState] = {}
        for t in plan_result.tasks:
            st = TaskExecutionState(
                id=t.id,
                label=t.question,
                stage="researcher",
                status="pending",
                detail=t.why,
            )
            worker_states[t.id] = st
            task_states.append(st)

        synth_state = TaskExecutionState(
            id="synthesizer",
            label="Synthesis Writer ([S#] Citations)",
            stage="synthesizer",
            status="pending",
            detail="Waiting for worker evidence handoffs",
        )
        auditor_state = TaskExecutionState(
            id="auditor",
            label="Grounding Auditor & Gate",
            stage="auditor",
            status="pending",
            detail="Waiting for draft report",
        )
        task_states.extend([synth_state, auditor_state])

        # 2. Researcher Workers
        researcher = ResearcherAgent(llm=llm, tools=tools, memory=memory)
        all_notes: list[ValidatedEvidenceNote] = []

        for t in plan_result.tasks:
            worker_id = f"worker_{t.id.lower()}"
            st = worker_states[t.id]
            st.status = "running"
            await emit("researcher", worker_id, "worker_started", f"Researching {t.id}: {t.question}")

            try:
                notes, hits, cache_hit = await researcher.run_task(t, agent_id=worker_id)
                all_notes.extend(notes)
                spend = budget.get_agent_spend(worker_id)
                st.status = "completed"
                st.notes_count = len(notes)
                st.calls_used = spend.calls_used if spend else 0
                st.tokens_used = spend.total_tokens if spend else 0
                st.detail = (
                    f"{len(notes)} validated note(s) from {len(hits)} hit(s) "
                    f"({'cache hit' if cache_hit else 'live fetch'})"
                )
                await emit(
                    "researcher",
                    worker_id,
                    "worker_completed",
                    st.detail,
                    {"notes": [n.model_dump() for n in notes], "cache_hit": cache_hit},
                )
            except BudgetExceededError as exc:
                st.status = "blocked"
                st.detail = str(exc)
                await emit("researcher", worker_id, "budget_blocked", str(exc))

        sources = memory.list_sources()

        # 3. Synthesizer
        synth_state.status = "running"
        synth_state.detail = f"Synthesizing report from {len(all_notes)} notes across {len(sources)} canonical sources"
        await emit("synthesizer", "synthesizer", "synthesis_started", synth_state.detail)

        synthesizer = SynthesizerAgent(llm=llm)
        draft_report = await synthesizer.synthesize(
            question=request.question,
            notes=all_notes,
            sources=sources,
        )
        synth_spend = budget.get_agent_spend("synthesizer")
        synth_state.status = "completed"
        synth_state.tokens_used = synth_spend.total_tokens if synth_spend else 0
        synth_state.detail = f"Draft generated ({len(draft_report)} chars)"
        await emit("synthesizer", "synthesizer", "synthesis_completed", synth_state.detail)

        # 4. Grounding Auditor (+ optional 1-shot revision loop)
        auditor_state.status = "running"
        auditor_state.detail = "Verifying every sentence against SharedMemory quotes..."
        await emit("auditor", "auditor", "audit_started", auditor_state.detail)

        combined_thresh = round(
            0.55 * request.lexical_threshold + 0.45 * request.semantic_threshold, 4
        )
        auditor = GroundingAuditor(
            lexical_threshold=request.lexical_threshold,
            semantic_threshold=request.semantic_threshold,
            combined_threshold=combined_thresh,
            strict_blocking=request.strict_blocking,
        )

        initial_audit: AuditReport = auditor.audit(draft_report, memory)
        final_audit = initial_audit
        final_report = draft_report
        revision_attempted = False

        if not initial_audit.passed and request.enable_revision:
            revision_attempted = True
            await emit(
                "auditor",
                "auditor",
                "revision_triggered",
                f"Initial draft flagged ({initial_audit.counts}); running targeted synthesizer repair.",
                {"initial_audit": initial_audit.model_dump()},
            )
            try:
                revised_report = await synthesizer.revise_with_feedback(
                    question=request.question,
                    draft_report=draft_report,
                    audit=initial_audit,
                    notes=all_notes,
                    sources=sources,
                )
                final_report = revised_report
                final_audit = auditor.audit(revised_report, memory)
                synth_spend = budget.get_agent_spend("synthesizer")
                synth_state.tokens_used = synth_spend.total_tokens if synth_spend else 0
            except BudgetExceededError as exc:
                await emit("synthesizer", "synthesizer", "revision_budget_blocked", str(exc))

        if final_audit.decision == "approved":
            auditor_state.status = "completed"
            auditor_state.detail = f"Approved: {final_audit.counts['ok']}/{final_audit.total_sentences} sentences grounded"
        elif final_audit.decision == "blocked":
            auditor_state.status = "blocked"
            auditor_state.detail = (
                f"BLOCKED: {final_audit.total_sentences - final_audit.counts['ok']} "
                "ungrounded sentence(s) rejected before delivery"
            )
            verified_only = [
                s.sentence for s in final_audit.sentences if s.status == "ok"
            ]
            verified_preview = "\n\n".join(verified_only) if verified_only else "(No verified sentences passed.)"
            final_report = (
                "## Output Blocked by Grounding Auditor\n\n"
                "Final output delivery was blocked because ungrounded claims failed citation/overlap verification.\n\n"
                "### Verified Sentences Only\n\n"
                f"{verified_preview}"
            )
        else:
            auditor_state.status = "completed"
            auditor_state.detail = (
                f"Flagged (non-strict mode): {final_audit.counts['ok']}/{final_audit.total_sentences} grounded"
            )

        await emit(
            "auditor",
            "auditor",
            "audit_completed",
            auditor_state.detail,
            {"audit": final_audit.model_dump()},
        )

        metrics = self._build_metrics(budget, tools, cache, memory, started)
        return PipelineResult(
            run_id=run_id,
            question=request.question,
            mode=request.mode,
            demo_scenario=request.demo_scenario,
            status=final_audit.decision,
            plan=plan_result,
            tasks=task_states,
            notes=all_notes,
            sources=sources,
            draft_report=draft_report,
            final_report=final_report,
            revision_attempted=revision_attempted,
            audit=final_audit,
            initial_audit=initial_audit if revision_attempted else None,
            metrics=metrics,
            trace=trace,
        )

    def _build_metrics(
        self,
        budget: BudgetManager,
        tools: MeteredToolLayer,
        cache: DeduplicatedResultCache[list[SearchHit]],
        memory: SharedMemory,
        started: float,
    ) -> RunMetrics:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        mem_stats = memory.stats(
            tool_calls_total=tools.tool_calls_executed,
            cache_hits=cache.hits,
            cache_misses=cache.misses,
        )
        return RunMetrics(
            total_calls=budget.total_calls,
            calls_limit=budget.max_calls_per_run,
            total_tokens=budget.total_tokens,
            tokens_limit=budget.max_tokens_per_run,
            budget_exhausted=budget.budget_exhausted,
            agent_spends=budget.snapshot(),
            memory_stats=mem_stats,
            duration_ms=elapsed_ms,
        )
