"""Pydantic V2 schemas for planning, worker handoffs, shared memory, budgets, and auditing."""

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, HttpUrl, field_validator


class ResearchTask(BaseModel):
    """Scoped research sub-task produced by the Planner."""

    id: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9_-]+$")
    question: str = Field(min_length=8, max_length=300)
    why: str = Field(min_length=8, max_length=300)

    @field_validator("question", "why", mode="before")
    @classmethod
    def _strip_text(cls, value: Any) -> Any:
        if isinstance(value, str):
            return " ".join(value.strip().split())
        return value


class PlanOutput(BaseModel):
    """Structured planner output validated by the Schema Gate."""

    tasks: list[ResearchTask] = Field(min_length=1)


class PlannerAttemptLog(BaseModel):
    """Diagnostic record for each Schema Gate validation attempt."""

    attempt: int
    valid: bool
    errors: list[str] = Field(default_factory=list)
    removed_duplicates: list[str] = Field(default_factory=list)
    feedback_sent: str | None = None


class PlannerGateResult(BaseModel):
    """Final validated and deduplicated plan plus gate telemetry."""

    tasks: list[ResearchTask]
    attempts_used: int
    retries_used: int
    deduplicated_count: int
    truncated_count: int
    attempt_logs: list[PlannerAttemptLog] = Field(default_factory=list)


class SearchToolArgs(BaseModel):
    """Validated arguments for the search tool."""

    query: str = Field(min_length=3, max_length=240)
    max_results: int = Field(default=4, ge=1, le=10)

    @field_validator("query", mode="before")
    @classmethod
    def _clean_query(cls, value: Any) -> Any:
        if isinstance(value, str):
            return " ".join(value.strip().split())
        return value


class FetchToolArgs(BaseModel):
    """Validated arguments for the document/URL fetch tool."""

    url: HttpUrl


class SearchHit(BaseModel):
    """Normalized search result item returned by the tool layer."""

    title: str
    url: str
    canonical_url: str
    snippet: str
    quote: str = ""
    from_cache: bool = False


class WorkerNote(BaseModel):
    """Structured evidence note returned by a worker agent for handoff validation."""

    claim: str = Field(min_length=10, max_length=600)
    quote: str = Field(min_length=12, max_length=1200)
    url: str = Field(min_length=8, max_length=1000)

    @field_validator("claim", "quote", "url", mode="before")
    @classmethod
    def _strip_fields(cls, value: Any) -> Any:
        if isinstance(value, str):
            return " ".join(value.strip().split())
        return value

    @field_validator("url")
    @classmethod
    def _validate_http_url(cls, value: str) -> str:
        if not (value.startswith("http://") or value.startswith("https://")):
            raise ValueError("url must start with http:// or https://")
        return value


class WorkerNotesOutput(BaseModel):
    """Structured batch output from a worker agent."""

    notes: list[WorkerNote] = Field(min_length=1)


class ValidatedEvidenceNote(BaseModel):
    """Worker note bound to canonical shared-memory source ID."""

    task_id: str
    source_id: str
    canonical_url: str
    claim: str
    quote: str
    url: str
    quote_deduplicated: bool = False


class SourceRecord(BaseModel):
    """Canonical source stored in SharedMemory."""

    source_id: str
    canonical_url: str
    title: str = ""
    raw_urls: list[str] = Field(default_factory=list)
    quotes: list[str] = Field(default_factory=list)


GroundingStatus = Literal["ok", "uncited", "unknown_id", "unsupported"]


class SentenceAudit(BaseModel):
    """Per-sentence grounding verification result."""

    index: int
    sentence: str
    cited_ids: list[str] = Field(default_factory=list)
    status: GroundingStatus
    lexical_score: float = Field(ge=0.0, le=1.0)
    semantic_score: float = Field(ge=0.0, le=1.0)
    combined_score: float = Field(ge=0.0, le=1.0)
    best_source_id: str | None = None
    best_quote: str | None = None
    reason: str


class AuditReport(BaseModel):
    """Aggregate report from the Grounding Auditor."""

    passed: bool
    decision: Literal["approved", "flagged", "blocked"]
    total_sentences: int
    counts: dict[GroundingStatus, int]
    grounding_rate: float = Field(ge=0.0, le=1.0)
    sentences: list[SentenceAudit] = Field(default_factory=list)
    blocking_reasons: list[str] = Field(default_factory=list)


class AgentSpend(BaseModel):
    """Token and tool-call usage for one agent."""

    agent_id: str
    role: str
    calls_used: int = 0
    calls_limit: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    tokens_limit: int


class MemoryDedupStats(BaseModel):
    """Cache and deduplication observability metrics."""

    tool_calls_total: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    cache_hit_rate: float = 0.0
    raw_urls_seen: int = 0
    canonical_sources: int = 0
    urls_deduplicated: int = 0
    raw_quotes_seen: int = 0
    unique_quotes: int = 0
    quotes_deduplicated: int = 0


class TaskExecutionState(BaseModel):
    """Execution status of a planner sub-task or pipeline stage."""

    id: str
    label: str
    stage: Literal["planner", "researcher", "synthesizer", "auditor"]
    status: Literal["pending", "running", "completed", "failed", "blocked"]
    detail: str = ""
    notes_count: int = 0
    calls_used: int = 0
    tokens_used: int = 0


class RunMetrics(BaseModel):
    """Overall run observability snapshot."""

    total_calls: int = 0
    calls_limit: int = 0
    total_tokens: int = 0
    tokens_limit: int = 0
    budget_exhausted: bool = False
    agent_spends: list[AgentSpend] = Field(default_factory=list)
    memory_stats: MemoryDedupStats = Field(default_factory=MemoryDedupStats)
    duration_ms: int = 0


class TraceEvent(BaseModel):
    """Timestamped execution event for UI streaming and exported trace logs."""

    timestamp: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    stage: Literal["planner", "tool", "researcher", "synthesizer", "auditor", "system"]
    agent_id: str
    event_type: str
    message: str
    payload: dict[str, Any] = Field(default_factory=dict)


class RunRequest(BaseModel):
    """API request payload to launch a multi-agent research run."""

    question: str = Field(min_length=6, max_length=600)
    mode: Literal["demo", "live"] = "demo"
    demo_scenario: Literal["clean", "fault_recovery", "ungrounded_block"] = "clean"
    max_tasks: int = Field(default=4, ge=1, le=6)
    strict_blocking: bool = True
    enable_revision: bool = True
    lexical_threshold: float = Field(default=0.22, ge=0.0, le=1.0)
    semantic_threshold: float = Field(default=0.28, ge=0.0, le=1.0)
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_api_key: str | None = None


class PipelineResult(BaseModel):
    """Complete output of a multi-agent research & audit run."""

    run_id: str
    question: str
    mode: Literal["demo", "live"]
    demo_scenario: str
    status: Literal["approved", "flagged", "blocked", "error"]
    plan: PlannerGateResult
    tasks: list[TaskExecutionState]
    notes: list[ValidatedEvidenceNote]
    sources: list[SourceRecord]
    draft_report: str
    final_report: str
    revision_attempted: bool = False
    audit: AuditReport
    initial_audit: AuditReport | None = None
    metrics: RunMetrics
    trace: list[TraceEvent] = Field(default_factory=list)
