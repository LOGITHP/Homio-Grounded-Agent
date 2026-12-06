# Homio Agent

**Schema-Gated Multi-Agent Research & Sentence-Level Citation Grounding System**

Homio Agent is a multi-agent research and verification system built with Python, FastAPI, and Pydantic V2. A schema-gated Planner decomposes technical or policy questions into scoped sub-tasks, Researcher workers retrieve evidence through a metered and cached tool layer into deduplicated Shared Memory, a Synthesizer writes a report with inline `[S1]` citations, and a Grounding Auditor verifies every sentence against stored source quotes before final delivery.

## Demo

- **[Watch the Homio Agent Demo Video (Audio + Closed Captions)](https://drive.google.com/file/d/1l4JPRxCi_hVJPuNJN9IPKRc12haLP16e/view?usp=drivesdk)** — End-to-end walkthrough showing live SSE task execution, canonical URL/quote deduplication, Planner Schema Gate retry recovery, Grounding Auditor sentence scoring (`ok`, `uncited`, `unknown_id`, `unsupported`), per-agent budget tracking, and Live LLM/Ollama configuration.

---

## Problem Statement

LLM-based research assistants frequently fail in three predictable ways:

1. **Unscoped or redundant planning**: Planners emit malformed JSON, duplicate sub-questions, or unbounded task lists that waste tool calls and tokens.
2. **Unmetered retrieval and citation drift**: Repeated queries waste search calls, URL tracking variants (`http://www.` vs `https://` with `utm_*` params) fragment source attribution, and synthesized text introduces fabricated `[S99]` references or unverified claims.
3. **Evaluation fragility**: Live demos often break under third-party search rate limits or paid API key requirements.

## Solution

Homio Agent enforces deterministic verification gates between every stage of the pipeline:

- **Planner & Schema Gate** (`app/agents/planner.py`): Validates `PlanOutput` (`id`, `question`, `why`) against Pydantic V2 schemas, deduplicates overlapping questions using stemmed token containment and Jaccard similarity, enforces `min_tasks`/`max_tasks`, and retries malformed plans with targeted validation feedback.
- **Metered Tool Layer & Shared Memory** (`app/tools/base.py`, `app/memory/`): Validates tool arguments (`SearchToolArgs`), caches search results by normalized query, enforces per-agent and per-run tool-call and token limits (`BudgetManager`), canonicalizes URLs (`app/utils/url_norm.py`), and deduplicates exact and near-duplicate quotes per canonical source (`SharedMemory`).
- **Researcher Handoff & Grounding Auditor Loop** (`app/agents/researcher.py`, `app/agents/auditor.py`): Validates structured `WorkerNote` handoffs (`claim`, `quote`, `url`) and scores every synthesized sentence against stored quotes in `SharedMemory`, labeling each sentence `ok`, `uncited`, `unknown_id`, or `unsupported`, optionally triggering one targeted revision pass before blocking or flagging ungrounded output.
- **Dual Execution Modes**: Runs offline with a deterministic fixture corpus (`mode="demo"`) or connects to local [Ollama](https://ollama.com/) and free-tier OpenAI-compatible endpoints (`mode="live"`) paired with DuckDuckGo/Wikipedia retrieval.

---

## Key Features

| Feature | Implementation Status | Module |
|---|---|---|
| Schema-gated Planner with retry feedback & question deduplication | Implemented | [app/agents/planner.py](app/agents/planner.py) |
| Per-agent & per-run call and token budget enforcement | Implemented | [app/memory/budget.py](app/memory/budget.py) |
| Normalized query result caching with hit-rate telemetry | Implemented | [app/memory/cache.py](app/memory/cache.py) |
| Canonical URL normalization & per-source quote deduplication | Implemented | [app/utils/url_norm.py](app/utils/url_norm.py), [app/memory/shared_memory.py](app/memory/shared_memory.py) |
| Structured worker note handoff validation | Implemented | [app/agents/researcher.py](app/agents/researcher.py) |
| Sentence-level citation & lexical/semantic overlap auditor (`ok`, `uncited`, `unknown_id`, `unsupported`) | Implemented | [app/agents/auditor.py](app/agents/auditor.py) |
| Targeted 1-shot synthesizer revision & strict blocking gate | Implemented | [app/agents/synthesizer.py](app/agents/synthesizer.py), [app/orchestrator.py](app/orchestrator.py) |
| Deterministic demo mode (3 topics × 3 fault/clean scenarios) | Implemented | [app/tools/search_demo.py](app/tools/search_demo.py), [app/llm/demo_llm.py](app/llm/demo_llm.py) |
| Live LLM mode (Ollama & OpenAI-compatible endpoints) + DuckDuckGo/Wikipedia search | Implemented | [app/llm/openai_compat.py](app/llm/openai_compat.py), [app/tools/search_live.py](app/tools/search_live.py) |
| Real-time SSE observability dashboard & JSON trace export | Implemented | [app/main.py](app/main.py), [app/static/index.html](app/static/index.html) |

> **Note on semantic scoring**: Overlap verification in `app/utils/text_similarity.py` uses deterministic character n-gram (3-gram/4-gram) and stemmed token cosine similarity rather than neural embedding weights so the container remains lean for free-tier 512 MB hosting.

---

## System Architecture

### Complete System Architecture

```mermaid
flowchart TD
    UI["Web Observability UI<br/>(app/static/index.html, app.js)"] -->|"POST /api/run/stream (SSE)<br/>POST /api/run"| API["FastAPI Backend<br/>(app/main.py)"]
    API --> ORCH["PipelineOrchestrator<br/>(app/orchestrator.py)"]

    subgraph CoreAgents["Multi-Agent Pipeline"]
        PLAN["PlannerAgent + Schema Gate<br/>(app/agents/planner.py)"]
        RES["ResearcherAgent Workers<br/>(app/agents/researcher.py)"]
        SYN["SynthesizerAgent<br/>(app/agents/synthesizer.py)"]
        AUD["GroundingAuditor<br/>(app/agents/auditor.py)"]
    end

    subgraph Infrastructure["Metered Tools, Memory & LLM"]
        BUD["BudgetManager<br/>(calls & tokens)"]
        CACHE["DeduplicatedResultCache<br/>(query cache & hit rate)"]
        MEM["SharedMemory<br/>(canonical S1..Sn & quote dedup)"]
        TOOL["MeteredToolLayer<br/>(app/tools/base.py)"]
        LLM["BaseLLMClient<br/>DemoLLM / OpenAICompatibleLLM"]
        LIVE_SEARCH["DuckDuckGo / Wikipedia<br/>(app/tools/search_live.py)"]
        DEMO_CORPUS["Fixture Corpus<br/>(app/tools/search_demo.py)"]
    end

    ORCH --> PLAN
    PLAN --> RES
    RES --> SYN
    SYN --> AUD
    AUD -->|"Unverified & revision enabled"| SYN
    AUD -->|"approved / flagged / blocked"| ORCH

    PLAN --> LLM
    RES --> LLM
    SYN --> LLM
    LLM --> BUD

    RES --> TOOL
    TOOL --> BUD
    TOOL --> CACHE
    TOOL --> MEM
    TOOL -->|"mode=live"| LIVE_SEARCH
    TOOL -->|"mode=demo"| DEMO_CORPUS
    RES -->|"Validated WorkerNote"| MEM
    SYN -->|"Read S1..Sn notes"| MEM
    AUD -->|"Verify sentence vs quotes"| MEM
```

### End-to-End Execution & Revision Sequence

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant API as FastAPI (/api/run/stream)
    participant Plan as PlannerAgent
    participant Tool as MeteredToolLayer
    participant Mem as SharedMemory
    participant Work as ResearcherAgent
    participant Syn as SynthesizerAgent
    participant Aud as GroundingAuditor

    User->>API: RunRequest(question, mode, thresholds)
    API->>Plan: plan(question)
    loop Up to max_schema_retries
        Plan->>Plan: Validate PlanOutput & deduplicate tasks
        alt Schema error or too few unique tasks
            Plan->>Plan: Retry with targeted schema feedback
        end
    end
    Plan-->>API: PlannerGateResult(tasks, retries_used)

    loop For each scoped ResearchTask
        API->>Work: run_task(task)
        Work->>Tool: search(agent_id, query)
        Tool->>Tool: Validate args & charge BudgetManager
        alt Cache Hit
            Tool-->>Work: Cached SearchHits (from_cache=true)
        else Cache Miss
            Tool->>Mem: canonicalize_url & register S#
            Tool-->>Work: Fresh SearchHits
        end
        Work->>Mem: add_quote(url, quote) with quote dedup
        Work-->>API: ValidatedEvidenceNote[]
    end

    API->>Syn: synthesize(question, notes, sources)
    Syn-->>API: Draft markdown report with [S#]
    API->>Aud: audit(draft_report, memory)
    alt Any uncited, unknown_id, or unsupported & revision enabled
        Aud-->>API: Initial AuditReport (failed)
        API->>Syn: revise_with_feedback(draft, audit_issues)
        Syn-->>API: Revised report
        API->>Aud: audit(revised_report, memory)
    end
    Aud-->>API: Final AuditReport (approved / flagged / blocked)
    API-->>User: SSE complete event (PipelineResult)
```

### Shared Memory & Audit Data Model

```mermaid
erDiagram
    RUN_REQUEST ||--|| PLANNER_GATE_RESULT : configures
    PLANNER_GATE_RESULT ||--|{ RESEARCH_TASK : produces
    RESEARCH_TASK ||--o{ VALIDATED_EVIDENCE_NOTE : yields
    SOURCE_RECORD ||--o{ VALIDATED_EVIDENCE_NOTE : grounds
    SOURCE_RECORD {
        string source_id PK "S1..Sn"
        string canonical_url UK
        string title
        string[] raw_urls
        string[] quotes
    }
    AUDIT_REPORT ||--|{ SENTENCE_AUDIT : evaluates
    SENTENCE_AUDIT {
        int index
        string sentence
        string[] cited_ids
        string status "ok|uncited|unknown_id|unsupported"
        float lexical_score
        float semantic_score
        float combined_score
        string best_source_id FK
    }
```

---

## Technology Stack

| Layer | Technology | Purpose in Repository |
|---|---|---|
| API Framework | FastAPI (`>=0.115.0`) + Uvicorn | Serves REST endpoints, SSE live trace stream (`/api/run/stream`), and static UI |
| Validation & Config | Pydantic (`>=2.9.0`) + `pydantic-settings` | Enforces Planner, WorkerNote, ToolArgs, AuditReport, and env settings |
| HTTP & Scraping | HTTPX (`>=0.27.2`) + BeautifulSoup4 | Calls Ollama/OpenAI-compatible `/chat/completions` and DuckDuckGo/Wikipedia APIs |
| Frontend UI | Vanilla HTML5, CSS3, ES6 JS (`app/static/`) | Zero-build single-page observability dashboard with live SSE updates |
| Testing & Lint | Pytest, `pytest-asyncio`, Ruff | Automated unit/integration tests and static linting |
| Packaging & Runtime | `uv` + Python 3.12 + Multi-stage Docker | Reproducible dependency locking and lean non-root container builds |

---

## Project Directory Structure

```text
.
├── app/
│   ├── agents/
│   │   ├── auditor.py          # Sentence splitter, [S#] verification, overlap gating
│   │   ├── planner.py          # PlanOutput Schema Gate, question dedup, retry loop
│   │   ├── researcher.py       # Metered search + WorkerNote handoff validation
│   │   └── synthesizer.py      # [S#] report writer + auditor-feedback revision
│   ├── fixtures/
│   │   └── demo_topics.py      # 3 pre-configured technical/policy demo topics
│   ├── llm/
│   │   ├── client.py           # BaseLLMClient & LLMResponse contract
│   │   ├── demo_llm.py         # Deterministic mock LLM (clean, fault_recovery, ungrounded_block)
│   │   └── openai_compat.py    # Async HTTPX client for Ollama & free-tier endpoints
│   ├── memory/
│   │   ├── budget.py           # Per-agent & per-run tool-call and token BudgetManager
│   │   ├── cache.py            # Normalized query DeduplicatedResultCache
│   │   └── shared_memory.py    # Canonical S1..Sn source registry & quote deduplication
│   ├── static/
│   │   ├── app.js              # SSE consumer, KPI updates, sentence forensic inspector
│   │   ├── index.html          # Observability workspace UI
│   │   └── styles.css          # Forensic dashboard styling
│   ├── tools/
│   │   ├── base.py             # MeteredToolLayer (arg validation, budget, cache, URL norm)
│   │   ├── search_demo.py      # Deterministic fixture corpus ranking
│   │   └── search_live.py      # DuckDuckGo HTML & Wikipedia API search adapters
│   ├── utils/
│   │   ├── text_similarity.py  # Tokenizer, lexical overlap, n-gram semantic cosine, sentence split
│   │   └── url_norm.py         # Canonical URL normalizer (http->https, www., tracking params)
│   ├── config.py               # Pydantic BaseSettings loader
│   ├── main.py                 # FastAPI app, routes, and SSE streaming
│   ├── orchestrator.py         # End-to-end pipeline coordinator
│   └── schemas.py              # All Pydantic V2 data models
├── examples/
│   └── sample_trace_audit.json # Captured output from a fault_recovery demo run
├── tests/
│   ├── test_auditor.py
│   ├── test_budget_and_cache.py
│   ├── test_pipeline_and_api.py
│   ├── test_schemas_and_planner.py
│   └── test_url_and_memory.py
├── .dockerignore
├── .env.example
├── .gitignore
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
└── render.yaml
```

---

## Core Modules

### 1. Planner & Schema Gate ([app/agents/planner.py](app/agents/planner.py))
- Parses JSON from model output (tolerating markdown code fences).
- Validates against `PlanOutput` (`tasks: list[ResearchTask]`), where each `ResearchTask` enforces `id` pattern `^[A-Za-z0-9_-]+$` and `question`/`why` length constraints.
- Deduplicates identical or high-overlap questions (`question_similarity >= plan_dedup_similarity_threshold`) and truncates excess tasks to `max_tasks`.
- If JSON parsing fails, Pydantic raises `ValidationError`, or fewer than `min_tasks` unique tasks remain, the Schema Gate appends exact error messages to the next prompt and retries up to `max_schema_retries`.

### 2. Metered Tool Layer & Shared Memory ([app/tools/base.py](app/tools/base.py), [app/memory/](app/memory/))
- **Argument Validation**: Every search call validates `SearchToolArgs(query, max_results)`.
- **Budget Enforcement**: `BudgetManager` enforces `max_calls_per_agent`, `max_calls_per_run`, `max_tokens_per_agent`, and `max_tokens_per_run`, raising `BudgetExceededError` when exceeded.
- **Result Caching**: `DeduplicatedResultCache` normalizes whitespace and casing to cache search hits and track `cache_hit_rate`.
- **Canonical URL Normalization**: `canonicalize_url()` upgrades `http` to `https`, strips leading `www.`, drops default ports and fragments, removes tracking params (`utm_*`, `fbclid`, `gclid`, `mc_cid`, `ref`, `source`, etc.), sorts remaining query parameters, and trims trailing slashes.
- **Quote Deduplication**: `SharedMemory.add_quote()` maps all URL variants to a single `S#` ID and rejects both exact normalized duplicates and high-Jaccard (`>= 0.88`) near-duplicate quotes per source.

### 3. Researcher & Grounding Auditor Loop ([app/agents/researcher.py](app/agents/researcher.py), [app/agents/auditor.py](app/agents/auditor.py))
- Workers convert retrieved snippets into `WorkerNote(claim, quote, url)` handoffs, verify URLs match retrieved canonical URLs, and persist quotes in `SharedMemory`.
- `GroundingAuditor.audit()` splits the synthesized report into claim sentences (`split_report_sentences`) and assigns one of four statuses:
  - `ok`: Contains valid `[S#]` citation(s) and meets `combined_threshold` plus either `lexical_threshold` or `semantic_threshold`.
  - `uncited`: Missing inline `[S#]` citation.
  - `unknown_id`: Cites an `[S#]` not registered with quotes in `SharedMemory`.
  - `unsupported`: Valid `[S#]` present, but lexical/semantic overlap falls below threshold.
- When `enable_revision=True` and any sentence fails, the orchestrator runs one targeted repair pass via `SynthesizerAgent.revise_with_feedback()`. If ungrounded sentences remain and `strict_blocking=True`, delivery is **blocked** (`status="blocked"`).

---

## API Documentation

| Method | Endpoint | Purpose | Auth |
|---|---|---|---|
| `GET` | `/` | Serves the single-page observability web UI | None |
| `GET` | `/health` | Container liveness check returning `{"status": "ok", "mode": ...}` | None |
| `GET` | `/api/config` | Returns `demo_topics`, default thresholds, budgets, and provider presets | None |
| `POST` | `/api/run` | Executes the full pipeline and returns `PipelineResult` JSON | None |
| `POST` | `/api/run/stream` | Streams `progress`, `complete`, and `error` Server-Sent Events | None |

### Example `POST /api/run` Request

```json
{
  "question": "How does Kubernetes HorizontalPodAutoscaler prevent replica thrashing and handle cold-start pod spikes?",
  "mode": "demo",
  "demo_scenario": "fault_recovery",
  "max_tasks": 4,
  "strict_blocking": true,
  "enable_revision": true,
  "lexical_threshold": 0.22,
  "semantic_threshold": 0.28
}
```

Interactive OpenAPI documentation is available at `/docs` when the server is running.

---

## Installation and Local Setup

### Prerequisites
- Python `3.11+` (verified on Python `3.12.8`)
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- Optional for Live Mode: [Ollama](https://ollama.com/) running locally or a free-tier OpenAI-compatible API key (e.g., Groq, OpenRouter)

### Setup & Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/LOGITHP/Homio-Grounded-Agent.git
cd Homio-Grounded-Agent

# 2. Install runtime and dev dependencies
uv sync --extra dev

# 3. (Optional) Configure environment variables
cp .env.example .env

# 4. Start the FastAPI server and Web UI
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open `http://localhost:8000` in your browser.

### Running with Local Ollama (No Paid API Keys)

```bash
# Pull a lightweight local model
ollama pull llama3.2

# Ensure Ollama is serving on localhost:11434, then switch the UI toggle to "Live LLM + Search"
# or start with APP_MODE=live in .env
```

---

## Environment Variables

| Variable | Default | Purpose | Required |
|---|---|---|---|
| `APP_MODE` | `demo` | Default execution mode (`demo` or `live`) | No |
| `LLM_PROVIDER` | `ollama` | Provider label displayed/used in configuration | No |
| `LLM_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible chat completions base URL | For `live` mode |
| `LLM_MODEL` | `llama3.2` | Model identifier sent in `/chat/completions` | For `live` mode |
| `LLM_API_KEY` | `ollama` | Bearer token (`ollama` for local, API key for hosted endpoints) | For hosted `live` mode |
| `SEARCH_PROVIDER` | `duckduckgo` | Live search backend (`duckduckgo` with `wikipedia` fallback) | No |
| `MAX_PLAN_TASKS` | `4` | Maximum sub-tasks allowed after deduplication | No |
| `MAX_SCHEMA_RETRIES` | `3` | Planner Schema Gate retry cap | No |
| `MAX_CALLS_PER_AGENT` | `4` | Per-worker tool call budget | No |
| `MAX_CALLS_PER_RUN` | `16` | Total run tool call budget | No |
| `MAX_TOKENS_PER_AGENT` | `4000` | Per-agent token budget | No |
| `MAX_TOKENS_PER_RUN` | `16000` | Total run token budget | No |
| `LEXICAL_OVERLAP_THRESHOLD` | `0.22` | Minimum lexical overlap threshold | No |
| `SEMANTIC_OVERLAP_THRESHOLD` | `0.28` | Minimum semantic n-gram cosine threshold | No |
| `COMBINED_OVERLAP_THRESHOLD` | `0.25` | Minimum weighted combined overlap score | No |
| `STRICT_BLOCK_ON_UNGROUNDED` | `true` | Block delivery (`status="blocked"`) when any sentence fails audit | No |
| `ENABLE_AUDITOR_REVISION` | `true` | Allow one targeted synthesizer repair pass on audit failure | No |
| `PORT` | `8000` | HTTP server port (automatically injected by Render) | No |

---

## Docker & Render Deployment

### Local Docker

```bash
# Build and run the container
docker build -t homio-agent .
docker run --rm -p 8000:8000 -e APP_MODE=demo homio-agent
```

Or run alongside a local Ollama container using Docker Compose:

```bash
docker compose --profile ollama up --build
```

### Deploy to Render (Free Tier)

This repository includes a ready-to-use [render.yaml](render.yaml) blueprint and multi-stage [Dockerfile](Dockerfile) tuned for Render's free web service tier:

1. Push this repository to GitHub.
2. In the [Render Dashboard](https://dashboard.render.com/), choose **New → Blueprint** (or **New → Web Service** connected to your repo).
3. Render automatically detects `render.yaml`:
   - **Runtime**: `docker`
   - **Health Check Path**: `/health`
   - **Environment**: `APP_MODE=demo` (guarantees zero external dependency failures during live demo evaluation).
4. *(Optional)* To enable Live LLM mode on Render, set `APP_MODE=live`, `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_API_KEY` in the Render Environment tab.

---

## Sample Trace & Audit Output

A complete captured output from running the `fault_recovery` scenario on Kubernetes HPA stability is stored in [examples/sample_trace_audit.json](examples/sample_trace_audit.json). Summary of the verified trace:

- **Planner Schema Gate**: Attempt 1 failed Pydantic validation (`Field 'tasks.0.why': Field required`); Attempt 2 succeeded after receiving targeted feedback and deduplicated overlapping task `T4` (`"How does Kubernetes HPA stabilization window prevent replica flapping?"`).
- **Researcher & Deduplication**: 3 worker calls retrieved hits across URL variants (`http://www.kubernetes.io/.../#algorithm-details` and `https://kubernetes.io/.../?utm_campaign=docs`), collapsing 11 raw URL observations into 4 canonical sources and deduplicating 3 repeated quotes.
- **Auditor & Revision Loop**: Initial draft contained 2 `ok` sentences and 1 `uncited` sentence (`grounding_rate: 0.6667`), triggering `revision_triggered`. The revised report passed with `2/2` sentences `ok` (`grounding_rate: 1.0`, combined overlap `0.97` and `0.96`).
- **Budget Spend**: `3 / 16` tool calls and `4,686 / 16,000` tokens across Planner, Workers, and Synthesizer.

---

## Testing & Code Quality

Run the automated test suite and linter locally:

```bash
# Run all 17 unit & integration tests
uv run pytest -v

# Run Ruff static checks
uv run ruff check app tests
```

Verified test coverage across `tests/`:
- [tests/test_schemas_and_planner.py](tests/test_schemas_and_planner.py): Pydantic field validation, schema retry with targeted error feedback, overlapping question deduplication, `max_tasks` truncation, and retry exhaustion errors.
- [tests/test_url_and_memory.py](tests/test_url_and_memory.py): Scheme/host/tracking-parameter canonicalization, invalid scheme rejection, stable `S#` assignment, and exact + near-duplicate quote deduplication.
- [tests/test_budget_and_cache.py](tests/test_budget_and_cache.py): Per-agent & per-run call and token budget enforcement, `SearchToolArgs` validation, and normalized query cache hit-rate accounting.
- [tests/test_auditor.py](tests/test_auditor.py): Classification of `ok`, `uncited`, `unknown_id`, and `unsupported` sentences, strict blocking vs non-strict flagging.
- [tests/test_pipeline_and_api.py](tests/test_pipeline_and_api.py): End-to-end `clean`, `fault_recovery`, and `ungrounded_block` scenarios plus FastAPI `/`, `/health`, `/api/config`, `/api/run`, and SSE `/api/run/stream`.

---

## Security & Reliability Notes

- **API Input Validation**: All request payloads, tool arguments, planner outputs, and worker handoffs are validated by Pydantic V2 schemas.
- **No Secret Persistence**: `.env` is excluded via `.gitignore` and `.dockerignore`; `GET /api/config` exposes only non-secret defaults and never returns API keys.
- **Non-Root Container**: `Dockerfile` runs Uvicorn under a dedicated unprivileged `appuser` (`UID 1001`).
- **Missing Protections / Limitations**:
  - `POST /api/run` and `/api/run/stream` do not implement user authentication or per-IP rate limiting (add an API gateway or FastAPI rate limiter before exposing public `live` mode with paid keys).
  - Run cache and `SharedMemory` are scoped to each request in memory rather than persisted to a database.
  - Live DuckDuckGo HTML scraping may be throttled by DuckDuckGo from cloud datacenter IPs; the adapter automatically falls back to the Wikipedia API, and Demo Mode remains unaffected.
