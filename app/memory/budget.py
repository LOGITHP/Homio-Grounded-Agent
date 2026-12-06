"""Per-agent and per-run token and tool-call budget enforcement."""

from threading import Lock

from app.schemas import AgentSpend


class BudgetExceededError(RuntimeError):
    """Raised when an agent or run exceeds its allocated tool-call or token budget."""

    def __init__(self, scope: str, resource: str, used: int, limit: int, agent_id: str) -> None:
        self.scope = scope
        self.resource = resource
        self.used = used
        self.limit = limit
        self.agent_id = agent_id
        super().__init__(
            f"{scope} {resource} budget exceeded for {agent_id}: {used}/{limit}"
        )


class BudgetManager:
    """Tracks and enforces per-agent and run-wide call and token limits."""

    def __init__(
        self,
        max_calls_per_agent: int,
        max_calls_per_run: int,
        max_tokens_per_agent: int,
        max_tokens_per_run: int,
    ) -> None:
        self.max_calls_per_agent = max_calls_per_agent
        self.max_calls_per_run = max_calls_per_run
        self.max_tokens_per_agent = max_tokens_per_agent
        self.max_tokens_per_run = max_tokens_per_run
        self._lock = Lock()
        self._agents: dict[str, AgentSpend] = {}
        self.total_calls = 0
        self.total_tokens = 0
        self.budget_exhausted = False

    def register_agent(self, agent_id: str, role: str) -> AgentSpend:
        """Ensure an agent entry exists in the ledger."""
        with self._lock:
            if agent_id not in self._agents:
                self._agents[agent_id] = AgentSpend(
                    agent_id=agent_id,
                    role=role,
                    calls_limit=self.max_calls_per_agent,
                    tokens_limit=self.max_tokens_per_agent,
                )
            return self._agents[agent_id]

    def charge_tool_call(self, agent_id: str, role: str = "researcher") -> None:
        """Verify budgets and charge 1 tool call to both agent and run totals."""
        with self._lock:
            agent = self._agents.setdefault(
                agent_id,
                AgentSpend(
                    agent_id=agent_id,
                    role=role,
                    calls_limit=self.max_calls_per_agent,
                    tokens_limit=self.max_tokens_per_agent,
                ),
            )
            if agent.calls_used + 1 > agent.calls_limit:
                self.budget_exhausted = True
                raise BudgetExceededError(
                    "agent", "tool_calls", agent.calls_used + 1, agent.calls_limit, agent_id
                )
            if self.total_calls + 1 > self.max_calls_per_run:
                self.budget_exhausted = True
                raise BudgetExceededError(
                    "run", "tool_calls", self.total_calls + 1, self.max_calls_per_run, agent_id
                )
            agent.calls_used += 1
            self.total_calls += 1

    def check_token_budget(self, agent_id: str, role: str, estimated_tokens: int = 1) -> None:
        """Pre-flight check before making an LLM call."""
        with self._lock:
            agent = self._agents.setdefault(
                agent_id,
                AgentSpend(
                    agent_id=agent_id,
                    role=role,
                    calls_limit=self.max_calls_per_agent,
                    tokens_limit=self.max_tokens_per_agent,
                ),
            )
            if agent.total_tokens + estimated_tokens > agent.tokens_limit:
                self.budget_exhausted = True
                raise BudgetExceededError(
                    "agent",
                    "tokens",
                    agent.total_tokens + estimated_tokens,
                    agent.tokens_limit,
                    agent_id,
                )
            if self.total_tokens + estimated_tokens > self.max_tokens_per_run:
                self.budget_exhausted = True
                raise BudgetExceededError(
                    "run",
                    "tokens",
                    self.total_tokens + estimated_tokens,
                    self.max_tokens_per_run,
                    agent_id,
                )

    def record_tokens(
        self,
        agent_id: str,
        role: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> AgentSpend:
        """Record actual token spend after an LLM call."""
        added = max(0, prompt_tokens) + max(0, completion_tokens)
        with self._lock:
            agent = self._agents.setdefault(
                agent_id,
                AgentSpend(
                    agent_id=agent_id,
                    role=role,
                    calls_limit=self.max_calls_per_agent,
                    tokens_limit=self.max_tokens_per_agent,
                ),
            )
            agent.prompt_tokens += max(0, prompt_tokens)
            agent.completion_tokens += max(0, completion_tokens)
            agent.total_tokens += added
            self.total_tokens += added
            if agent.total_tokens > agent.tokens_limit or self.total_tokens > self.max_tokens_per_run:
                self.budget_exhausted = True
            return agent.model_copy()

    def get_agent_spend(self, agent_id: str) -> AgentSpend | None:
        """Return a snapshot of one agent's spend."""
        with self._lock:
            spend = self._agents.get(agent_id)
            return spend.model_copy() if spend else None

    def snapshot(self) -> list[AgentSpend]:
        """Return snapshots of all registered agents."""
        with self._lock:
            return [a.model_copy() for a in self._agents.values()]
