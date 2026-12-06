"""Unit tests for tool result caching, budget enforcement, and metered tool layer."""

import pytest
from pydantic import ValidationError

from app.memory.budget import BudgetExceededError, BudgetManager
from app.memory.cache import DeduplicatedResultCache
from app.memory.shared_memory import SharedMemory
from app.tools.base import MeteredToolLayer


def test_budget_manager_enforces_agent_and_run_call_limits() -> None:
    budget = BudgetManager(
        max_calls_per_agent=2,
        max_calls_per_run=3,
        max_tokens_per_agent=500,
        max_tokens_per_run=700,
    )
    budget.charge_tool_call("worker_a")
    budget.charge_tool_call("worker_a")

    with pytest.raises(BudgetExceededError) as exc_agent:
        budget.charge_tool_call("worker_a")
    assert exc_agent.value.scope == "agent"
    assert exc_agent.value.resource == "tool_calls"

    budget.charge_tool_call("worker_b")
    with pytest.raises(BudgetExceededError) as exc_run:
        budget.charge_tool_call("worker_c")
    assert exc_run.value.scope == "run"
    assert exc_run.value.resource == "tool_calls"


def test_budget_manager_enforces_token_limits() -> None:
    budget = BudgetManager(
        max_calls_per_agent=5,
        max_calls_per_run=10,
        max_tokens_per_agent=200,
        max_tokens_per_run=300,
    )
    budget.record_tokens("planner", "planner", 100, 80)
    with pytest.raises(BudgetExceededError) as exc:
        budget.check_token_budget("planner", "planner", estimated_tokens=50)
    assert exc.value.scope == "agent"
    assert exc.value.resource == "tokens"


@pytest.mark.asyncio
async def test_metered_tool_layer_validates_args_and_tracks_cache_hit_rate() -> None:
    budget = BudgetManager(4, 10, 2000, 8000)
    cache = DeduplicatedResultCache()
    memory = SharedMemory()
    tools = MeteredToolLayer(budget=budget, cache=cache, memory=memory, mode="demo")

    with pytest.raises(ValidationError):
        await tools.search("worker_1", query="hi")  # too short (<3 chars)

    hits1, is_hit1 = await tools.search("worker_1", query="EU AI Act Article 53")
    assert is_hit1 is False
    assert len(hits1) > 0

    # Normalized whitespace/case hits cache
    hits2, is_hit2 = await tools.search("worker_2", query="  eu ai   act article 53 ")
    assert is_hit2 is True
    assert len(hits2) == len(hits1)
    assert all(h.from_cache for h in hits2)
    assert cache.hits == 1
    assert cache.misses == 1
    assert cache.hit_rate == 0.5
    assert budget.total_calls == 2
