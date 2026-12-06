"""OpenAI-compatible LLM client supporting Ollama local models and free-tier hosted endpoints."""

import httpx

from app.llm.client import BaseLLMClient, LLMResponse
from app.memory.budget import BudgetManager


def _estimate_tokens(text: str) -> int:
    return max(16, len(text) // 4)


class OpenAICompatibleLLMClient(BaseLLMClient):
    """Calls /chat/completions on Ollama or OpenAI-compatible free-tier APIs."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        budget: BudgetManager,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or "ollama"
        self.budget = budget
        self.timeout_seconds = timeout_seconds

    async def generate(
        self,
        agent_id: str,
        role: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> LLMResponse:
        estimated = _estimate_tokens(system_prompt + user_prompt) + 250
        self.budget.check_token_budget(agent_id, role, estimated_tokens=estimated)

        endpoint = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(endpoint, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or _estimate_tokens(system_prompt + user_prompt))
        completion_tokens = int(usage.get("completion_tokens") or _estimate_tokens(content))

        self.budget.record_tokens(
            agent_id=agent_id,
            role=role,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        return LLMResponse(
            content=content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
