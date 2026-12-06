"""LLM client interface and response model."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class LLMResponse:
    """Normalized LLM generation response with token accounting."""

    content: str
    prompt_tokens: int
    completion_tokens: int


class BaseLLMClient(ABC):
    """Protocol implemented by both OpenAI-compatible and deterministic demo LLM clients."""

    @abstractmethod
    async def generate(
        self,
        agent_id: str,
        role: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> LLMResponse:
        """Generate text for an agent role and report token consumption."""
