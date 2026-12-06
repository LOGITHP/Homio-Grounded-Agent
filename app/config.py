"""Application configuration using Pydantic Settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for CiteGate Multi-Agent System."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "CiteGate Multi-Agent Research & Grounding Auditor"
    app_mode: Literal["demo", "live"] = "demo"

    # LLM configuration (Ollama or OpenAI-compatible endpoint)
    llm_provider: str = "ollama"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "llama3.2"
    llm_api_key: str = "ollama"
    llm_timeout_seconds: float = Field(default=60.0, gt=0)

    # Search provider for live mode
    search_provider: Literal["duckduckgo", "wikipedia"] = "duckduckgo"
    search_timeout_seconds: float = Field(default=12.0, gt=0)

    # Planner & Schema Gate limits
    min_plan_tasks: int = Field(default=2, ge=1, le=5)
    max_plan_tasks: int = Field(default=4, ge=1, le=8)
    max_schema_retries: int = Field(default=3, ge=0, le=6)
    plan_dedup_similarity_threshold: float = Field(default=0.65, ge=0.1, le=1.0)

    # Metered tool & token budgets
    max_calls_per_agent: int = Field(default=4, ge=1)
    max_calls_per_run: int = Field(default=16, ge=1)
    max_tokens_per_agent: int = Field(default=4000, ge=100)
    max_tokens_per_run: int = Field(default=16000, ge=100)

    # Grounding Auditor thresholds
    lexical_overlap_threshold: float = Field(default=0.22, ge=0.0, le=1.0)
    semantic_overlap_threshold: float = Field(default=0.28, ge=0.0, le=1.0)
    combined_overlap_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    strict_block_on_ungrounded: bool = True
    enable_auditor_revision: bool = True

    port: int = 8000


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
