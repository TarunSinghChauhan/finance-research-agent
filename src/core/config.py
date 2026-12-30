from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    openrouter_api_key: str = ""
    langchain_api_key: str = ""
    langchain_tracing_v2: bool = True
    langchain_project: str = "finance-research-agent"

    database_url: str = "postgresql+asyncpg://finance_user:finance_pass@localhost:5432/finance_db"
    redis_url: str = "redis://localhost:6379/0"

    max_cost_per_query_usd: float = 0.50
    # Seconds one LLM request may take before it is abandoned (see FinancialResearchAgent.llm).
    agent_timeout_seconds: int = Field(default=120, gt=0)
    cache_ttl_seconds: int = 3600


@lru_cache
def get_settings() -> Settings:
    return Settings()
