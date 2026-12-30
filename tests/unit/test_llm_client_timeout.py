"""The OpenRouter client honours AGENT_TIMEOUT_SECONDS instead of the SDK's 10 minute default."""
import httpx
import openai
import pytest
from pydantic import ValidationError
from unittest.mock import AsyncMock

from src.agents import research as research_module
from src.agents.research import UNAVAILABLE_PREFIX, FinancialResearchAgent
from src.core.config import Settings


@pytest.fixture
def real_client_settings(monkeypatch):
    """Let the real AsyncOpenAI be built (it refuses an empty key) without any network call."""
    monkeypatch.setattr(research_module.settings, "openrouter_api_key", "dummy-key")
    return research_module.settings


def test_client_timeout_follows_the_setting(real_client_settings, monkeypatch):
    monkeypatch.setattr(real_client_settings, "agent_timeout_seconds", 7)
    assert FinancialResearchAgent().llm.timeout == 7.0


def test_default_timeout_is_far_below_the_sdk_default(real_client_settings):
    timeout = FinancialResearchAgent().llm.timeout
    assert timeout == 120.0  # the value declared in the settings and .env.example, not 600


def test_one_retry_not_the_sdks_two(real_client_settings):
    assert FinancialResearchAgent().llm.max_retries == 1


def test_the_setting_can_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("AGENT_TIMEOUT_SECONDS", "30")
    assert Settings(_env_file=None).agent_timeout_seconds == 30


@pytest.mark.parametrize("bad", ["0", "-5"])
def test_a_zero_or_negative_timeout_is_rejected(bad, monkeypatch):
    monkeypatch.setenv("AGENT_TIMEOUT_SECONDS", bad)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


async def test_a_timed_out_call_becomes_the_generic_failure_text_not_an_exception():
    agent = FinancialResearchAgent()
    agent.llm = AsyncMock()
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    agent.llm.chat.completions.create = AsyncMock(side_effect=openai.APITimeoutError(request=request))

    text = await agent._llm_call("system", "user")

    assert text.startswith(UNAVAILABLE_PREFIX)
    assert "Timeout" not in text and "openrouter" not in text
