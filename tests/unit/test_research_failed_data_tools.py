"""A failed data tool is reported as a failed step, not written up from the model's memory."""
from unittest.mock import AsyncMock

import pytest

from src.agents.research import (
    DATA_RULE,
    NEWS_UNAVAILABLE,
    NOT_AVAILABLE,
    UNAVAILABLE_PREFIX,
    FinancialResearchAgent,
)

GOOD_INDICES = {
    "indices": {"S&P 500": {"price": 5000.0, "change_pct": 0.4}},
    "unavailable": [],
}
DOWN_INDICES = {
    "indices": {"S&P 500": {"price": None, "change_pct": None, "error": "boom"}},
    "unavailable": ["S&P 500"],
}
GOOD_QUOTE = {"symbol": "AAPL", "price": 190.0}
BAD_QUOTE = {"error": "No data found for AAPL", "symbol": "AAPL"}
GOOD_INFO = {"symbol": "AAPL", "sector": "Technology", "market_cap": None}
BAD_INFO = {"error": "No company data found for AAPL", "symbol": "AAPL"}


def make_agent(indices=GOOD_INDICES, quote=GOOD_QUOTE, info=GOOD_INFO, news=None, replies=None):
    agent = FinancialResearchAgent()
    agent.tools.get_market_overview = AsyncMock(return_value=indices)
    agent.tools.get_stock_quote = AsyncMock(return_value=quote)
    agent.tools.get_company_info = AsyncMock(return_value=info)
    agent.tools.get_news = AsyncMock(return_value=news if news is not None else {"articles": []})
    agent._llm_call = AsyncMock(side_effect=replies or ["a", "b", "c", "d"])
    return agent


def prompts(agent):
    return [c.kwargs.get("user") or c.args[1] for c in agent._llm_call.call_args_list]


def systems(agent):
    return [c.kwargs.get("system") or c.args[0] for c in agent._llm_call.call_args_list]


# ── step 2: company data ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_step2_without_company_data_does_not_call_the_model():
    agent = make_agent(info=BAD_INFO)
    text = await agent.step2_financial_analysis("Apple Inc", "AAPL")
    assert text.startswith(UNAVAILABLE_PREFIX)
    agent._llm_call.assert_not_awaited()


@pytest.mark.asyncio
async def test_step2_with_company_data_still_calls_the_model():
    agent = make_agent(replies=["fundamentals"])
    assert await agent.step2_financial_analysis("Apple Inc", "AAPL") == "fundamentals"
    agent._llm_call.assert_awaited_once()


# ── step 1: market data ──────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_step1_with_no_quote_and_no_index_does_not_call_the_model():
    agent = make_agent(indices=DOWN_INDICES, quote=BAD_QUOTE)
    text = await agent.step1_market_context("Apple Inc", "AAPL")
    assert text.startswith(UNAVAILABLE_PREFIX)
    agent._llm_call.assert_not_awaited()


@pytest.mark.asyncio
async def test_step1_with_a_quote_but_no_index_still_runs():
    agent = make_agent(indices=DOWN_INDICES, quote=GOOD_QUOTE, replies=["ctx"])
    assert await agent.step1_market_context("Apple Inc", "AAPL") == "ctx"


@pytest.mark.asyncio
async def test_step1_with_an_index_but_no_quote_still_runs():
    agent = make_agent(indices=GOOD_INDICES, quote=BAD_QUOTE, replies=["ctx"])
    assert await agent.step1_market_context("Apple Inc", "AAPL") == "ctx"


@pytest.mark.asyncio
async def test_step1_with_an_empty_overview_but_a_quote_still_runs():
    agent = make_agent(indices={"indices": {}}, quote=GOOD_QUOTE, replies=["ctx"])
    assert await agent.step1_market_context("Apple Inc", "AAPL") == "ctx"


# ── step 3: news ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_failed_news_lookup_is_not_shown_as_an_empty_list():
    agent = make_agent(news={"error": "timeout", "articles": []}, replies=["risks"])
    await agent.step3_risk_assessment("Apple Inc", "AAPL", "analysis")
    (prompt,) = prompts(agent)
    assert NEWS_UNAVAILABLE in prompt
    assert "[]" not in prompt


@pytest.mark.asyncio
async def test_successful_news_is_still_passed_through():
    news = {"articles": [{"title": "Apple faces a probe", "url": "https://example.com/a"}]}
    agent = make_agent(news=news, replies=["risks"])
    await agent.step3_risk_assessment("Apple Inc", "AAPL", "analysis")
    (prompt,) = prompts(agent)
    assert "Apple faces a probe" in prompt and NEWS_UNAVAILABLE not in prompt


@pytest.mark.asyncio
async def test_no_news_found_is_still_an_empty_list_not_a_failure():
    agent = make_agent(news={"articles": []}, replies=["risks"])
    await agent.step3_risk_assessment("Apple Inc", "AAPL", "analysis")
    (prompt,) = prompts(agent)
    assert "[]" in prompt and NEWS_UNAVAILABLE not in prompt


# ── the data rule ────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_data_prompts_tell_the_model_not_to_invent_missing_values():
    agent = make_agent(replies=["a", "b", "c", "d"])
    await agent.research("Apple Inc", "AAPL", "q")
    sys_prompts = systems(agent)
    assert all(DATA_RULE in s for s in sys_prompts[:3])  # steps 1-3 are built from fetched data


# ── whole run ────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_run_with_failed_data_tools_is_reported_incomplete():
    news = {"articles": [{"title": "Zed Corp under investigation", "url": "https://example.com/z"}]}
    agent = make_agent(indices=DOWN_INDICES, quote=BAD_QUOTE, info=BAD_INFO, news=news,
                       replies=["risks only", "thesis"])
    result = await agent.research("Zed Corp", "ZZZZ", "q")
    assert result["complete"] is False
    assert result["failed_steps"] == ["market_context", "financial_analysis"]
    assert result["market_context"].startswith(UNAVAILABLE_PREFIX)
    assert result["financial_analysis"].startswith(UNAVAILABLE_PREFIX)
    assert "Incomplete report" in result["final_report"]
    # the risk step saw the placeholder, not an error notice dressed as analysis
    assert NOT_AVAILABLE in prompts(agent)[0]


@pytest.mark.asyncio
async def test_a_run_where_every_tool_failed_makes_no_model_calls_at_all():
    agent = make_agent(indices=DOWN_INDICES, quote=BAD_QUOTE, info=BAD_INFO,
                       news={"error": "timeout", "articles": []}, replies=[])
    result = await agent.research("Zed Corp", "ZZZZ", "q")
    agent._llm_call.assert_not_awaited()
    assert result["complete"] is False
    assert result["failed_steps"] == ["market_context", "financial_analysis", "risk_assessment", "synthesis"]
    assert result["total_cost_usd"] == 0.0


@pytest.mark.asyncio
async def test_step3_without_analysis_or_news_does_not_call_the_model():
    agent = make_agent(news={"error": "timeout", "articles": []})
    text = await agent.step3_risk_assessment("Zed Corp", "ZZZZ", NOT_AVAILABLE)
    assert text.startswith(UNAVAILABLE_PREFIX)
    agent._llm_call.assert_not_awaited()


@pytest.mark.asyncio
async def test_step3_with_news_but_no_analysis_still_runs():
    news = {"articles": [{"title": "t", "url": "u"}]}
    agent = make_agent(news=news, replies=["risks"])
    assert await agent.step3_risk_assessment("Zed Corp", "ZZZZ", NOT_AVAILABLE) == "risks"


@pytest.mark.asyncio
async def test_step3_with_analysis_but_failed_news_still_runs():
    agent = make_agent(news={"error": "timeout", "articles": []}, replies=["risks"])
    assert await agent.step3_risk_assessment("Zed Corp", "ZZZZ", "solid analysis") == "risks"


@pytest.mark.asyncio
async def test_a_healthy_run_is_unchanged():
    agent = make_agent()
    result = await agent.research("Apple Inc", "AAPL", "q")
    assert result["complete"] is True and result["failed_steps"] == []
    assert agent._llm_call.await_count == 4
