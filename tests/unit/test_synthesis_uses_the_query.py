"""The research query reaches the synthesis prompt, and the last step follows the data rule too."""
from unittest.mock import AsyncMock

import pytest

from src.agents.research import DATA_RULE, FinancialResearchAgent


def make_agent():
    agent = FinancialResearchAgent.__new__(FinancialResearchAgent)
    agent.tools = AsyncMock()
    agent.tools.tool_calls = []
    agent.tools.compute_reproducibility_hash = lambda company, calls: "h"
    agent.tools.get_news = AsyncMock(return_value={"articles": []})
    agent.total_cost = 0.0
    agent.total_tokens = 0
    agent._llm_call = AsyncMock(return_value="out")
    return agent


def parts(agent):
    call = agent._llm_call.call_args
    system = call.kwargs.get("system") or call.args[0]
    user = call.kwargs.get("user") or call.args[1]
    return system, user


@pytest.mark.asyncio
async def test_query_is_in_the_synthesis_prompt():
    agent = make_agent()
    await agent.step4_synthesis("Apple Inc", "AAPL", "m", "f", "r", query="Focus on the debt load")
    assert "Focus on the debt load" in parts(agent)[1]


@pytest.mark.asyncio
async def test_synthesis_system_prompt_carries_the_data_rule():
    agent = make_agent()
    await agent.step4_synthesis("Apple Inc", "AAPL", "m", "f", "r")
    assert DATA_RULE.strip() in parts(agent)[0]


@pytest.mark.asyncio
async def test_no_query_leaves_no_empty_client_asked_line():
    agent = make_agent()
    await agent.step4_synthesis("Apple Inc", "AAPL", "m", "f", "r")
    assert "client asked" not in parts(agent)[1]
    await agent.step4_synthesis("Apple Inc", "AAPL", "m", "f", "r", query="   ")
    assert "client asked" not in parts(agent)[1]


@pytest.mark.asyncio
async def test_research_passes_the_query_through_to_the_synthesis_step():
    agent = make_agent()
    agent.step1_market_context = AsyncMock(return_value="market text")
    agent.step2_financial_analysis = AsyncMock(return_value="financial text")
    agent.step3_risk_assessment = AsyncMock(return_value="risk text")
    agent.step4_synthesis = AsyncMock(return_value="thesis")
    await agent.research("Apple Inc", "AAPL", "Is the dividend safe?")
    assert agent.step4_synthesis.call_args.kwargs["query"] == "Is the dividend safe?"


@pytest.mark.asyncio
async def test_query_in_the_prompt_does_not_break_a_quote_character():
    agent = make_agent()
    await agent.step4_synthesis("Apple Inc", "AAPL", "m", "f", "r", query='What about "services" growth?')
    assert 'What about "services" growth?' in parts(agent)[1]
