"""Later steps are written from the whole earlier sections, not their first 200-300 characters."""
from unittest.mock import AsyncMock

import pytest

from src.agents.research import (
    MAX_SECTION_CHARS, NOT_AVAILABLE, FinancialResearchAgent, _clip,
)

MARKET = ("Markets are mixed today with the S&P 500 slightly higher and the Dow flat. "
          "The stock is up about 1% against an index that is nearly unchanged. "
          "Rate expectations continue to weigh on large-cap technology valuations. "
          "MARKET-LAST: a sector rotation out of mega-cap growth is the main factor to watch.")
FINANCIAL = ("Revenue growth is modest and profit margins are healthy at the company level. "
             "Return on equity is strong and beta is close to one for the period shown. "
             "The forward P/E is above the sector average and market capitalisation is very large. "
             "Free cash flow is positive and the balance sheet carries more cash than debt overall. "
             "FINANCIAL-LAST: valuation looks stretched relative to the growth shown.")
RISK = ("Competition in the core product line is intensifying across several regions. "
        "Regulatory scrutiny of the platform business could affect margins over time. "
        "Currency swings and slower consumer spending are macro risks worth tracking here. "
        "RISK-LAST: concentration of revenue in one product line is the main company risk.")


def make_agent():
    agent = FinancialResearchAgent.__new__(FinancialResearchAgent)
    agent.tools = AsyncMock()
    agent.tools.get_news = AsyncMock(return_value={"articles": []})
    agent._llm_call = AsyncMock(return_value="out")
    return agent


def prompt_of(agent):
    call = agent._llm_call.call_args
    return call.kwargs.get("user") or call.args[1]


def test_the_marker_sentences_sit_beyond_the_old_cut_offs():
    # old limits: 200 characters per section in the synthesis prompt, 300 for the risk prompt
    assert MARKET.index("MARKET-LAST") > 200
    assert FINANCIAL.index("FINANCIAL-LAST") > 300
    assert RISK.index("RISK-LAST") > 200


@pytest.mark.asyncio
async def test_synthesis_prompt_contains_the_end_of_every_section():
    agent = make_agent()
    await agent.step4_synthesis("Apple Inc", "AAPL", MARKET, FINANCIAL, RISK)
    prompt = prompt_of(agent)
    for marker in ("MARKET-LAST", "FINANCIAL-LAST", "RISK-LAST"):
        assert marker in prompt


@pytest.mark.asyncio
async def test_risk_prompt_contains_the_end_of_the_financial_analysis():
    agent = make_agent()
    await agent.step3_risk_assessment("Apple Inc", "AAPL", FINANCIAL)
    assert "FINANCIAL-LAST" in prompt_of(agent)


@pytest.mark.asyncio
async def test_whole_pipeline_passes_each_step_output_to_the_next_unshortened():
    agent = FinancialResearchAgent()
    agent.tools.get_market_overview = AsyncMock(return_value={"indices": {"S&P 500": {"price": 1.0, "change_pct": 0.1}}})
    agent.tools.get_stock_quote = AsyncMock(return_value={"symbol": "AAPL", "price": 190.0})
    agent.tools.get_company_info = AsyncMock(return_value={"symbol": "AAPL", "sector": "Technology"})
    agent.tools.get_news = AsyncMock(return_value={"articles": [{"title": "t", "url": "u"}]})
    agent._llm_call = AsyncMock(side_effect=[MARKET, FINANCIAL, RISK, "the thesis"])

    report = await agent.research("Apple Inc", "AAPL", "outlook")

    risk_prompt = agent._llm_call.call_args_list[2].kwargs["user"]
    synthesis_prompt = agent._llm_call.call_args_list[3].kwargs["user"]
    assert "FINANCIAL-LAST" in risk_prompt
    assert all(m in synthesis_prompt for m in ("MARKET-LAST", "FINANCIAL-LAST", "RISK-LAST"))
    assert report["synthesis"] == "the thesis" and report["complete"] is True


def test_clip_keeps_normal_text_and_bounds_absurd_text():
    assert _clip(FINANCIAL) == FINANCIAL
    assert _clip("a" * MAX_SECTION_CHARS) == "a" * MAX_SECTION_CHARS
    clipped = _clip("word " * 2000)
    assert len(clipped) <= MAX_SECTION_CHARS + len(" […]")
    assert clipped.endswith("[…]")


def test_a_step_cannot_exceed_the_cap_in_practice():
    # max_tokens is at most 350 for these steps; even at 4 characters a token that is 1,400.
    assert 350 * 4 < MAX_SECTION_CHARS


@pytest.mark.asyncio
async def test_failure_placeholders_pass_through_unchanged():
    agent = make_agent()
    await agent.step4_synthesis("Apple Inc", "AAPL", NOT_AVAILABLE, FINANCIAL, NOT_AVAILABLE)
    assert prompt_of(agent).count(NOT_AVAILABLE) == 2
