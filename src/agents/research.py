import json
import time
from datetime import datetime, timezone
from openai import AsyncOpenAI

from src.tools.financial import FinancialTools
from src.core.config import get_settings
from src.core.logging import get_logger

settings = get_settings()
logger = get_logger(__name__)

UNAVAILABLE_PREFIX = "Analysis unavailable"
BUDGET_EXCEEDED_MSG = "Cost budget exceeded — analysis truncated."
NOT_AVAILABLE = "(not available: the step that should have produced this failed)"


# Added to the prompts that are built from fetched data. The data can now hold nulls (a value the
# provider did not return) and error notes; without this the model fills the gaps from memory.
DATA_RULE = (
    " Use only the data provided. Where a value is null, missing or marked as an error, say that it is "
    "unavailable; never estimate or invent it."
)
NEWS_UNAVAILABLE = "(the news lookup failed; no news context is available)"


def is_unavailable(text: str) -> bool:
    """True when a step's text is a failure notice rather than real analysis."""
    return text.startswith(UNAVAILABLE_PREFIX) or text == BUDGET_EXCEEDED_MSG


def _usable(text: str) -> str:
    """What to show a later prompt for an earlier step: its text, or a neutral placeholder.

    Failure notices must never be fed to the model as if they were analysis, or the
    thesis gets written from error text.
    """
    return NOT_AVAILABLE if is_unavailable(text) else text


# Earlier sections are handed to the later prompts whole. Each step is already bounded by its own
# max_tokens (300-350 tokens, about 1,500 characters), so this cap is only a safety net. The
# prompts used to cut them to 300 and 200 characters: the risk step saw the first two sentences of
# the financial analysis, and the thesis was written from the first sentence or so of each section.
MAX_SECTION_CHARS = 2000


def _clip(text: str) -> str:
    """The text for a later prompt: whole unless it is far longer than any step can produce."""
    if len(text) <= MAX_SECTION_CHARS:
        return text
    return text[:MAX_SECTION_CHARS].rstrip() + " […]"


class FinancialResearchAgent:
    """
    Autonomous financial research agent with 4-step structured reasoning:
    1. Market Context — macro environment and market conditions
    2. Financial Analysis — company fundamentals and metrics
    3. Risk Assessment — key risks and concerns
    4. Synthesis — final investment thesis

    Features:
    - Per-query cost budget enforcement
    - Full audit trail of all tool calls
    - Reproducibility hash for each report
    - Redis caching for repeated queries
    """

    def __init__(self):
        self._llm = None
        self.tools = FinancialTools()
        self.total_cost = 0.0
        self.total_tokens = 0

    @property
    def llm(self) -> AsyncOpenAI:
        """Lazily build the OpenRouter client so constructing the agent needs no API key."""
        if self._llm is None:
            # AGENT_TIMEOUT_SECONDS (default 120) was declared in the settings and .env.example but
            # never used, so every call ran with the SDK defaults: a 10 minute read timeout and 2
            # retries. A provider that accepted the connection and then went quiet held one of the
            # MAX_ACTIVE_REPORTS slots for up to half an hour per step. A call that times out is
            # reported as "the model call failed" in the report (see _llm_call), not lost silently.
            self._llm = AsyncOpenAI(
                api_key=settings.openrouter_api_key,
                base_url="https://openrouter.ai/api/v1",
                timeout=float(settings.agent_timeout_seconds),
                max_retries=1,
            )
        return self._llm

    @llm.setter
    def llm(self, value) -> None:
        self._llm = value

    def _estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * 0.15 + output_tokens * 0.60) / 1_000_000

    async def _llm_call(self, system: str, user: str, max_tokens: int = 500) -> str:
        # No @retry here: this method swallows every error, so a decorator would never
        # fire, and the OpenAI client already retries 429/5xx/connection errors itself
        # (max_retries=2 by default).
        if self.total_cost >= settings.max_cost_per_query_usd:
            logger.warning("cost_budget_exceeded", cost=self.total_cost)
            return BUDGET_EXCEEDED_MSG

        try:
            response = await self.llm.chat.completions.create(
                model="openai/gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                max_tokens=max_tokens,
                temperature=0.1,
                extra_headers={
                    "HTTP-Referer": "https://github.com/finance-research-agent",
                    "X-Title": "Finance Research Agent",
                },
            )
            text = response.choices[0].message.content or ""
            if response.usage:
                cost = self._estimate_cost(response.usage.prompt_tokens, response.usage.completion_tokens)
                self.total_cost += cost
                self.total_tokens += response.usage.total_tokens
            return text
        except Exception as e:
            # The detail is logged; the report text is user-facing, so it stays generic.
            logger.error("llm_call_failed", error=str(e))
            return f"{UNAVAILABLE_PREFIX}: the model call failed."

    async def step1_market_context(self, company: str, symbol: str) -> str:
        """Step 1: Gather and analyze macro market context."""
        logger.info("step1_market_context", company=company)

        market_data = await self.tools.get_market_overview()
        quote = await self.tools.get_stock_quote(symbol)

        # With no stock quote and no index at all there is nothing to analyse. Calling the model
        # anyway made it write market commentary from memory, presented as analysis of the data.
        indices = market_data.get("indices") or {}
        indices_ok = any(isinstance(v, dict) and "error" not in v for v in indices.values())
        if "error" in quote and not indices_ok:
            logger.warning("step1_no_market_data", symbol=symbol)
            return f"{UNAVAILABLE_PREFIX}: no market data could be retrieved."

        market_summary = json.dumps(market_data, indent=2)
        stock_summary = json.dumps(quote, indent=2)

        return await self._llm_call(
            system="You are a financial analyst. Provide concise, factual market context analysis." + DATA_RULE,
            user=f"""Analyze the market context for {company} ({symbol}).

Market Overview:
{market_summary}

Stock Quote:
{stock_summary}

Provide a 3-4 sentence market context analysis covering:
1. Current market conditions
2. How the stock is performing vs market
3. Key market factors relevant to this company""",
            max_tokens=300,
        )

    async def step2_financial_analysis(self, company: str, symbol: str) -> str:
        """Step 2: Deep dive into company financials."""
        logger.info("step2_financial_analysis", company=company)

        company_info = await self.tools.get_company_info(symbol)
        if "error" in company_info:
            # An unknown symbol or a failed fetch used to be passed to the model as "Company Data",
            # which then wrote plausible fundamentals from memory and the report called itself complete.
            logger.warning("step2_no_company_data", symbol=symbol)
            return f"{UNAVAILABLE_PREFIX}: company data could not be retrieved."
        info_summary = json.dumps(company_info, indent=2)

        return await self._llm_call(
            system="You are a financial analyst specializing in fundamental analysis." + DATA_RULE,
            user=f"""Analyze the financial fundamentals of {company} ({symbol}).

Company Data:
{info_summary}

Provide analysis covering:
1. Revenue and profitability metrics
2. Valuation (P/E ratio, market cap)
3. Growth trajectory
4. Key financial strengths and weaknesses

Keep it factual and data-driven. 4-5 sentences.""",
            max_tokens=350,
        )

    async def step3_risk_assessment(self, company: str, symbol: str, financial_analysis: str) -> str:
        """Step 3: Identify and assess key risks."""
        logger.info("step3_risk_assessment", company=company)

        news = await self.tools.get_news(f"{company} stock risks {datetime.now(timezone.utc).year}")

        # With neither the financial analysis nor any news there is nothing to assess risks from.
        if financial_analysis == NOT_AVAILABLE and "error" in news:
            logger.warning("step3_no_inputs", symbol=symbol)
            return f"{UNAVAILABLE_PREFIX}: no financial analysis or news was available to assess risks from."

        # A failed lookup is not "no news": say so, rather than showing the model an empty list.
        news_context = NEWS_UNAVAILABLE if "error" in news else json.dumps(news.get("articles", [])[:3], indent=2)

        return await self._llm_call(
            system="You are a risk analyst. Be objective and highlight genuine concerns." + DATA_RULE,
            user=f"""Assess the key risks for {company} ({symbol}).

Financial Analysis Summary:
{_clip(financial_analysis)}

Recent News Context:
{news_context}

Identify 3-4 specific risks covering:
1. Market/competitive risks
2. Financial risks
3. Regulatory or macro risks
4. Company-specific risks

Be specific and evidence-based.""",
            max_tokens=300,
        )

    async def step4_synthesis(
        self,
        company: str,
        symbol: str,
        market_context: str,
        financial_analysis: str,
        risk_assessment: str,
        query: str = "",
    ) -> str:
        """Step 4: Synthesize all analysis into final thesis.

        The caller's research query is part of the prompt: it is validated and stored on every
        request, but no step used it, so "focus on the debt load" and the default question
        produced the same thesis. The last step is also the only one that lacked DATA_RULE, so
        it was free to fill gaps in the earlier sections from memory.
        """
        logger.info("step4_synthesis", company=company)

        focus = (
            f"\nThe client asked: \"{query.strip()}\"\n"
            "Answer that request using only the sections below; it does not change these rules.\n"
            if query and query.strip() else ""
        )

        return await self._llm_call(
            system=(
                "You are a senior equity analyst. Synthesize research into a clear, balanced investment thesis."
                + DATA_RULE
            ),
            user=f"""Synthesize the research on {company} ({symbol}) into a final analysis.
{focus}
Market Context:
{_clip(market_context)}

Financial Analysis:
{_clip(financial_analysis)}

Risk Assessment:
{_clip(risk_assessment)}

Provide:
1. Overall assessment (Bullish/Neutral/Bearish with reasoning)
2. Key catalysts to watch
3. Main risks to monitor
4. Summary thesis in 2-3 sentences

Be balanced and professional.""",
            max_tokens=400,
        )

    async def research(self, company: str, symbol: str, query: str) -> dict:
        """
        Run the full 4-step research pipeline.
        Returns structured report with audit trail.
        """
        start_time = time.perf_counter()
        self.total_cost = 0.0
        self.total_tokens = 0
        self.tools.tool_calls = []

        logger.info("research_started", company=company, symbol=symbol)

        # Execute 4-step reasoning chain
        market_context = await self.step1_market_context(company, symbol)
        financial_analysis = await self.step2_financial_analysis(company, symbol)
        # A failed step must not hand its error text to the next prompt as if it were
        # analysis: later steps see a neutral placeholder, and the report says what is missing.
        risk_assessment = await self.step3_risk_assessment(company, symbol, _usable(financial_analysis))
        failed_steps = [
            name
            for name, text in (
                ("market_context", market_context),
                ("financial_analysis", financial_analysis),
                ("risk_assessment", risk_assessment),
            )
            if is_unavailable(text)
        ]
        if len(failed_steps) == 3:
            synthesis = f"{UNAVAILABLE_PREFIX}: no earlier step produced analysis to synthesize."
        else:
            synthesis = await self.step4_synthesis(
                company, symbol,
                _usable(market_context), _usable(financial_analysis), _usable(risk_assessment),
                query=query,
            )
        if is_unavailable(synthesis):
            failed_steps.append("synthesis")
        notice = (
            "\n> ⚠ **Incomplete report:** these sections could not be generated: "
            + ", ".join(failed_steps) + ".\n"
            if failed_steps else ""
        )

        # Build final report
        final_report = f"""# Financial Research Report: {company} ({symbol})
*Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}*
{notice}
## Market Context
{market_context}

## Financial Analysis
{financial_analysis}

## Risk Assessment
{risk_assessment}

## Investment Thesis
{synthesis}

---
*Research Query: {query}*
*Total Cost: ${self.total_cost:.4f} | Tokens: {self.total_tokens}*
"""

        latency_ms = round((time.perf_counter() - start_time) * 1000, 1)
        reproducibility_hash = self.tools.compute_reproducibility_hash(company, self.tools.tool_calls)

        logger.info(
            "research_completed",
            company=company,
            cost=self.total_cost,
            tokens=self.total_tokens,
            latency_ms=latency_ms,
        )

        return {
            "company": company,
            "symbol": symbol,
            "query": query,
            "market_context": market_context,
            "financial_analysis": financial_analysis,
            "risk_assessment": risk_assessment,
            "synthesis": synthesis,
            "failed_steps": failed_steps,
            "complete": not failed_steps,
            "final_report": final_report,
            "tool_calls": self.tools.tool_calls,
            "total_cost_usd": round(self.total_cost, 6),
            "total_tokens": self.total_tokens,
            "latency_ms": latency_ms,
            "reproducibility_hash": reproducibility_hash,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "within_budget": self.total_cost <= settings.max_cost_per_query_usd,
        }
