"""Exception text from a failed run must not reach clients of the public endpoints."""
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from src.api.routers import research as research_module
from src.api.routers.research import (
    FAILED_STATUS, ResearchRequest, _is_finished, _run_research,
    get_results, get_status, list_reports,
)

SECRET = "https://api.provider.example/v1?key=sk-SECRET-123 returned 401"


async def fail_with(text):
    report_id = str(uuid.uuid4())[:8]
    request = ResearchRequest(company="Apple Inc", symbol="AAPL", query="test")
    fake_agent = MagicMock()
    fake_agent.research = AsyncMock(side_effect=RuntimeError(text))
    with patch("src.api.routers.research.FinancialResearchAgent", return_value=fake_agent):
        await _run_research(report_id, request)
    return report_id


@pytest.mark.asyncio
async def test_status_does_not_expose_the_exception_text():
    report_id = await fail_with(SECRET)
    body = await get_status(report_id)
    assert "sk-SECRET" not in body["status"] and "provider.example" not in body["status"]
    assert body["status"] == FAILED_STATUS


@pytest.mark.asyncio
async def test_results_for_a_failed_report_is_500_without_the_exception_text():
    report_id = await fail_with(SECRET)
    with pytest.raises(HTTPException) as exc:
        await get_results(report_id)
    assert exc.value.status_code == 500
    assert "sk-SECRET" not in exc.value.detail
    assert "failed" in exc.value.detail


@pytest.mark.asyncio
async def test_the_public_report_list_does_not_expose_the_exception_text():
    report_id = await fail_with(SECRET)
    listing = await list_reports()
    entry = next(r for r in listing["reports"] if r["report_id"] == report_id)
    assert "sk-SECRET" not in entry["status"]


def test_the_failed_status_still_counts_as_finished_for_eviction():
    assert _is_finished(FAILED_STATUS)


@pytest.mark.asyncio
async def test_the_error_is_still_logged_for_the_operator():
    with patch.object(research_module.logger, "error") as log_error:
        await fail_with(SECRET)
    assert log_error.call_args.kwargs["error"] == SECRET
