"""Only a bounded number of analyses may run at once; finished ones free their slot."""
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

from src.api.routers import research as research_module
from src.api.routers.research import (
    FAILED_STATUS, ResearchRequest, analyze_company, analyze_sample,
)


@pytest.fixture(autouse=True)
def clean_store(monkeypatch):
    monkeypatch.setattr(research_module, "_report_status", {})
    monkeypatch.setattr(research_module, "_reports", {})
    monkeypatch.setattr(research_module, "MAX_ACTIVE_REPORTS", 2, raising=False)


def request():
    return ResearchRequest(company="Apple Inc", symbol="AAPL", query="test")


@pytest.mark.asyncio
async def test_requests_over_the_cap_get_429_with_retry_after():
    bg = MagicMock()
    await analyze_company(request(), bg)
    await analyze_company(request(), bg)
    with pytest.raises(HTTPException) as exc:
        await analyze_company(request(), bg)
    assert exc.value.status_code == 429
    assert exc.value.headers == {"Retry-After": "30"}
    assert bg.add_task.call_count == 2               # nothing was started for the refused one
    assert len(research_module._report_status) == 2   # and no id was reserved for it


@pytest.mark.asyncio
async def test_the_sample_endpoint_shares_the_cap():
    bg = MagicMock()
    await analyze_company(request(), bg)
    await analyze_sample(bg)
    with pytest.raises(HTTPException) as exc:
        await analyze_sample(bg)
    assert exc.value.status_code == 429


@pytest.mark.asyncio
async def test_running_reports_count_and_finished_ones_do_not():
    bg = MagicMock()
    first = (await analyze_company(request(), bg))["report_id"]
    second = (await analyze_company(request(), bg))["report_id"]
    research_module._report_status[first] = "running"
    with pytest.raises(HTTPException):
        await analyze_company(request(), bg)
    research_module._report_status[first] = "completed"
    research_module._report_status[second] = FAILED_STATUS
    await analyze_company(request(), bg)              # both slots are free again
    await analyze_company(request(), bg)
    with pytest.raises(HTTPException):
        await analyze_company(request(), bg)


@pytest.mark.asyncio
async def test_old_finished_reports_do_not_block_new_ones():
    bg = MagicMock()
    for i in range(50):
        research_module._report_status[f"old{i}"] = "completed"
    result = await analyze_company(request(), bg)
    assert result["status"] == "pending"
