"""The reproducibility hash must change when what the tools were asked or returned changes."""
from src.tools.financial import FinancialTools


def run(*calls):
    tools = FinancialTools()
    for tool, params, result in calls:
        tools._log_tool_call(tool, params, result)
    return tools, tools.compute_reproducibility_hash("Apple Inc", tools.tool_calls)


QUOTE = ("get_stock_quote", {"symbol": "AAPL"}, {"symbol": "AAPL", "price": 190.0})


def test_same_calls_and_data_give_the_same_hash():
    assert run(QUOTE)[1] == run(QUOTE)[1]


def test_a_different_price_changes_the_hash():
    other = ("get_stock_quote", {"symbol": "AAPL"}, {"symbol": "AAPL", "price": 191.0})
    assert run(QUOTE)[1] != run(other)[1]


def test_a_different_symbol_changes_the_hash():
    other = ("get_stock_quote", {"symbol": "MSFT"}, {"symbol": "AAPL", "price": 190.0})
    assert run(QUOTE)[1] != run(other)[1]


def test_a_change_beyond_the_200_character_summary_is_still_caught():
    long_a = {"description": "x" * 500, "pe_ratio": 20.0}
    long_b = {"description": "x" * 500, "pe_ratio": 35.0}
    a = run(("get_company_info", {"symbol": "AAPL"}, long_a))
    b = run(("get_company_info", {"symbol": "AAPL"}, long_b))
    assert a[0].tool_calls[0]["result_summary"] == b[0].tool_calls[0]["result_summary"]
    assert a[1] != b[1]


def test_a_result_timestamp_does_not_change_the_hash():
    a = run(("get_market_overview", {}, {"indices": {"S&P": 1}, "timestamp": "2026-01-01T00:00:00"}))
    b = run(("get_market_overview", {}, {"indices": {"S&P": 1}, "timestamp": "2026-01-01T09:30:00"}))
    assert a[1] == b[1]


def test_the_digest_is_recorded_in_the_audit_trail():
    tools, _ = run(QUOTE)
    assert len(tools.tool_calls[0]["result_sha256"]) == 16


def test_old_style_entries_without_a_digest_still_hash():
    tools = FinancialTools()
    legacy = [{"tool": "get_stock_quote", "params": {}, "result_summary": "", "timestamp": "t"}]
    assert len(tools.compute_reproducibility_hash("Apple Inc", legacy)) == 16
