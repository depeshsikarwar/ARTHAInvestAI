"""Tests for Indian statutory costs and deterministic backtester."""

from pathlib import Path

from tradingai.backtester import run_backtest
from tradingai.compiler import compile_rule_based
from tradingai.costs import compute_trade_costs
from tradingai.data import MarketDataService


def test_indian_cost_model_delivery_vs_intraday() -> None:
    deliv_buy = compute_trade_costs("BUY", 100, 1000.0, "delivery")
    assert deliv_buy.brokerage == 0.0
    assert deliv_buy.stt == 100.0  # 0.1% of 1,00,000
    assert deliv_buy.stamp_duty == 15.0  # 0.015% of 1,00,000
    assert deliv_buy.total > 115.0

    intra_sell = compute_trade_costs("SELL", 100, 1000.0, "intraday")
    assert intra_sell.brokerage == 20.0  # capped at ₹20
    assert intra_sell.stt == 25.0  # 0.025% of 1,00,000
    assert intra_sell.stamp_duty == 0.0  # no stamp duty on sell


def test_backtest_deterministic_offline(tmp_path: Path) -> None:
    data_svc = MarketDataService(db_path=tmp_path / "cache.duckdb", allow_network=False)
    dsl = compile_rule_based(
        "Buy Reliance and TCS when RSI(14) is below 45 and price is above 20 EMA, 3% SL, 6% target."
    )
    result = run_backtest(dsl, data_svc, start="2024-01-01", end="2025-12-31")

    assert result["metrics"]["initial_capital"] == 100_000.0
    assert len(result["equity_curve"]) > 100
    assert result["metrics"]["total_trades"] > 0
    assert result["metrics"]["total_charges"] > 0
