"""Tests for White-Box StrategyDSL and plain-English compiler."""

from tradingai.compiler import compile_rule_based
from tradingai.dsl import StrategyDSL


def test_compile_nifty_it_rsi_ema() -> None:
    prompt = (
        "Buy Nifty IT stocks when RSI(14) is below 35 and price is above 200 EMA, "
        "with 2.5% stop-loss, 9% target, and ₹250000 capital."
    )
    dsl = compile_rule_based(prompt)
    assert isinstance(dsl, StrategyDSL)
    assert dsl.compliance_mode == "white_box_paper_only"
    assert "TCS" in dsl.universe and "INFY" in dsl.universe
    assert dsl.risk.initial_capital == 250_000.0
    assert dsl.risk.stop_loss_pct == 2.5
    assert dsl.risk.take_profit_pct == 9.0
    assert len(dsl.entry_rules) == 2

    audit = dsl.explain()
    assert audit["compliance_mode"] == "white_box_paper_only"
    assert "RSI(14)" in audit["white_box_audit"]["entry_logic"]
    assert "EMA(200)" in audit["white_box_audit"]["entry_logic"]


def test_compile_ma_crossover_and_intraday() -> None:
    prompt = "Intraday strategy on Reliance and TCS: buy when 20 SMA crosses above 50 SMA, SL 1.5%"
    dsl = compile_rule_based(prompt)
    assert dsl.universe == ["RELIANCE", "TCS"]
    assert dsl.risk.product_type == "intraday"
    assert dsl.risk.stop_loss_pct == 1.5
    assert dsl.entry_rules[0].operator == "crosses_above"
