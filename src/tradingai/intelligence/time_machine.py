"""AI Time Machine: Historical strategy backtest + 10,000-path Monte Carlo simulation."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from tradingai.backtester import run_backtest
from tradingai.data import MarketDataService
from tradingai.dsl import Condition, IndicatorSpec, RiskConfig, StrategyDSL


def _preset_strategy(symbol: str, style: Literal["breakout", "momentum", "reversal"], capital: float) -> StrategyDSL:
    sym = symbol.strip().upper()
    if style == "breakout":
        entry = [Condition(left=IndicatorSpec(name="close"), operator=">", right=IndicatorSpec(name="sma", period=20))]
        exit_r = [Condition(left=IndicatorSpec(name="close"), operator="<", right=IndicatorSpec(name="sma", period=10))]
    elif style == "reversal":
        entry = [Condition(left=IndicatorSpec(name="rsi", period=14), operator="<", right=35.0)]
        exit_r = [Condition(left=IndicatorSpec(name="rsi", period=14), operator=">", right=65.0)]
    else:
        entry = [
            Condition(left=IndicatorSpec(name="ema", period=20), operator=">", right=IndicatorSpec(name="ema", period=50)),
            Condition(left=IndicatorSpec(name="rsi", period=14), operator="<", right=68.0),
        ]
        exit_r = [Condition(left=IndicatorSpec(name="ema", period=20), operator="<", right=IndicatorSpec(name="ema", period=50))]

    return StrategyDSL(
        name=f"TimeMachine {style.title()} ({sym})",
        universe=[sym],
        entry_rules=entry,
        exit_rules=exit_r,
        risk=RiskConfig(initial_capital=capital, stop_loss_pct=3.0, take_profit_pct=8.0),
    )


def run_time_machine(
    symbol: str,
    data_service: MarketDataService,
    style: Literal["breakout", "momentum", "reversal"] = "momentum",
    capital: float = 100_000.0,
    monte_carlo_paths: int = 10_000,
) -> dict[str, Any]:
    """Run historical backtest without look-ahead bias + 10,000 Monte Carlo bootstrap paths."""
    dsl = _preset_strategy(symbol, style, capital)
    bt = run_backtest(dsl, data_service)

    eq = np.array([p["equity"] for p in bt["equity_curve"]], dtype=float)
    daily_rets = np.diff(eq) / np.maximum(eq[:-1], 1.0) if len(eq) > 1 else np.array([0.0])

    # Vectorized 10,000-path Monte Carlo bootstrap over 60 trading days (clearly labeled as simulation)
    rng = np.random.default_rng(42)
    horizon_days = min(60, max(len(daily_rets), 20))
    sampled = rng.choice(daily_rets, size=(monte_carlo_paths, horizon_days), replace=True)
    path_equities = capital * np.cumprod(1.0 + sampled, axis=1)
    ending_vals = path_equities[:, -1]

    running_peaks = np.maximum.accumulate(path_equities, axis=1)
    path_dds = np.max((running_peaks - path_equities) / np.maximum(running_peaks, 1.0), axis=1) * 100.0

    trades = bt["trades"]
    wins = [t["net_pnl"] for t in trades if t["net_pnl"] > 0]
    losses = [t["net_pnl"] for t in trades if t["net_pnl"] <= 0]
    win_prob = (len(wins) / len(trades)) if trades else 0.0
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    expectancy = round(win_prob * avg_win + (1.0 - win_prob) * avg_loss, 2)

    return {
        "symbol": symbol.strip().upper(),
        "style": style,
        "historical_backtest": {
            "metrics": {**bt["metrics"], "expectancy_inr": expectancy},
            "equity_curve": bt["equity_curve"],
            "trades_count": len(trades),
            "reproducibility": bt["reproducibility"],
        },
        "monte_carlo_simulation": {
            "paths_simulated": monte_carlo_paths,
            "horizon_days": horizon_days,
            "p5_worst_case_equity": round(float(np.percentile(ending_vals, 5)), 2),
            "p50_median_equity": round(float(np.percentile(ending_vals, 50)), 2),
            "p95_best_case_equity": round(float(np.percentile(ending_vals, 95)), 2),
            "prob_profit_pct": round(float(np.mean(ending_vals > capital) * 100.0), 2),
            "p95_max_drawdown_pct": round(float(np.percentile(path_dds, 95)), 2),
            "label": "SIMULATED MONTE CARLO DISTRIBUTION — NOT A PREDICTION",
        },
    }
