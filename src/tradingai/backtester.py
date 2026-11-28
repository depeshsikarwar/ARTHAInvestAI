"""Deterministic, Indian-cost-aware event-driven backtester with OOS validation & reproducibility."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

from tradingai.costs import compute_trade_costs
from tradingai.data import MarketDataService
from tradingai.dsl import StrategyDSL
from tradingai.indicators import evaluate_condition

ENGINE_VERSION = "artha-bt-0.2.0"


@dataclass
class TradeRecord:
    symbol: str
    entry_date: str
    exit_date: str
    quantity: int
    entry_price: float
    exit_price: float
    gross_pnl: float
    charges: float
    net_pnl: float
    return_pct: float
    exit_reason: str


def _max_streaks(trades: list[TradeRecord]) -> tuple[int, int]:
    max_w = max_l = cur_w = cur_l = 0
    for t in trades:
        if t.net_pnl > 0:
            cur_w += 1
            cur_l = 0
            max_w = max(max_w, cur_w)
        else:
            cur_l += 1
            cur_w = 0
            max_l = max(max_l, cur_l)
    return max_w, max_l


def _compute_metrics(
    equity_curve: list[dict[str, Any]],
    trades: list[TradeRecord],
    initial_capital: float,
    benchmark_return_pct: float = 0.0,
) -> dict[str, Any]:
    if not equity_curve:
        return {
            "initial_capital": initial_capital,
            "final_equity": initial_capital,
            "total_return_pct": 0.0,
            "benchmark_return_pct": benchmark_return_pct,
            "cagr_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "profit_factor": 0.0,
            "total_trades": 0,
            "win_rate_pct": 0.0,
            "avg_win_inr": 0.0,
            "avg_loss_inr": 0.0,
            "max_consecutive_wins": 0,
            "max_consecutive_losses": 0,
            "total_charges": 0.0,
        }

    eq_series = pd.Series([p["equity"] for p in equity_curve], dtype=float)
    final_equity = float(eq_series.iloc[-1])
    total_return_pct = ((final_equity / initial_capital) - 1.0) * 100.0

    n_days = max(len(eq_series), 1)
    years = max(n_days / 252.0, 1.0 / 252.0)
    cagr_pct = ((final_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0

    rolling_max = eq_series.cummax()
    drawdowns = ((eq_series - rolling_max) / rolling_max) * 100.0
    max_drawdown_pct = float(abs(drawdowns.min()))

    daily_rets = eq_series.pct_change().dropna()
    sharpe = 0.0
    sortino = 0.0
    if len(daily_rets) > 1 and daily_rets.std() > 0:
        sharpe = float((daily_rets.mean() / daily_rets.std()) * np.sqrt(252.0))
        downside = daily_rets[daily_rets < 0]
        if len(downside) > 0 and downside.std() > 0:
            sortino = float((daily_rets.mean() / downside.std()) * np.sqrt(252.0))

    wins = [t.net_pnl for t in trades if t.net_pnl > 0]
    losses = [t.net_pnl for t in trades if t.net_pnl <= 0]
    win_rate = (len(wins) / len(trades) * 100.0) if trades else 0.0
    gross_wins = sum(wins)
    gross_losses = abs(sum(losses))
    profit_factor = (gross_wins / gross_losses) if gross_losses > 0 else (float(len(wins)) if wins else 0.0)
    avg_win = (gross_wins / len(wins)) if wins else 0.0
    avg_loss = (sum(losses) / len(losses)) if losses else 0.0
    max_cw, max_cl = _max_streaks(trades)
    total_charges = sum(t.charges for t in trades)

    return {
        "initial_capital": round(initial_capital, 2),
        "final_equity": round(final_equity, 2),
        "total_return_pct": round(total_return_pct, 2),
        "benchmark_return_pct": round(benchmark_return_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "profit_factor": round(profit_factor, 2),
        "total_trades": len(trades),
        "win_rate_pct": round(win_rate, 2),
        "avg_win_inr": round(avg_win, 2),
        "avg_loss_inr": round(avg_loss, 2),
        "max_consecutive_wins": max_cw,
        "max_consecutive_losses": max_cl,
        "total_charges": round(total_charges, 2),
    }


def _simulate_universe(
    strategy: StrategyDSL,
    market_data: dict[str, pd.DataFrame],
    slippage_bps: float,
) -> dict[str, Any]:
    entry_signals: dict[str, pd.Series] = {}
    exit_signals: dict[str, pd.Series] = {}

    for sym, df in market_data.items():
        if strategy.entry_logic == "OR":
            ent = pd.Series(False, index=df.index)
            for cond in strategy.entry_rules:
                ent = ent | evaluate_condition(df, cond)
        else:
            ent = pd.Series(True, index=df.index)
            for cond in strategy.entry_rules:
                ent = ent & evaluate_condition(df, cond)
        entry_signals[sym] = ent

        if strategy.exit_rules:
            ex = pd.Series(False, index=df.index)
            for cond in strategy.exit_rules:
                ex = ex | evaluate_condition(df, cond)
            exit_signals[sym] = ex
        else:
            exit_signals[sym] = pd.Series(False, index=df.index)

    all_dates = sorted({d for df in market_data.values() for d in df["date"].tolist()})
    indexed_data = {sym: df.set_index("date") for sym, df in market_data.items()}
    indexed_entry = {sym: pd.Series(entry_signals[sym].values, index=market_data[sym]["date"]) for sym in market_data}
    indexed_exit = {sym: pd.Series(exit_signals[sym].values, index=market_data[sym]["date"]) for sym in market_data}

    # Equal-weight buy-and-hold benchmark across universe
    bench_rets = []
    for df in market_data.values():
        if len(df) >= 2 and float(df["close"].iloc[0]) > 0:
            bench_rets.append(((float(df["close"].iloc[-1]) / float(df["close"].iloc[0])) - 1.0) * 100.0)
    benchmark_return_pct = float(np.mean(bench_rets)) if bench_rets else 0.0

    cash = float(strategy.risk.initial_capital)
    positions: dict[str, dict[str, Any]] = {}
    trades: list[TradeRecord] = []
    equity_curve: list[dict[str, Any]] = []
    slip = slippage_bps / 10_000.0

    for i in range(1, len(all_dates)):
        prev_date = all_dates[i - 1]
        cur_date = all_dates[i]

        for sym in list(positions.keys()):
            if cur_date not in indexed_data[sym].index:
                continue
            bar = indexed_data[sym].loc[cur_date]
            pos = positions[sym]
            exit_price: float | None = None
            reason = ""

            if float(bar["low"]) <= pos["stop_loss"]:
                exit_price = min(float(bar["open"]), pos["stop_loss"]) * (1.0 - slip)
                reason = "STOP_LOSS"
            elif float(bar["high"]) >= pos["take_profit"]:
                exit_price = max(float(bar["open"]), pos["take_profit"]) * (1.0 - slip)
                reason = "TAKE_PROFIT"
            elif prev_date in indexed_exit[sym].index and bool(indexed_exit[sym].loc[prev_date]):
                exit_price = float(bar["open"]) * (1.0 - slip)
                reason = "SIGNAL_EXIT"

            if exit_price is not None:
                qty = pos["quantity"]
                sell_costs = compute_trade_costs("SELL", qty, exit_price, strategy.risk.product_type)
                gross = (exit_price - pos["entry_price"]) * qty
                total_charges = pos["buy_charges"] + sell_costs.total
                net = gross - total_charges
                cash += qty * exit_price - sell_costs.total

                trades.append(
                    TradeRecord(
                        symbol=sym,
                        entry_date=pos["entry_date"],
                        exit_date=cur_date,
                        quantity=qty,
                        entry_price=round(pos["entry_price"], 2),
                        exit_price=round(exit_price, 2),
                        gross_pnl=round(gross, 2),
                        charges=round(total_charges, 2),
                        net_pnl=round(net, 2),
                        return_pct=round(((exit_price / pos["entry_price"]) - 1.0) * 100.0, 2),
                        exit_reason=reason,
                    )
                )
                del positions[sym]

        mtm_value = sum(
            pos["quantity"]
            * float(
                indexed_data[sym].loc[cur_date]["close"]
                if cur_date in indexed_data[sym].index
                else pos["last_close"]
            )
            for sym, pos in positions.items()
        )
        cur_equity = cash + mtm_value

        for sym in strategy.universe:
            if sym in positions or sym not in indexed_data:
                continue
            if len(positions) >= strategy.risk.max_open_positions:
                break
            if prev_date not in indexed_entry[sym].index or cur_date not in indexed_data[sym].index:
                continue
            if not bool(indexed_entry[sym].loc[prev_date]):
                continue

            entry_px = float(indexed_data[sym].loc[cur_date]["open"]) * (1.0 + slip)
            if entry_px <= 0:
                continue

            risk_budget = cur_equity * (strategy.risk.risk_per_trade_pct / 100.0)
            stop_dist = entry_px * (strategy.risk.stop_loss_pct / 100.0)
            qty_by_risk = int(risk_budget / max(stop_dist, 0.01))
            max_notional = min(cur_equity * (strategy.risk.max_position_pct / 100.0), cash * 0.98)
            qty_by_cap = int(max_notional / entry_px)
            qty = min(qty_by_risk, qty_by_cap)

            if qty <= 0:
                continue

            buy_costs = compute_trade_costs("BUY", qty, entry_px, strategy.risk.product_type)
            total_outflow = qty * entry_px + buy_costs.total
            if total_outflow > cash:
                continue

            cash -= total_outflow
            positions[sym] = {
                "entry_date": cur_date,
                "entry_price": entry_px,
                "quantity": qty,
                "stop_loss": entry_px * (1.0 - strategy.risk.stop_loss_pct / 100.0),
                "take_profit": entry_px * (1.0 + strategy.risk.take_profit_pct / 100.0),
                "buy_charges": buy_costs.total,
                "last_close": float(indexed_data[sym].loc[cur_date]["close"]),
            }

        mtm_end = 0.0
        for sym, pos in positions.items():
            if cur_date in indexed_data[sym].index:
                pos["last_close"] = float(indexed_data[sym].loc[cur_date]["close"])
            mtm_end += pos["quantity"] * pos["last_close"]

        equity_curve.append({"date": cur_date, "equity": round(cash + mtm_end, 2)})

    metrics = _compute_metrics(equity_curve, trades, strategy.risk.initial_capital, benchmark_return_pct)
    return {"metrics": metrics, "equity_curve": equity_curve, "trades": [asdict(t) for t in trades]}


def run_backtest(
    strategy: StrategyDSL,
    data_service: MarketDataService,
    start: str | None = None,
    end: str | None = None,
    slippage_bps: float = 5.0,
) -> dict[str, Any]:
    """Run a deterministic next-bar-open backtest with Indian costs & reproducibility metadata."""
    market_data: dict[str, pd.DataFrame] = {}
    for sym in strategy.universe:
        df = data_service.get_ohlcv(sym, start=start, end=end)
        if df.empty or len(df) < 30:
            continue
        market_data[sym] = df.reset_index(drop=True)

    if not market_data:
        raise ValueError("No market data available for any symbol in the strategy universe.")

    sim = _simulate_universe(strategy, market_data, slippage_bps=slippage_bps)
    params_hash = hashlib.sha256(
        json.dumps(strategy.model_dump(), sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    dataset_id = f"nse:{','.join(sorted(market_data.keys()))}:{start or 'auto'}:{end or 'auto'}"

    return {
        "strategy_name": strategy.name,
        "audit": strategy.explain(),
        "reproducibility": {
            "engine_version": ENGINE_VERSION,
            "dataset_id": dataset_id,
            "parameters_hash": params_hash,
            "run_timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "execution_assumptions": {
                "fill_model": "next_bar_open",
                "slippage_bps": slippage_bps,
                "product_type": strategy.risk.product_type,
                "disclaimer": "Historical simulation only. Past performance does not guarantee future returns.",
            },
        },
        **sim,
    }


def run_walk_forward_validation(
    strategy: StrategyDSL,
    data_service: MarketDataService,
    train_ratio: float = 0.7,
    slippage_bps: float = 5.0,
) -> dict[str, Any]:
    """Split historical data into In-Sample (train) and Out-of-Sample (test) periods."""
    in_sample: dict[str, pd.DataFrame] = {}
    out_of_sample: dict[str, pd.DataFrame] = {}

    for sym in strategy.universe:
        df = data_service.get_ohlcv(sym)
        if df.empty or len(df) < 80:
            continue
        split_idx = int(len(df) * train_ratio)
        in_sample[sym] = df.iloc[:split_idx].reset_index(drop=True)
        out_of_sample[sym] = df.iloc[split_idx:].reset_index(drop=True)

    if not in_sample or not out_of_sample:
        return {"available": False, "reason": "Insufficient history for 70/30 out-of-sample split."}

    is_res = _simulate_universe(strategy, in_sample, slippage_bps=slippage_bps)
    oos_res = _simulate_universe(strategy, out_of_sample, slippage_bps=slippage_bps)
    return {
        "available": True,
        "train_ratio": train_ratio,
        "in_sample_metrics": is_res["metrics"],
        "out_of_sample_metrics": oos_res["metrics"],
    }
