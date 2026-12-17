"""AI Entry Planner & Exit Planner using deterministic technicals and candlestick analysis."""

from __future__ import annotations

from typing import Any

import pandas as pd

from tradingai.data import MarketDataService
from tradingai.dsl import IndicatorSpec
from tradingai.indicators import compute_indicator


def _detect_candlestick(df: pd.DataFrame) -> str:
    if len(df) < 2:
        return "Insufficient bars"
    cur = df.iloc[-1]
    prev = df.iloc[-2]
    o, h, l, c = float(cur["open"]), float(cur["high"]), float(cur["low"]), float(cur["close"])
    po, pc = float(prev["open"]), float(prev["close"])
    body = abs(c - o)
    rng = max(h - l, 0.01)
    lower_wick = min(o, c) - l
    upper_wick = h - max(o, c)

    if body / rng < 0.12:
        return "Doji (Indecision candle)"
    if lower_wick > 2.0 * body and upper_wick < body:
        return "Hammer / Pin Bar (Lower-wick rejection)"
    if upper_wick > 2.0 * body and lower_wick < body:
        return "Shooting Star (Upper-wick rejection)"
    if c > o and pc < po and c >= po and o <= pc:
        return "Bullish Engulfing"
    if c < o and pc > po and c <= po and o >= pc:
        return "Bearish Engulfing"
    return "Bullish Candle" if c >= o else "Bearish Candle"


def _currency_for_symbol(sym: str) -> tuple[str, str]:
    s = sym.upper()
    if s in {"AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "TSLA", "META", "AMD", "NFLX", "SPY", "QQQ"} or s.endswith("-USD") or s.endswith("=F"):
        return "USD", "$"
    if s.endswith("=X"):
        return "FX", ""
    return "INR", "₹"


def build_entry_plan(symbol: str, data_service: MarketDataService) -> dict[str, Any]:
    """Generate a structured, deterministic Entry Plan (never guarantees profit)."""
    sym = symbol.strip().upper()
    df = data_service.get_ohlcv(sym)
    if df.empty or len(df) < 30:
        raise ValueError(f"Insufficient historical data to build entry plan for {sym}.")
    currency, curr_sym = _currency_for_symbol(sym)
    is_live = data_service.get_source(sym) == "yahoo_realtime"

    df = df.reset_index(drop=True)
    last_close = float(df["close"].iloc[-1])
    ema20 = float(compute_indicator(df, IndicatorSpec(name="ema", period=20)).iloc[-1])
    ema50 = float(compute_indicator(df, IndicatorSpec(name="ema", period=50)).iloc[-1])
    sma200 = float(compute_indicator(df, IndicatorSpec(name="sma", period=200)).iloc[-1]) if len(df) >= 200 else ema50
    rsi14 = float(compute_indicator(df, IndicatorSpec(name="rsi", period=14)).iloc[-1])
    macd = float(compute_indicator(df, IndicatorSpec(name="macd")).iloc[-1])
    macd_sig = float(compute_indicator(df, IndicatorSpec(name="macd_signal")).iloc[-1])
    atr14 = float(compute_indicator(df, IndicatorSpec(name="atr", period=14)).iloc[-1])

    typical = (df["high"].astype(float) + df["low"].astype(float) + df["close"].astype(float)) / 3.0
    vol = df["volume"].astype(float).replace(0.0, 1.0)
    vwap20 = float((typical * vol).tail(20).sum() / vol.tail(20).sum())

    swing_low = float(df["low"].tail(10).min())
    entry_low = round(max(min(last_close, ema20) - 0.25 * atr14, swing_low), 2)
    entry_high = round(last_close + 0.15 * atr14, 2)
    stop_loss = round(max(min(entry_low - 1.2 * atr14, swing_low * 0.995), 0.01), 2)
    risk_per_share = max(entry_high - stop_loss, 0.01)

    t1 = round(entry_high + 1.5 * risk_per_share, 2)
    t2 = round(entry_high + 2.5 * risk_per_share, 2)
    t3 = round(entry_high + 3.5 * risk_per_share, 2)
    candle = _detect_candlestick(df)

    bias = "BULLISH" if (last_close > ema20 and macd > macd_sig) else ("OVERSOLD_WATCH" if rsi14 < 35 else "NEUTRAL_CAUTIOUS")

    return {
        "symbol": sym,
        "currency": currency,
        "data_freshness": "Live Online Open-Source Feed (Yahoo Finance)" if is_live else "End-of-day / Cached bars",
        "as_of": str(df["date"].iloc[-1]),
        "latest_price": round(last_close, 2),
        "bias": bias,
        "candlestick_pattern": candle,
        "indicators": {
            "ema_20": round(ema20, 2),
            "ema_50": round(ema50, 2),
            "sma_200": round(sma200, 2),
            "rsi_14": round(rsi14, 2),
            "macd": round(macd, 2),
            "macd_signal": round(macd_sig, 2),
            "vwap_20": round(vwap20, 2),
            "atr_14": round(atr14, 2),
        },
        "entry_zone": {"low": entry_low, "high": entry_high},
        "stop_loss": stop_loss,
        "targets": {"target_1": t1, "target_2": t2, "target_3": t3},
        "invalidation": f"Setup is invalidated if price closes below {curr_sym}{stop_loss:.2f} (10-day swing low / ATR buffer).",
        "reasoning": [
            f"Entry zone ({curr_sym}{entry_low}–{curr_sym}{entry_high}) anchors around latest close ({curr_sym}{last_close:.2f}) and 20 EMA ({curr_sym}{ema20:.2f}).",
            f"Stop-loss ({curr_sym}{stop_loss}) is placed 1.2x ATR ({atr14:.2f}) below support to avoid normal noise.",
            f"Targets are scaled at 1.5R ({curr_sym}{t1}), 2.5R ({curr_sym}{t2}), and 3.5R ({curr_sym}{t3}).",
        ],
        "disclaimer": "Calculated technical levels only. Not a guarantee of profit or trade recommendation.",
    }


def build_exit_plan(
    symbol: str,
    entry_price: float,
    data_service: MarketDataService,
) -> dict[str, Any]:
    """Calculate deterministic stop-loss, ATR trailing stop, targets, R:R, and scenario analysis."""
    if entry_price <= 0:
        raise ValueError("Entry price must be positive.")
    sym = symbol.strip().upper()
    df = data_service.get_ohlcv(sym)
    if df.empty or len(df) < 20:
        raise ValueError(f"Insufficient historical data for exit plan on {sym}.")
    currency, curr_sym = _currency_for_symbol(sym)

    atr14 = float(compute_indicator(df, IndicatorSpec(name="atr", period=14)).iloc[-1])
    stop_loss = round(max(entry_price - 1.5 * atr14, 0.01), 2)
    if stop_loss >= entry_price:
        stop_loss = round(max(entry_price * 0.97, 0.01), 2)
    trailing_stop_dist = round(1.5 * atr14, 2)
    risk = max(entry_price - stop_loss, 0.01)

    t1 = round(entry_price + 1.5 * risk, 2)
    t2 = round(entry_price + 2.5 * risk, 2)
    t3 = round(entry_price + 4.0 * risk, 2)

    return {
        "symbol": sym,
        "currency": currency,
        "entry_price": round(entry_price, 2),
        "atr_14": round(atr14, 2),
        "stop_loss": stop_loss,
        "trailing_stop_distance": trailing_stop_dist,
        "trailing_stop_rule": f"Trail stop-loss {curr_sym}{trailing_stop_dist} below highest close once price reaches Target 1 ({curr_sym}{t1}).",
        "targets": [
            {"level": "Target 1 (1.5R)", "price": t1, "rr": 1.5},
            {"level": "Target 2 (2.5R)", "price": t2, "rr": 2.5},
            {"level": "Target 3 (4.0R)", "price": t3, "rr": 4.0},
        ],
        "invalidation_price": stop_loss,
        "scenarios": [
            {"scenario": "Bullish Continuation", "outcome": f"Price holds above {curr_sym}{stop_loss} and reaches {curr_sym}{t1}–{curr_sym}{t2}; trail stop locks in gains."},
            {"scenario": "Sideways Consolidation", "outcome": "Time-stop review recommended if price stalls without hitting T1 within 10–15 bars."},
            {"scenario": "Bearish Invalidation", "outcome": f"Price breaks below {curr_sym}{stop_loss}; exit immediately to cap loss at {curr_sym}{risk:.2f}/share."},
        ],
    }
