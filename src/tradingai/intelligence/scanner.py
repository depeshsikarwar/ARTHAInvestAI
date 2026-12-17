"""AI Market Scanner across Indian (NSE/BSE) and Global (NYSE/NASDAQ/Crypto/Forex/Commodities) markets."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from tradingai.data import MarketDataService
from tradingai.dsl import IndicatorSpec
from tradingai.indicators import compute_indicator

GLOBAL_UNIVERSES: dict[str, dict[str, Any]] = {
    "NSE_CORE": {
        "label": "NSE Equities (NIFTY 50 Leaders)",
        "exchange": "NSE",
        "currency": "INR",
        "timezone": "Asia/Kolkata (IST)",
        "symbols": ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "SBIN", "TATAMOTORS", "BHARTIARTL", "ITC", "LT"],
    },
    "INDICES_INDIA": {
        "label": "Indian Indices (NIFTY 50, BANKNIFTY, FINNIFTY, SENSEX)",
        "exchange": "NSE/BSE",
        "currency": "INR",
        "timezone": "Asia/Kolkata (IST)",
        "symbols": ["NIFTY50", "BANKNIFTY", "FINNIFTY", "SENSEX"],
    },
    "US_TECH": {
        "label": "US Markets (NASDAQ / NYSE)",
        "exchange": "NASDAQ/NYSE",
        "currency": "USD",
        "timezone": "America/New_York (EST)",
        "symbols": ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "TSLA", "META"],
    },
    "GLOBAL_MIX": {
        "label": "Global Leaders (India NSE + US Tech + Crypto + Gold)",
        "exchange": "GLOBAL",
        "currency": "MIXED",
        "timezone": "UTC / IST / EST",
        "symbols": ["RELIANCE", "TCS", "HDFCBANK", "AAPL", "NVDA", "MSFT", "TSLA", "BTC-USD", "GC=F"],
    },
    "CRYPTO": {
        "label": "Cryptocurrencies",
        "exchange": "CRYPTO",
        "currency": "USD",
        "timezone": "UTC",
        "symbols": ["BTC-USD", "ETH-USD"],
    },
    "FOREX_COMMODITIES": {
        "label": "Forex & Commodities",
        "exchange": "FX/COMEX",
        "currency": "USD/INR",
        "timezone": "UTC",
        "symbols": ["USDINR=X", "EURUSD=X", "GC=F", "CL=F"],
    },
}


def _compute_vwap(df: pd.DataFrame, window: int = 20) -> pd.Series:
    typical = (df["high"].astype(float) + df["low"].astype(float) + df["close"].astype(float)) / 3.0
    vol = df["volume"].astype(float).replace(0.0, 1.0)
    tpv = (typical * vol).rolling(window=window, min_periods=1).sum()
    vsum = vol.rolling(window=window, min_periods=1).sum()
    return tpv / vsum


def _symbol_market_meta(sym: str, default_meta: dict[str, Any]) -> tuple[str, str, str]:
    s = sym.upper()
    if s in {"AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "TSLA", "META", "AMD", "NFLX", "SPY", "QQQ"}:
        return "NASDAQ/NYSE", "USD", "America/New_York (EST)"
    if s.endswith("-USD"):
        return "CRYPTO", "USD", "UTC"
    if s.endswith("=X"):
        return "FX", "FX", "UTC"
    if s.endswith("=F"):
        return "COMEX/NYMEX", "USD", "America/New_York (EST)"
    if default_meta.get("currency") == "MIXED":
        return "NSE", "INR", "Asia/Kolkata (IST)"
    return default_meta["exchange"], default_meta["currency"], default_meta["timezone"]


def run_ai_scanner(
    data_service: MarketDataService,
    universe_key: str = "NSE_CORE",
    setup_filter: str = "ALL",
    custom_symbols: list[str] | None = None,
) -> dict[str, Any]:
    """Scan configured Indian or global universe for technical setups deterministically."""
    u_meta = GLOBAL_UNIVERSES.get(universe_key, GLOBAL_UNIVERSES["NSE_CORE"])
    symbols = [s.strip().upper() for s in custom_symbols if s.strip()] if custom_symbols else u_meta["symbols"]
    data_service.prefetch_symbols(symbols)

    results: list[dict[str, Any]] = []
    unavailable: list[str] = []
    live_hits = 0

    for sym in symbols:
        df = data_service.get_ohlcv(sym)
        if data_service.get_source(sym) == "yahoo_realtime":
            live_hits += 1
        if df.empty or len(df) < 30:
            unavailable.append(sym)
            continue

        exch, curr, tz = _symbol_market_meta(sym, u_meta)
        curr_sym = "$" if curr == "USD" else ("₹" if curr == "INR" else "")

        df = df.reset_index(drop=True)
        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        vol = df["volume"].astype(float)

        last_close = float(close.iloc[-1])
        prev_close = float(close.iloc[-2])
        pct_chg = round(((last_close / prev_close) - 1.0) * 100.0, 2) if prev_close > 0 else 0.0

        rsi14 = float(compute_indicator(df, IndicatorSpec(name="rsi", period=14)).iloc[-1])
        ema20 = float(compute_indicator(df, IndicatorSpec(name="ema", period=20)).iloc[-1])
        ema50 = float(compute_indicator(df, IndicatorSpec(name="ema", period=50)).iloc[-1])
        prev_ema20 = float(compute_indicator(df, IndicatorSpec(name="ema", period=20)).iloc[-2])
        prev_ema50 = float(compute_indicator(df, IndicatorSpec(name="ema", period=50)).iloc[-2])
        vwap20 = float(_compute_vwap(df, 20).iloc[-1])

        avg_vol20 = float(vol.tail(20).mean()) if len(vol) >= 20 else float(vol.mean())
        vol_ratio = round(float(vol.iloc[-1]) / max(avg_vol20, 1.0), 2)
        high_20 = float(high.iloc[-21:-1].max()) if len(high) >= 21 else float(high.iloc[:-1].max())
        low_20 = float(low.iloc[-21:-1].min()) if len(low) >= 21 else float(low.iloc[:-1].min())

        setups: list[str] = []
        reasons: list[str] = []

        if last_close > high_20:
            setups.append("BREAKOUT")
            reasons.append(f"Closed at {last_close:.2f} above 20-bar high ({high_20:.2f}).")
        if vol_ratio >= 1.6:
            setups.append("VOLUME_SPIKE")
            reasons.append(f"Volume is {vol_ratio}x its 20-day average.")
        if rsi14 < 35:
            setups.append("RSI_OVERSOLD")
            reasons.append(f"RSI(14) is {rsi14:.1f} (oversold zone < 35).")
        elif rsi14 > 70:
            setups.append("RSI_OVERBOUGHT")
            reasons.append(f"RSI(14) is {rsi14:.1f} (overbought zone > 70).")
        if prev_ema20 <= prev_ema50 and ema20 > ema50:
            setups.append("MA_CROSSOVER")
            reasons.append("20 EMA crossed above 50 EMA (bullish crossover).")
        if last_close > vwap20 and prev_close <= vwap20:
            setups.append("VWAP_BREAKOUT")
            reasons.append(f"Price broke above 20-day rolling VWAP ({vwap20:.2f}).")
        if last_close > ema20 and ema20 > ema50 and -1.5 <= pct_chg <= 2.0 and 45 <= rsi14 <= 65:
            setups.append("BULLISH_FLAG")
            reasons.append("Uptrend consolidation above rising 20/50 EMA.")
        elif last_close < ema20 and ema20 < ema50 and -2.0 <= pct_chg <= 1.5 and 35 <= rsi14 <= 55:
            setups.append("BEARISH_FLAG")
            reasons.append("Downtrend consolidation below falling 20/50 EMA.")
        if abs(pct_chg) >= 2.5:
            setups.append("UNUSUAL_MOVE")
            reasons.append(f"Unusual {pct_chg:+}% single-bar price move.")

        if setup_filter != "ALL" and setup_filter not in setups:
            continue

        if not setups:
            setups.append("NEUTRAL")
            reasons.append(f"Trading near {curr_sym}{last_close:.2f} with RSI(14)={rsi14:.1f}.")

        results.append(
            {
                "symbol": sym,
                "exchange": exch,
                "currency": curr,
                "timezone": tz,
                "latest_price": round(last_close, 2),
                "pct_change": pct_chg,
                "rsi_14": round(rsi14, 2),
                "vwap_20": round(vwap20, 2),
                "volume_ratio": vol_ratio,
                "setups": setups,
                "reasons": reasons,
                "timestamp": str(df["date"].iloc[-1]),
            }
        )

    return {
        "universe": universe_key,
        "universe_label": u_meta["label"],
        "exchange": u_meta["exchange"],
        "currency": u_meta["currency"],
        "timezone": u_meta["timezone"],
        "setup_filter": setup_filter,
        "scanned_count": len(symbols),
        "matched_count": len(results),
        "unavailable_symbols": unavailable,
        "data_freshness": "Live Online Open-Source Feed (Yahoo Finance)" if live_hits > 0 else "End-of-day / Cached bars",
        "ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "results": results,
    }
