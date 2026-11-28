"""Stock Explorer backend: company profile, multi-range OHLCV charts, performance & technicals."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from tradingai.data import MarketDataService
from tradingai.dsl import IndicatorSpec
from tradingai.indicators import compute_indicator
from tradingai.screener import INSTRUMENT_MAP

COMPANY_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "RELIANCE": {
        "industry": "Oil, Gas, Retail & Telecom",
        "description": "Reliance Industries Limited is an Indian conglomerate operating across energy, petrochemicals, retail, and digital services (Jio).",
        "website": "https://www.ril.com",
    },
    "TCS": {
        "industry": "IT Services & Consulting",
        "description": "Tata Consultancy Services Limited provides IT services, consulting, and business solutions globally.",
        "website": "https://www.tcs.com",
    },
    "HDFCBANK": {
        "industry": "Private Sector Banking",
        "description": "HDFC Bank Limited is one of India's largest private sector banks offering retail, wholesale, and treasury banking.",
        "website": "https://www.hdfcbank.com",
    },
    "INFY": {
        "industry": "IT Services & Consulting",
        "description": "Infosys Limited is a global leader in next-generation digital services and consulting.",
        "website": "https://www.infosys.com",
    },
    "ICICIBANK": {
        "industry": "Private Sector Banking",
        "description": "ICICI Bank Limited is a leading private sector bank in India providing banking and financial services.",
        "website": "https://www.icicibank.com",
    },
}

RANGE_DAYS: dict[str, int | None] = {
    "1D": 5,
    "1W": 10,
    "1M": 32,
    "3M": 95,
    "6M": 185,
    "1Y": 370,
    "2Y": 740,
    "5Y": 1850,
    "10Y": 3660,
    "MAX": None,
}


def _safe_float(val: Any) -> float | None:
    try:
        f = float(val)
        return None if f != f else round(f, 2)
    except Exception:
        return None


def _period_return(closes: pd.Series, bars_back: int) -> float | None:
    if len(closes) <= bars_back:
        return None
    ref = float(closes.iloc[-1 - bars_back])
    last = float(closes.iloc[-1])
    if ref <= 0:
        return None
    return round(((last / ref) - 1.0) * 100.0, 2)


def get_stock_chart(
    symbol: str,
    range_key: str,
    data_service: MarketDataService,
) -> dict[str, Any]:
    sym = symbol.strip().upper().replace(".NS", "")
    rk = range_key.upper()
    days = RANGE_DAYS.get(rk, 370)
    start_dt = (datetime.today() - timedelta(days=days)).strftime("%Y-%m-%d") if days else "2015-01-01"
    df = data_service.get_ohlcv(sym, start=start_dt)
    if df.empty:
        raise ValueError(f"No historical chart data available for {sym}")

    df = df.reset_index(drop=True)
    if rk == "1D" and len(df) > 2:
        df = df.tail(2)

    bars = df.to_dict(orient="records")
    return {
        "symbol": sym,
        "range": rk,
        "interval": "1d",
        "data_source": "DuckDB Market Cache (End-of-Day / Demo Snapshot)",
        "data_freshness": "End-of-day / Cached daily bars",
        "first_date": str(df["date"].iloc[0]),
        "last_date": str(df["date"].iloc[-1]),
        "bar_count": len(bars),
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bars": bars,
    }


def get_stock_profile(symbol: str, data_service: MarketDataService) -> dict[str, Any]:
    sym = symbol.strip().upper().replace(".NS", "")
    df = data_service.get_ohlcv(sym, start="2020-01-01")
    if df.empty:
        raise ValueError(f"No market data available for {sym}")

    df = df.reset_index(drop=True)
    meta = INSTRUMENT_MAP.get(
        sym,
        {"symbol": sym, "company_name": sym, "exchange": "NSE", "sector": "Equities"},
    )
    extra = COMPANY_DESCRIPTIONS.get(
        sym,
        {
            "industry": meta["sector"],
            "description": f"{meta['company_name']} ({sym}) is listed on {meta['exchange']} in the {meta['sector']} sector.",
            "website": "",
        },
    )

    closes = df["close"].astype(float)
    last_close = float(closes.iloc[-1])
    prev_close = float(closes.iloc[-2]) if len(closes) >= 2 else last_close
    abs_chg = round(last_close - prev_close, 2)
    pct_chg = round(((last_close / prev_close) - 1.0) * 100.0, 2) if prev_close > 0 else 0.0

    tail_252 = df.tail(252)
    high_52w = round(float(tail_252["high"].max()), 2)
    low_52w = round(float(tail_252["low"].min()), 2)
    avg_vol_20 = int(df["volume"].tail(20).mean()) if len(df) >= 1 else 0

    daily_rets = closes.pct_change().dropna()
    vol_annual = round(float(daily_rets.std() * np.sqrt(252.0) * 100.0), 2) if len(daily_rets) > 1 else 0.0
    roll_max = closes.cummax()
    max_dd = round(float(abs(((closes - roll_max) / roll_max).min() * 100.0)), 2)

    rsi14 = _safe_float(compute_indicator(df, IndicatorSpec(name="rsi", period=14)).iloc[-1])
    ema50 = _safe_float(compute_indicator(df, IndicatorSpec(name="ema", period=50)).iloc[-1])
    sma20 = _safe_float(compute_indicator(df, IndicatorSpec(name="sma", period=20)).iloc[-1])
    macd = _safe_float(compute_indicator(df, IndicatorSpec(name="macd")).iloc[-1])
    macd_sig = _safe_float(compute_indicator(df, IndicatorSpec(name="macd_signal")).iloc[-1])
    atr14 = _safe_float(compute_indicator(df, IndicatorSpec(name="atr", period=14)).iloc[-1])

    rsi_note = (
        f"RSI(14) is {rsi14}. "
        + (
            "This suggests recent selling pressure (oversold zone), though it does not guarantee a bounce."
            if rsi14 is not None and rsi14 < 30
            else "This suggests strong recent buying (overbought zone)."
            if rsi14 is not None and rsi14 > 70
            else "This is in a neutral momentum range."
        )
        if rsi14 is not None
        else "Insufficient history for RSI(14)."
    )

    return {
        **meta,
        **extra,
        "price": {
            "latest_price": round(last_close, 2),
            "abs_change": abs_chg,
            "pct_change": pct_chg,
            "prev_close": round(prev_close, 2),
            "open": round(float(df["open"].iloc[-1]), 2),
            "day_high": round(float(df["high"].iloc[-1]), 2),
            "day_low": round(float(df["low"].iloc[-1]), 2),
            "high_52w": high_52w,
            "low_52w": low_52w,
            "volume": int(df["volume"].iloc[-1]),
            "avg_volume_20d": avg_vol_20,
            "data_timestamp": str(df["date"].iloc[-1]),
            "data_freshness": "End-of-day / Cached bars",
        },
        "performance": {
            "1d": _period_return(closes, 1),
            "1w": _period_return(closes, 5),
            "1m": _period_return(closes, 21),
            "6m": _period_return(closes, 126),
            "1y": _period_return(closes, 252),
            "max": _period_return(closes, len(closes) - 1),
            "volatility_annual_pct": vol_annual,
            "max_drawdown_pct": max_dd,
            "disclaimer": "Historical returns do not predict future performance.",
        },
        "technicals": {
            "rsi_14": rsi14,
            "ema_50": ema50,
            "sma_20": sma20,
            "macd": macd,
            "macd_signal": macd_sig,
            "atr_14": atr14,
            "explanations": [
                rsi_note,
                f"50-day EMA is ₹{ema50}; price is {'above' if ema50 and last_close > ema50 else 'below'} its medium-term trend." if ema50 else "EMA(50) unavailable.",
            ],
        },
        "market_depth": {
            "available": False,
            "reason": "Level-2 exchange order book (bid/ask depth) requires a licensed real-time data feed (disabled in Phase 1).",
        },
        "fundamentals": {
            "available": False,
            "reason": "Verified financial statements (P/E, P/B, Balance Sheet, Cash Flow) require a licensed fundamental data provider.",
        },
        "news": {
            "available": False,
            "reason": "Live corporate announcements and news require a licensed news API provider.",
        },
    }
