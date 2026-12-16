"""Tool-Calling Global Market Analyst: retrieves real market/indicator/risk data before answering."""

from __future__ import annotations

import re
from typing import Any

from tradingai.data import MarketDataService
from tradingai.intelligence.indian_market import get_indian_market_pulse
from tradingai.intelligence.planners import build_entry_plan
from tradingai.intelligence.scanner import run_ai_scanner

SYMBOL_ALIASES: dict[str, tuple[str, str, str, str]] = {
    "RELIANCE": ("RELIANCE", "NSE", "INR", "Asia/Kolkata (IST)"),
    "TCS": ("TCS", "NSE", "INR", "Asia/Kolkata (IST)"),
    "INFY": ("INFY", "NSE", "INR", "Asia/Kolkata (IST)"),
    "HDFCBANK": ("HDFCBANK", "NSE", "INR", "Asia/Kolkata (IST)"),
    "ICICIBANK": ("ICICIBANK", "NSE", "INR", "Asia/Kolkata (IST)"),
    "SBIN": ("SBIN", "NSE", "INR", "Asia/Kolkata (IST)"),
    "NIFTY": ("NIFTY50", "NSE", "INR", "Asia/Kolkata (IST)"),
    "BANKNIFTY": ("BANKNIFTY", "NSE", "INR", "Asia/Kolkata (IST)"),
    "SENSEX": ("SENSEX", "BSE", "INR", "Asia/Kolkata (IST)"),
    "AAPL": ("AAPL", "NASDAQ", "USD", "America/New_York (EST)"),
    "APPLE": ("AAPL", "NASDAQ", "USD", "America/New_York (EST)"),
    "MSFT": ("MSFT", "NASDAQ", "USD", "America/New_York (EST)"),
    "NVDA": ("NVDA", "NASDAQ", "USD", "America/New_York (EST)"),
    "NVIDIA": ("NVDA", "NASDAQ", "USD", "America/New_York (EST)"),
    "TSLA": ("TSLA", "NASDAQ", "USD", "America/New_York (EST)"),
    "BTC": ("BTC-USD", "CRYPTO", "USD", "UTC"),
    "BITCOIN": ("BTC-USD", "CRYPTO", "USD", "UTC"),
    "ETH": ("ETH-USD", "CRYPTO", "USD", "UTC"),
    "USDINR": ("USDINR=X", "FX", "INR", "UTC"),
    "GOLD": ("GC=F", "COMEX", "USD", "America/New_York (EST)"),
}


def ask_global_analyst(question: str, data_service: MarketDataService) -> dict[str, Any]:
    """Answer global market questions by calling deterministic backend tools first."""
    q = question.strip()
    upper = q.upper()
    tool_calls: list[dict[str, Any]] = []

    # 1. Detect specific instrument
    matched_meta: tuple[str, str, str, str] | None = None
    for alias, meta in SYMBOL_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", upper):
            matched_meta = meta
            break

    if matched_meta is not None:
        sym, exchange, currency, tz = matched_meta
        plan = build_entry_plan(sym, data_service)
        tool_calls.append({"tool": "build_entry_plan", "symbol": sym, "output": plan})
        ind = plan["indicators"]
        return {
            "question": q,
            "exchange": exchange,
            "instrument": sym,
            "currency": currency,
            "timezone": tz,
            "data_freshness": "End-of-day / Cached bars",
            "as_of": plan["as_of"],
            "tool_calls": tool_calls,
            "sections": {
                "verified_market_data": f"{sym} ({exchange}) latest close: {currency} {plan['latest_price']} as of {plan['as_of']} ({tz}).",
                "calculated_indicators": (
                    f"RSI(14): {ind['rsi_14']} | EMA(20): {ind['ema_20']} | EMA(50): {ind['ema_50']} | "
                    f"MACD: {ind['macd']} vs Signal {ind['macd_signal']} | ATR(14): {ind['atr_14']}."
                ),
                "ai_interpretation": (
                    f"Technical bias is {plan['bias']} with candlestick pattern '{plan['candlestick_pattern']}'. "
                    f"Reference entry zone {plan['entry_zone']['low']}–{plan['entry_zone']['high']} and invalidation below {plan['stop_loss']}."
                ),
            },
            "disclaimer": "Tool-grounded analysis from cached/verified bars. Not investment advice.",
        }

    # 2. Global / US / Crypto / India market scan
    if any(w in upper for w in ["US ", "NASDAQ", "NYSE", "AMERICAN"]):
        scan = run_ai_scanner(data_service, universe_key="US_TECH")
        tool_calls.append({"tool": "run_ai_scanner", "universe": "US_TECH", "output": scan})
        summary = "; ".join(f"{r['symbol']}: ${r['latest_price']} ({r['pct_change']:+}%)" for r in scan["results"][:5])
        return {
            "question": q,
            "exchange": "NASDAQ/NYSE",
            "instrument": "US_TECH",
            "currency": "USD",
            "timezone": "America/New_York (EST)",
            "data_freshness": scan["data_freshness"],
            "as_of": scan["ran_at"],
            "tool_calls": tool_calls,
            "sections": {
                "verified_market_data": summary,
                "calculated_indicators": f"Scanned {scan['scanned_count']} US tech leaders.",
                "ai_interpretation": "Use the AI Market Scanner or Entry Planner on any individual ticker for ATR-based levels.",
            },
            "disclaimer": "Tool-grounded analysis. Not investment advice.",
        }

    # 3. Default: Indian Market Pulse
    pulse = get_indian_market_pulse(data_service)
    tool_calls.append({"tool": "get_indian_market_pulse", "output": pulse})
    idx_str = "; ".join(f"{i['name']}: {i['close']} ({i['pct_change']:+}%)" for i in pulse["indices"])
    return {
        "question": q,
        "exchange": "NSE/BSE",
        "instrument": "INDIAN_INDICES",
        "currency": "INR",
        "timezone": "Asia/Kolkata (IST)",
        "data_freshness": "End-of-day / Cached bars",
        "as_of": pulse["session"]["current_ist"],
        "tool_calls": tool_calls,
        "sections": {
            "verified_market_data": f"Session: {pulse['session']['session_status']}. Indices: {idx_str}.",
            "calculated_indicators": pulse["charges_model"],
            "ai_interpretation": "Live Option Chain / India VIX / FII-DII feeds require an authorized exchange/broker connection.",
        },
        "disclaimer": "Tool-grounded analysis. Not investment advice.",
    }
