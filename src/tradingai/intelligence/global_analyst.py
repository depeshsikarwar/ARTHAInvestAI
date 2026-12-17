"""Tool-Calling Global Market Analyst: retrieves real market/indicator/risk data before answering."""

from __future__ import annotations

import re
from typing import Any

from tradingai.data import MarketDataService
from tradingai.intelligence.indian_market import get_indian_market_pulse
from tradingai.intelligence.planners import build_entry_plan
from tradingai.intelligence.scanner import run_ai_scanner
from tradingai.screener import INSTRUMENT_MAP, NSE_INSTRUMENTS

SYMBOL_ALIASES: dict[str, tuple[str, str, str, str]] = {
    "RELIANCE": ("RELIANCE", "NSE", "INR", "Asia/Kolkata (IST)"),
    "TCS": ("TCS", "NSE", "INR", "Asia/Kolkata (IST)"),
    "INFY": ("INFY", "NSE", "INR", "Asia/Kolkata (IST)"),
    "INFOSYS": ("INFY", "NSE", "INR", "Asia/Kolkata (IST)"),
    "HDFCBANK": ("HDFCBANK", "NSE", "INR", "Asia/Kolkata (IST)"),
    "HDFC": ("HDFCBANK", "NSE", "INR", "Asia/Kolkata (IST)"),
    "ICICIBANK": ("ICICIBANK", "NSE", "INR", "Asia/Kolkata (IST)"),
    "ICICI": ("ICICIBANK", "NSE", "INR", "Asia/Kolkata (IST)"),
    "SBIN": ("SBIN", "NSE", "INR", "Asia/Kolkata (IST)"),
    "SBI": ("SBIN", "NSE", "INR", "Asia/Kolkata (IST)"),
    "WIPRO": ("WIPRO", "NSE", "INR", "Asia/Kolkata (IST)"),
    "HCLTECH": ("HCLTECH", "NSE", "INR", "Asia/Kolkata (IST)"),
    "BHARTIARTL": ("BHARTIARTL", "NSE", "INR", "Asia/Kolkata (IST)"),
    "AIRTEL": ("BHARTIARTL", "NSE", "INR", "Asia/Kolkata (IST)"),
    "ITC": ("ITC", "NSE", "INR", "Asia/Kolkata (IST)"),
    "TATAMOTORS": ("TATAMOTORS", "NSE", "INR", "Asia/Kolkata (IST)"),
    "MARUTI": ("MARUTI", "NSE", "INR", "Asia/Kolkata (IST)"),
    "SUNPHARMA": ("SUNPHARMA", "NSE", "INR", "Asia/Kolkata (IST)"),
    "NIFTY": ("NIFTY50", "NSE", "INR", "Asia/Kolkata (IST)"),
    "NIFTY50": ("NIFTY50", "NSE", "INR", "Asia/Kolkata (IST)"),
    "BANKNIFTY": ("BANKNIFTY", "NSE", "INR", "Asia/Kolkata (IST)"),
    "SENSEX": ("SENSEX", "BSE", "INR", "Asia/Kolkata (IST)"),
    "AAPL": ("AAPL", "NASDAQ", "USD", "America/New_York (EST)"),
    "APPLE": ("AAPL", "NASDAQ", "USD", "America/New_York (EST)"),
    "MSFT": ("MSFT", "NASDAQ", "USD", "America/New_York (EST)"),
    "MICROSOFT": ("MSFT", "NASDAQ", "USD", "America/New_York (EST)"),
    "NVDA": ("NVDA", "NASDAQ", "USD", "America/New_York (EST)"),
    "NVIDIA": ("NVDA", "NASDAQ", "USD", "America/New_York (EST)"),
    "GOOGL": ("GOOGL", "NASDAQ", "USD", "America/New_York (EST)"),
    "GOOGLE": ("GOOGL", "NASDAQ", "USD", "America/New_York (EST)"),
    "AMZN": ("AMZN", "NASDAQ", "USD", "America/New_York (EST)"),
    "AMAZON": ("AMZN", "NASDAQ", "USD", "America/New_York (EST)"),
    "TSLA": ("TSLA", "NASDAQ", "USD", "America/New_York (EST)"),
    "TESLA": ("TSLA", "NASDAQ", "USD", "America/New_York (EST)"),
    "META": ("META", "NASDAQ", "USD", "America/New_York (EST)"),
    "AMD": ("AMD", "NASDAQ", "USD", "America/New_York (EST)"),
    "SPY": ("SPY", "NYSE Arca", "USD", "America/New_York (EST)"),
    "QQQ": ("QQQ", "NASDAQ", "USD", "America/New_York (EST)"),
    "BTC": ("BTC-USD", "CRYPTO", "USD", "UTC"),
    "BITCOIN": ("BTC-USD", "CRYPTO", "USD", "UTC"),
    "ETH": ("ETH-USD", "CRYPTO", "USD", "UTC"),
    "ETHEREUM": ("ETH-USD", "CRYPTO", "USD", "UTC"),
    "USDINR": ("USDINR=X", "FX", "INR", "UTC"),
    "EURUSD": ("EURUSD=X", "FX", "USD", "UTC"),
    "GOLD": ("GC=F", "COMEX", "USD", "America/New_York (EST)"),
    "CRUDE": ("CL=F", "NYMEX", "USD", "America/New_York (EST)"),
}


def detect_symbol_in_question(question: str) -> tuple[str, str, str, str] | None:
    upper = question.upper()
    for alias, meta in SYMBOL_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", upper):
            return meta
    for item in NSE_INSTRUMENTS:
        if re.search(rf"\b{re.escape(item['symbol'])}\b", upper):
            return (item["symbol"], item["exchange"], "INR", "Asia/Kolkata (IST)")
    # Explicit $TICKER mention for global symbols (e.g., $NFLX)
    m = re.search(r"\$([A-Z]{2,6})\b", upper)
    if m:
        sym = m.group(1)
        if sym in INSTRUMENT_MAP:
            return (sym, "NSE", "INR", "Asia/Kolkata (IST)")
        return (sym, "NASDAQ/NYSE", "USD", "America/New_York (EST)")
    return None


def ask_global_analyst(question: str, data_service: MarketDataService) -> dict[str, Any]:
    """Answer global market questions by calling deterministic backend tools first."""
    q = question.strip()
    upper = q.upper()
    tool_calls: list[dict[str, Any]] = []

    # 1. Detect specific instrument (NSE, US, Crypto, FX, Commodity)
    matched_meta = detect_symbol_in_question(q)

    if matched_meta is not None:
        sym, exchange, currency, tz = matched_meta
        plan = build_entry_plan(sym, data_service)
        tool_calls.append({"tool": "build_entry_plan", "symbol": sym, "output": plan})
        ind = plan["indicators"]
        curr_sym = "$" if currency == "USD" else ("₹" if currency == "INR" else "")
        return {
            "question": q,
            "exchange": exchange,
            "instrument": sym,
            "currency": currency,
            "timezone": tz,
            "data_freshness": plan.get("data_freshness", "End-of-day / Cached bars"),
            "as_of": plan["as_of"],
            "tool_calls": tool_calls,
            "sections": {
                "verified_market_data": f"{sym} ({exchange}) latest close: {curr_sym}{plan['latest_price']} ({currency}) as of {plan['as_of']} ({tz}).",
                "calculated_indicators": (
                    f"RSI(14): {ind['rsi_14']} | EMA(20): {curr_sym}{ind['ema_20']} | EMA(50): {curr_sym}{ind['ema_50']} | "
                    f"MACD: {ind['macd']} vs Signal {ind['macd_signal']} | VWAP(20): {curr_sym}{ind['vwap_20']} | ATR(14): {ind['atr_14']}."
                ),
                "ai_interpretation": (
                    f"Technical bias is {plan['bias']} with candlestick pattern '{plan['candlestick_pattern']}'. "
                    f"Reference entry zone {curr_sym}{plan['entry_zone']['low']}–{curr_sym}{plan['entry_zone']['high']} and invalidation below {curr_sym}{plan['stop_loss']}."
                ),
            },
            "disclaimer": "Tool-grounded analysis from verified market bars. No prediction or financial advice.",
        }

    # 2. Crypto / Forex / Commodities scan
    if any(w in upper for w in ["CRYPTO", "BITCOIN", "ETHEREUM", "ALTCOIN"]):
        scan = run_ai_scanner(data_service, universe_key="CRYPTO")
        tool_calls.append({"tool": "run_ai_scanner", "universe": "CRYPTO", "output": scan})
        summary = "; ".join(f"{r['symbol']}: ${r['latest_price']} ({r['pct_change']:+}%)" for r in scan["results"])
        return {
            "question": q,
            "exchange": "CRYPTO",
            "instrument": "CRYPTO",
            "currency": "USD",
            "timezone": "UTC",
            "data_freshness": scan["data_freshness"],
            "as_of": scan["ran_at"],
            "tool_calls": tool_calls,
            "sections": {
                "verified_market_data": summary or "No crypto quotes available.",
                "calculated_indicators": f"Scanned {scan['scanned_count']} crypto pairs (RSI, 20/50 EMA, 20-bar VWAP).",
                "ai_interpretation": "Crypto markets trade 24/7 with higher ATR volatility—always size positions using ATR stop-losses.",
            },
            "disclaimer": "Tool-grounded analysis. Not investment advice.",
        }

    # 3. Global / US market scan
    if any(w in upper for w in ["US ", "NASDAQ", "NYSE", "AMERICAN", "GLOBAL", "WALL STREET"]):
        uni = "GLOBAL_MIX" if "GLOBAL" in upper else "US_TECH"
        scan = run_ai_scanner(data_service, universe_key=uni)
        tool_calls.append({"tool": "run_ai_scanner", "universe": uni, "output": scan})
        summary = "; ".join(
            f"{r['symbol']}: {'$' if r['currency'] == 'USD' else '₹'}{r['latest_price']} ({r['pct_change']:+}%)"
            for r in scan["results"][:6]
        )
        return {
            "question": q,
            "exchange": scan["exchange"],
            "instrument": uni,
            "currency": scan["currency"],
            "timezone": scan["timezone"],
            "data_freshness": scan["data_freshness"],
            "as_of": scan["ran_at"],
            "tool_calls": tool_calls,
            "sections": {
                "verified_market_data": summary or "No quotes matched.",
                "calculated_indicators": f"Scanned {scan['scanned_count']} instruments across {scan['universe_label']}.",
                "ai_interpretation": "Use Entry / Exit Planner on any individual ticker for ATR-based entry zone, stop-loss, and 1.5R/2.5R/3.5R targets.",
            },
            "disclaimer": "Tool-grounded analysis. Not investment advice.",
        }

    # 4. Default: Indian Market Pulse + Global context
    pulse = get_indian_market_pulse(data_service)
    tool_calls.append({"tool": "get_indian_market_pulse", "output": pulse})
    idx_str = "; ".join(f"{i['name']}: {i['close']} ({i['pct_change']:+}%)" for i in pulse["indices"])
    is_live = any(data_service.get_source(i["symbol"]) == "yahoo_realtime" for i in pulse["indices"])
    return {
        "question": q,
        "exchange": "NSE/BSE",
        "instrument": "INDIAN_INDICES",
        "currency": "INR",
        "timezone": "Asia/Kolkata (IST)",
        "data_freshness": "Live Online Open-Source Feed (Yahoo Finance)" if is_live else "End-of-day / Cached bars",
        "as_of": pulse["session"]["current_ist"],
        "tool_calls": tool_calls,
        "sections": {
            "verified_market_data": f"Session: {pulse['session']['session_status']}. Indices: {idx_str}.",
            "calculated_indicators": pulse["charges_model"],
            "ai_interpretation": "Live Option Chain / India VIX / FII-DII feeds require an authorized exchange/broker connection. Mention any global or NSE ticker (e.g. AAPL, NVDA, RELIANCE, BTC) for full indicator analysis.",
        },
        "disclaimer": "Tool-grounded analysis. Not investment advice.",
    }
