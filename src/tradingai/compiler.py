"""Plain-English to White-Box StrategyDSL compiler.

Uses an LLM (via OpenAI-compatible API if OPENAI_API_KEY is set) or a deterministic
rule-based NLP parser as an offline-capable fallback.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from tradingai.dsl import Condition, IndicatorSpec, RiskConfig, StrategyDSL

# Curated NSE universe baskets for natural-language resolution
NSE_BASKETS: dict[str, list[str]] = {
    "NIFTY IT": ["TCS", "INFY", "WIPRO", "HCLTECH", "TECHM"],
    "IT": ["TCS", "INFY", "WIPRO", "HCLTECH", "TECHM"],
    "NIFTY BANK": ["HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK"],
    "BANK": ["HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK"],
    "BANKS": ["HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK"],
    "NIFTY 50": ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "LT", "SBIN", "BHARTIARTL"],
    "NIFTY50": ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "LT", "SBIN", "BHARTIARTL"],
    "PHARMA": ["SUNPHARMA", "DRREDDY", "CIPLA", "DIVISLAB"],
    "AUTO": ["TATAMOTORS", "MARUTI", "M&M", "BAJAJ-AUTO"],
}

KNOWN_NSE_SYMBOLS: dict[str, str] = {
    "RELIANCE": "RELIANCE",
    "TCS": "TCS",
    "INFY": "INFY",
    "INFOSYS": "INFY",
    "HDFCBANK": "HDFCBANK",
    "HDFC BANK": "HDFCBANK",
    "ICICIBANK": "ICICIBANK",
    "ICICI BANK": "ICICIBANK",
    "SBIN": "SBIN",
    "SBI": "SBIN",
    "WIPRO": "WIPRO",
    "HCLTECH": "HCLTECH",
    "HCL": "HCLTECH",
    "TECHM": "TECHM",
    "KOTAKBANK": "KOTAKBANK",
    "AXISBANK": "AXISBANK",
    "LT": "LT",
    "L&T": "LT",
    "BHARTIARTL": "BHARTIARTL",
    "AIRTEL": "BHARTIARTL",
    "ITC": "ITC",
    "TATAMOTORS": "TATAMOTORS",
    "TATA MOTORS": "TATAMOTORS",
    "MARUTI": "MARUTI",
    "SUNPHARMA": "SUNPHARMA",
    "CIPLA": "CIPLA",
}


def _extract_universe(text: str) -> list[str]:
    upper = text.upper()
    symbols: list[str] = []

    for basket_key, basket_syms in NSE_BASKETS.items():
        if re.search(rf"\b{re.escape(basket_key)}\b", upper):
            for s in basket_syms:
                if s not in symbols:
                    symbols.append(s)

    for alias, canonical in KNOWN_NSE_SYMBOLS.items():
        if re.search(rf"\b{re.escape(alias)}\b", upper):
            if canonical not in symbols:
                symbols.append(canonical)

    return symbols or ["RELIANCE", "TCS", "HDFCBANK", "INFY"]


def _extract_risk(text: str) -> RiskConfig:
    lower = text.lower()

    capital = 100_000.0
    cap_match = re.search(
        r"(?:capital|budget|deploy|invest)\s*(?:of|:)?\s*(?:₹|rs\.?|inr)?\s*([\d,]+(?:\.\d+)?)\s*(k|l|lakh|lakhs)?|"
        r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)\s*(k|l|lakh|lakhs)?\s*(?:capital|budget)?",
        lower,
    )
    if cap_match:
        num_str = cap_match.group(1) or cap_match.group(3)
        unit = (cap_match.group(2) or cap_match.group(4) or "").lower()
        val = float(num_str.replace(",", ""))
        if unit == "k":
            val *= 1_000
        elif unit in {"l", "lakh", "lakhs"}:
            val *= 100_000
        if 1_000 <= val <= 100_000_000:
            capital = val

    sl = 3.0
    sl_match = re.search(
        r"(?:stop[\s-]*loss|sl)\s*(?:of|at|:)?\s*(\d+(?:\.\d+)?)\s*%?|"
        r"(\d+(?:\.\d+)?)\s*%\s*(?:stop[\s-]*loss|sl)",
        lower,
    )
    if sl_match:
        sl = min(max(float(sl_match.group(1) or sl_match.group(2)), 0.2), 50.0)

    tp = 8.0
    tp_match = re.search(
        r"(?:take[\s-]*profit|target|tp|exit at)\s*(?:of|at|\+|:)?\s*(\d+(?:\.\d+)?)\s*%?|"
        r"(\d+(?:\.\d+)?)\s*%\s*(?:take[\s-]*profit|target|tp)",
        lower,
    )
    if tp_match:
        tp = min(max(float(tp_match.group(1) or tp_match.group(2)), 0.5), 200.0)

    risk_pct = 1.0
    risk_match = re.search(r"risk\s*(?:per\s*trade)?\s*(?:of|at|:)?\s*(\d+(?:\.\d+)?)\s*%", lower)
    if risk_match:
        risk_pct = min(max(float(risk_match.group(1)), 0.1), 10.0)

    product_type = "intraday" if "intraday" in lower or "mis" in lower else "delivery"

    return RiskConfig(
        initial_capital=capital,
        risk_per_trade_pct=risk_pct,
        stop_loss_pct=sl,
        take_profit_pct=tp,
        product_type=product_type,  # type: ignore[arg-type]
    )


def _extract_rules(text: str) -> tuple[list[Condition], list[Condition]]:
    lower = text.lower()
    entry_rules: list[Condition] = []
    exit_rules: list[Condition] = []

    # RSI rules
    rsi_lt = re.search(r"rsi(?:\((\d+)\))?\s*(?:<|below|under|less than)\s*(\d+(?:\.\d+)?)", lower)
    if rsi_lt:
        period = int(rsi_lt.group(1) or 14)
        threshold = float(rsi_lt.group(2))
        entry_rules.append(
            Condition(left=IndicatorSpec(name="rsi", period=period), operator="<", right=threshold)
        )

    rsi_gt_exit = re.search(r"(?:exit|sell).*rsi(?:\((\d+)\))?\s*(?:>|above|over|greater than)\s*(\d+(?:\.\d+)?)", lower)
    if rsi_gt_exit:
        period = int(rsi_gt_exit.group(1) or 14)
        threshold = float(rsi_gt_exit.group(2))
        exit_rules.append(
            Condition(left=IndicatorSpec(name="rsi", period=period), operator=">", right=threshold)
        )
    elif "rsi" in lower and not rsi_lt:
        entry_rules.append(Condition(left=IndicatorSpec(name="rsi", period=14), operator="<", right=35.0))

    # Moving average crossover or trend filter: e.g. "above 200 EMA", "50 SMA crosses above 200 SMA"
    cross_match = re.search(
        r"(\d+)\s*(ema|sma)\s*cross(?:es)?\s*(above|over|below|under)\s*(\d+)\s*(ema|sma)",
        lower,
    )
    if cross_match:
        p1, t1, direction, p2, t2 = cross_match.groups()
        op = "crosses_above" if direction in {"above", "over"} else "crosses_below"
        entry_rules.append(
            Condition(
                left=IndicatorSpec(name=t1, period=int(p1)),  # type: ignore[arg-type]
                operator=op,  # type: ignore[arg-type]
                right=IndicatorSpec(name=t2, period=int(p2)),  # type: ignore[arg-type]
            )
        )
    else:
        ma_above = re.search(r"(?:price|close|stock|trend)?\s*(?:is\s*)?(above|over|rising|below|under)\s*(?:its\s*)?(\d+)[\s-]*(ema|sma)", lower)
        if ma_above:
            direction, period_str, ma_type = ma_above.groups()
            op = ">" if direction in {"above", "over", "rising"} else "<"
            entry_rules.append(
                Condition(
                    left=IndicatorSpec(name="close"),
                    operator=op,  # type: ignore[arg-type]
                    right=IndicatorSpec(name=ma_type, period=int(period_str)),  # type: ignore[arg-type]
                )
            )
        elif re.search(r"(\d+)[\s-]*(ema|sma)\s*(?:is\s*)?(?:rising|uptrend|bullish)", lower):
            m = re.search(r"(\d+)[\s-]*(ema|sma)", lower)
            if m:
                entry_rules.append(
                    Condition(
                        left=IndicatorSpec(name="close"),
                        operator=">",
                        right=IndicatorSpec(name=m.group(2), period=int(m.group(1))),  # type: ignore[arg-type]
                    )
                )

    # MACD crossover
    if "macd" in lower:
        if "below" in lower or "bearish" in lower:
            exit_rules.append(
                Condition(
                    left=IndicatorSpec(name="macd"),
                    operator="crosses_below",
                    right=IndicatorSpec(name="macd_signal"),
                )
            )
        else:
            entry_rules.append(
                Condition(
                    left=IndicatorSpec(name="macd"),
                    operator="crosses_above",
                    right=IndicatorSpec(name="macd_signal"),
                )
            )

    # Bollinger Bands
    if "bollinger" in lower or "bb" in lower:
        entry_rules.append(
            Condition(
                left=IndicatorSpec(name="close"),
                operator="<",
                right=IndicatorSpec(name="bb_lower", period=20),
            )
        )

    # Default sensible momentum/mean-reversion rule if prompt was broad
    if not entry_rules:
        entry_rules = [
            Condition(left=IndicatorSpec(name="close"), operator=">", right=IndicatorSpec(name="ema", period=50)),
            Condition(left=IndicatorSpec(name="rsi", period=14), operator="<", right=65.0),
        ]

    if not exit_rules:
        exit_rules = [
            Condition(left=IndicatorSpec(name="rsi", period=14), operator=">", right=75.0),
        ]

    return entry_rules, exit_rules


def compile_rule_based(prompt: str) -> StrategyDSL:
    """Deterministic offline compiler from plain English to White-Box StrategyDSL."""
    universe = _extract_universe(prompt)
    risk = _extract_risk(prompt)
    entry_rules, exit_rules = _extract_rules(prompt)

    timeframe = "1d"
    if re.search(r"\b15\s*(?:m|min|minute)\b", prompt.lower()):
        timeframe = "15m"
    elif re.search(r"\b5\s*(?:m|min|minute)\b", prompt.lower()):
        timeframe = "5m"
    elif re.search(r"\b(?:1\s*h|hourly|60\s*m)\b", prompt.lower()):
        timeframe = "1h"

    short_name = prompt.strip().splitlines()[0][:60].strip() or "Custom NSE Strategy"
    return StrategyDSL(
        name=short_name,
        description=f"Compiled from plain-English thesis: {prompt.strip()}",
        universe=universe,
        timeframe=timeframe,  # type: ignore[arg-type]
        entry_rules=entry_rules,
        exit_rules=exit_rules,
        risk=risk,
        source_prompt=prompt,
    )


async def compile_strategy(prompt: str) -> dict[str, Any]:
    """Compile plain English into a validated StrategyDSL.

    Uses OpenAI structured JSON output when OPENAI_API_KEY is configured,
    falling back seamlessly to the deterministic rule-based compiler.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        dsl = compile_rule_based(prompt)
        return {"compiler": "deterministic_nlp", "dsl": dsl}

    schema = StrategyDSL.model_json_schema()
    system_msg = (
        "You are an Indian equities quant compiler. Convert the user's plain-English "
        "trading idea into a strict White-Box StrategyDSL JSON object for NSE equities. "
        "Never invent non-NSE tickers. Default compliance_mode to 'white_box_paper_only'."
    )
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                    "messages": [
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": prompt},
                    ],
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "StrategyDSL", "schema": schema},
                    },
                    "temperature": 0.1,
                },
            )
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"]
            dsl = StrategyDSL.model_validate(json.loads(raw))
            dsl.source_prompt = prompt
            return {"compiler": "llm_structured", "dsl": dsl}
    except Exception:
        dsl = compile_rule_based(prompt)
        return {"compiler": "deterministic_nlp_fallback", "dsl": dsl}
