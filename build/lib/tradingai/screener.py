"""Deterministic Dynamic Stock Screener & Company Detail Inspector."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from tradingai.data import MarketDataService
from tradingai.dsl import IndicatorSpec, StrategyDSL
from tradingai.indicators import compute_indicator, evaluate_condition

NSE_INSTRUMENTS: list[dict[str, str]] = [
    {"symbol": "RELIANCE", "company_name": "Reliance Industries Ltd.", "exchange": "NSE", "sector": "Energy & Retail"},
    {"symbol": "TCS", "company_name": "Tata Consultancy Services Ltd.", "exchange": "NSE", "sector": "IT"},
    {"symbol": "HDFCBANK", "company_name": "HDFC Bank Ltd.", "exchange": "NSE", "sector": "Banking"},
    {"symbol": "INFY", "company_name": "Infosys Ltd.", "exchange": "NSE", "sector": "IT"},
    {"symbol": "ICICIBANK", "company_name": "ICICI Bank Ltd.", "exchange": "NSE", "sector": "Banking"},
    {"symbol": "SBIN", "company_name": "State Bank of India", "exchange": "NSE", "sector": "Banking"},
    {"symbol": "KOTAKBANK", "company_name": "Kotak Mahindra Bank Ltd.", "exchange": "NSE", "sector": "Banking"},
    {"symbol": "AXISBANK", "company_name": "Axis Bank Ltd.", "exchange": "NSE", "sector": "Banking"},
    {"symbol": "WIPRO", "company_name": "Wipro Ltd.", "exchange": "NSE", "sector": "IT"},
    {"symbol": "HCLTECH", "company_name": "HCL Technologies Ltd.", "exchange": "NSE", "sector": "IT"},
    {"symbol": "TECHM", "company_name": "Tech Mahindra Ltd.", "exchange": "NSE", "sector": "IT"},
    {"symbol": "BHARTIARTL", "company_name": "Bharti Airtel Ltd.", "exchange": "NSE", "sector": "Telecom"},
    {"symbol": "ITC", "company_name": "ITC Ltd.", "exchange": "NSE", "sector": "FMCG"},
    {"symbol": "LT", "company_name": "Larsen & Toubro Ltd.", "exchange": "NSE", "sector": "Infrastructure"},
    {"symbol": "TATAMOTORS", "company_name": "Tata Motors Ltd.", "exchange": "NSE", "sector": "Auto"},
    {"symbol": "MARUTI", "company_name": "Maruti Suzuki India Ltd.", "exchange": "NSE", "sector": "Auto"},
    {"symbol": "SUNPHARMA", "company_name": "Sun Pharmaceutical Industries Ltd.", "exchange": "NSE", "sector": "Pharma"},
    {"symbol": "CIPLA", "company_name": "Cipla Ltd.", "exchange": "NSE", "sector": "Pharma"},
    {"symbol": "DRREDDY", "company_name": "Dr. Reddy's Laboratories Ltd.", "exchange": "NSE", "sector": "Pharma"},
    {"symbol": "DIVISLAB", "company_name": "Divi's Laboratories Ltd.", "exchange": "NSE", "sector": "Pharma"},
]

INSTRUMENT_MAP: dict[str, dict[str, str]] = {item["symbol"]: item for item in NSE_INSTRUMENTS}


def _safe_round(val: Any) -> float | None:
    try:
        f = float(val)
        return None if f != f else round(f, 2)
    except Exception:
        return None


def screen_strategy(
    dsl: StrategyDSL,
    data_service: MarketDataService,
    scope: Literal["all_nse", "universe"] = "all_nse",
) -> dict[str, Any]:
    """Deterministically evaluate strategy entry conditions across NSE instruments."""
    if scope == "universe":
        target_symbols = [s.upper() for s in dsl.universe]
    else:
        target_symbols = list(INSTRUMENT_MAP.keys())
        for s in dsl.universe:
            if s.upper() not in INSTRUMENT_MAP:
                target_symbols.append(s.upper())

    matched: list[dict[str, Any]] = []
    failed_symbols: list[dict[str, str]] = []
    evaluated_count = 0

    for sym in target_symbols:
        df = data_service.get_ohlcv(sym)
        if df.empty or len(df) < 30:
            failed_symbols.append({"symbol": sym, "reason": "Insufficient historical candles (< 30 bars)"})
            continue

        evaluated_count += 1
        df = df.reset_index(drop=True)

        cond_results: list[dict[str, Any]] = []
        bools: list[bool] = []
        for cond in dsl.entry_rules:
            series = evaluate_condition(df, cond)
            is_true = bool(series.iloc[-1])
            bools.append(is_true)
            cond_results.append(
                {
                    "rule": cond.describe(),
                    "explanation": cond.explain_beginner(),
                    "matched": is_true,
                }
            )

        overall_match = all(bools) if dsl.entry_logic == "AND" else any(bools)
        if not overall_match:
            continue

        last_close = float(df["close"].iloc[-1])
        prev_close = float(df["close"].iloc[-2]) if len(df) >= 2 else last_close
        chg_pct = round(((last_close / prev_close) - 1.0) * 100.0, 2) if prev_close > 0 else 0.0

        rsi14 = _safe_round(compute_indicator(df, IndicatorSpec(name="rsi", period=14)).iloc[-1])
        ema50 = _safe_round(compute_indicator(df, IndicatorSpec(name="ema", period=50)).iloc[-1])
        sma20 = _safe_round(compute_indicator(df, IndicatorSpec(name="sma", period=20)).iloc[-1])
        macd = _safe_round(compute_indicator(df, IndicatorSpec(name="macd")).iloc[-1])
        macd_sig = _safe_round(compute_indicator(df, IndicatorSpec(name="macd_signal")).iloc[-1])

        meta = INSTRUMENT_MAP.get(
            sym,
            {"symbol": sym, "company_name": sym, "exchange": "NSE", "sector": "Equities"},
        )
        matched_rules = [c["rule"] for c in cond_results if c["matched"]]
        matched.append(
            {
                "symbol": sym,
                "company_name": meta["company_name"],
                "exchange": meta["exchange"],
                "sector": meta["sector"],
                "latest_price": round(last_close, 2),
                "change_pct": chg_pct,
                "indicators": {
                    "rsi_14": rsi14,
                    "ema_50": ema50,
                    "sma_20": sma20,
                    "macd": macd,
                    "macd_signal": macd_sig,
                },
                "matched_conditions": matched_rules,
                "why_matched": f"Matched ({dsl.entry_logic}): " + "; ".join(matched_rules),
                "data_timestamp": str(df["date"].iloc[-1]),
                "data_source": "DuckDB Market Cache (End-of-Day / Demo Snapshot)",
            }
        )

    return {
        "strategy_name": dsl.name,
        "entry_logic": dsl.entry_logic,
        "scope": scope,
        "evaluated_count": evaluated_count,
        "matched_count": len(matched),
        "failed_count": len(failed_symbols),
        "failed_symbols": failed_symbols,
        "data_source": "DuckDB Market Cache (End-of-Day / Demo Snapshot)",
        "data_freshness": "End-of-day / Cached bars (Not live streaming ticks)",
        "ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "matched": matched,
    }


def get_company_detail(
    symbol: str,
    data_service: MarketDataService,
    dsl: StrategyDSL | None = None,
) -> dict[str, Any]:
    """Return company metadata, chart OHLCV bars, indicators, and condition breakdown."""
    sym = symbol.strip().upper().replace(".NS", "")
    df = data_service.get_ohlcv(sym)
    if df.empty:
        raise ValueError(f"No market data available for {sym}")

    df = df.reset_index(drop=True)
    meta = INSTRUMENT_MAP.get(
        sym,
        {"symbol": sym, "company_name": sym, "exchange": "NSE", "sector": "Equities"},
    )
    last_close = float(df["close"].iloc[-1])
    prev_close = float(df["close"].iloc[-2]) if len(df) >= 2 else last_close
    chg_pct = round(((last_close / prev_close) - 1.0) * 100.0, 2) if prev_close > 0 else 0.0

    indicators = {
        "rsi_14": _safe_round(compute_indicator(df, IndicatorSpec(name="rsi", period=14)).iloc[-1]),
        "ema_50": _safe_round(compute_indicator(df, IndicatorSpec(name="ema", period=50)).iloc[-1]),
        "sma_20": _safe_round(compute_indicator(df, IndicatorSpec(name="sma", period=20)).iloc[-1]),
        "macd": _safe_round(compute_indicator(df, IndicatorSpec(name="macd")).iloc[-1]),
        "macd_signal": _safe_round(compute_indicator(df, IndicatorSpec(name="macd_signal")).iloc[-1]),
    }

    condition_breakdown: list[dict[str, Any]] = []
    historical_matches: list[str] = []
    if dsl is not None:
        series_list = []
        for cond in dsl.entry_rules:
            s = evaluate_condition(df, cond)
            series_list.append(s)
            condition_breakdown.append(
                {
                    "rule": cond.describe(),
                    "explanation": cond.explain_beginner(),
                    "matched": bool(s.iloc[-1]),
                }
            )
        if series_list:
            combined = series_list[0].copy()
            for s in series_list[1:]:
                combined = (combined & s) if dsl.entry_logic == "AND" else (combined | s)
            historical_matches = df.loc[combined, "date"].tail(10).tolist()

    bars = df.tail(90).to_dict(orient="records")
    return {
        **meta,
        "latest_price": round(last_close, 2),
        "change_pct": chg_pct,
        "data_timestamp": str(df["date"].iloc[-1]),
        "indicators": indicators,
        "condition_breakdown": condition_breakdown,
        "historical_match_dates": historical_matches,
        "bars": bars,
    }
