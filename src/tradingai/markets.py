"""Market Movers (Top Gainers/Losers), Market Breadth, Sector Performance & Global Search."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from tradingai.data import MarketDataService
from tradingai.screener import INSTRUMENT_MAP, NSE_INSTRUMENTS

NIFTY50_SET = {
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "SBIN",
    "KOTAKBANK", "AXISBANK", "WIPRO", "HCLTECH", "TECHM", "BHARTIARTL",
    "ITC", "LT", "TATAMOTORS", "MARUTI", "SUNPHARMA", "CIPLA", "DRREDDY", "DIVISLAB",
}

INDEX_LIST: list[dict[str, str]] = [
    {"symbol": "NIFTY50", "name": "NIFTY 50", "exchange": "NSE", "type": "INDEX"},
    {"symbol": "SENSEX", "name": "SENSEX", "exchange": "BSE", "type": "INDEX"},
    {"symbol": "BANKNIFTY", "name": "BANK NIFTY", "exchange": "NSE", "type": "INDEX"},
    {"symbol": "NIFTYIT", "name": "NIFTY IT", "exchange": "NSE", "type": "INDEX"},
]


def _lookback_bars(timeframe: Literal["1d", "1w", "1m"]) -> int:
    return {"1d": 1, "1w": 5, "1m": 21}[timeframe]


def get_market_movers(
    data_service: MarketDataService,
    direction: Literal["gainers", "losers"] = "gainers",
    universe: str = "ALL",
    timeframe: Literal["1d", "1w", "1m"] = "1d",
    sort_by: Literal["pct", "abs", "volume"] = "pct",
    watchlist: list[str] | None = None,
) -> dict[str, Any]:
    """Compute Top Gainers or Top Losers deterministically from verified/cached OHLCV data."""
    uni = universe.upper()
    if uni == "WATCHLIST":
        target_symbols = [s.upper() for s in (watchlist or [])]
    elif uni == "BSE":
        # Currently cached equities are NSE-listed; return honest empty if BSE-only requested
        target_symbols = []
    elif uni in {"NIFTY50", "NIFTY 50", "NIFTY100", "NIFTY 100", "NIFTY500", "NIFTY 500"}:
        target_symbols = [item["symbol"] for item in NSE_INSTRUMENTS if item["symbol"] in NIFTY50_SET]
    else:
        target_symbols = [item["symbol"] for item in NSE_INSTRUMENTS]

    lookback = _lookback_bars(timeframe)
    data_service.prefetch_symbols(target_symbols)
    movers: list[dict[str, Any]] = []
    unavailable_count = 0
    live_hits = 0

    for sym in target_symbols:
        df = data_service.get_ohlcv(sym)
        if data_service.get_source(sym) == "yahoo_realtime":
            live_hits += 1
        if df.empty or len(df) <= lookback:
            unavailable_count += 1
            continue

        latest_price = float(df["close"].iloc[-1])
        ref_price = float(df["close"].iloc[-1 - lookback])
        if ref_price <= 0:
            unavailable_count += 1
            continue

        abs_chg = round(latest_price - ref_price, 2)
        pct_chg = round(((latest_price / ref_price) - 1.0) * 100.0, 2)

        if direction == "gainers" and pct_chg <= 0:
            continue
        if direction == "losers" and pct_chg >= 0:
            continue

        meta = INSTRUMENT_MAP.get(
            sym,
            {"symbol": sym, "company_name": sym, "exchange": "NSE", "sector": "Equities"},
        )
        movers.append(
            {
                "symbol": sym,
                "company_name": meta["company_name"],
                "exchange": meta["exchange"],
                "sector": meta["sector"],
                "latest_price": round(latest_price, 2),
                "abs_change": abs_chg,
                "pct_change": pct_chg,
                "volume": int(df["volume"].iloc[-1]),
                "data_timestamp": str(df["date"].iloc[-1]),
            }
        )

    if sort_by == "volume":
        movers.sort(key=lambda x: x["volume"], reverse=True)
    elif sort_by == "abs":
        movers.sort(key=lambda x: abs(x["abs_change"]), reverse=True)
    else:
        movers.sort(key=lambda x: x["pct_change"], reverse=(direction == "gainers"))

    is_live = live_hits > 0
    disclaimer = (
        "Ranking depends on the selected market universe and time period. "
        + ("Quotes sourced from Yahoo Finance open-source feed." if is_live else "Data reflects end-of-day / cached bars.")
    )
    if direction == "losers":
        disclaimer += " Declining stocks are not guaranteed investment opportunities."

    return {
        "direction": direction,
        "universe": universe,
        "timeframe": timeframe,
        "sort_by": sort_by,
        "count": len(movers),
        "unavailable_count": unavailable_count,
        "data_freshness": "Live Online Open-Source Feed (Yahoo Finance)" if is_live else "End-of-day / Cached bars",
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "disclaimer": disclaimer,
        "items": movers,
    }


def get_market_dashboard(data_service: MarketDataService) -> dict[str, Any]:
    """Compute Market Overview: indices, market breadth, and sector performance."""
    all_symbols = [idx["symbol"] for idx in INDEX_LIST] + [item["symbol"] for item in NSE_INSTRUMENTS]
    data_service.prefetch_symbols(all_symbols)

    indices_data = []
    live_hits = 0
    for idx in INDEX_LIST:
        df = data_service.get_ohlcv(idx["symbol"])
        if data_service.get_source(idx["symbol"]) == "yahoo_realtime":
            live_hits += 1
        if len(df) >= 2:
            last = float(df["close"].iloc[-1])
            prev = float(df["close"].iloc[-2])
            chg_pct = round(((last / prev) - 1.0) * 100.0, 2)
            bars = df.tail(90)[["date", "close"]].to_dict(orient="records")
            indices_data.append(
                {
                    **idx,
                    "close": round(last, 2),
                    "change_pct": chg_pct,
                    "as_of": str(df["date"].iloc[-1]),
                    "bars": bars,
                    "summary": f"{idx['name']} moved {'up' if chg_pct >= 0 else 'down'} {abs(chg_pct)}% on {df['date'].iloc[-1]}.",
                }
            )

    advancing = 0
    declining = 0
    unchanged = 0
    sector_buckets: dict[str, list[float]] = {}

    for item in NSE_INSTRUMENTS:
        df = data_service.get_ohlcv(item["symbol"])
        if data_service.get_source(item["symbol"]) == "yahoo_realtime":
            live_hits += 1
        if len(df) < 2:
            continue
        last = float(df["close"].iloc[-1])
        prev = float(df["close"].iloc[-2])
        pct = ((last / prev) - 1.0) * 100.0 if prev > 0 else 0.0
        if pct > 0.05:
            advancing += 1
        elif pct < -0.05:
            declining += 1
        else:
            unchanged += 1
        sector_buckets.setdefault(item["sector"], []).append(pct)

    sectors = [
        {
            "sector": sec,
            "avg_change_pct": round(sum(vals) / len(vals), 2),
            "stock_count": len(vals),
        }
        for sec, vals in sorted(sector_buckets.items())
    ]

    is_live = live_hits > 0
    return {
        "market_status": "Live Online Open-Source Feed (Yahoo Finance)" if is_live else "Cached / Offline Snapshot",
        "is_demo_data": True,
        "is_realtime": is_live,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "indices": indices_data,
        "breadth": {
            "advancing": advancing,
            "declining": declining,
            "unchanged": unchanged,
            "total": advancing + declining + unchanged,
        },
        "sectors": sectors,
    }


def global_search(
    query: str,
    strategies: list[dict[str, Any]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Search across NSE instruments, supported indices, and saved strategies."""
    q = query.strip().lower()
    if not q:
        return {"stocks": [], "indices": [], "strategies": []}

    stocks = [
        item
        for item in NSE_INSTRUMENTS
        if q in item["symbol"].lower() or q in item["company_name"].lower() or q in item["sector"].lower()
    ][:8]

    indices = [
        idx
        for idx in INDEX_LIST
        if q in idx["symbol"].lower() or q in idx["name"].lower()
    ]

    matched_strats = [
        {"id": s["id"], "name": s["name"], "version": s["version"]}
        for s in (strategies or [])
        if q in s["name"].lower()
    ][:5]

    return {"stocks": stocks, "indices": indices, "strategies": matched_strats}
