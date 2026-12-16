"""AI News Intelligence & AI Alerts Engine."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from typing import Any

from tradingai.data import MarketDataService


def get_news_intelligence(symbol: str | None = None) -> dict[str, Any]:
    """Provider-independent news intelligence (never fabricates news or sentiment)."""
    has_provider = bool(os.getenv("NEWS_API_KEY") or os.getenv("ALPHA_VANTAGE_KEY"))
    target = symbol.strip().upper() if symbol else "MARKET"
    if not has_provider:
        return {
            "symbol": target,
            "available": False,
            "verified_announcements": [],
            "news_items": [],
            "note": (
                "No licensed news API key (NEWS_API_KEY / ALPHA_VANTAGE_KEY) is configured. "
                "ARTHA does not fabricate news, earnings updates, or sentiment scores."
            ),
            "guidance": "Always distinguish unverified social-media rumors from official NSE/BSE corporate announcements.",
        }
    return {
        "symbol": target,
        "available": True,
        "verified_announcements": [],
        "news_items": [],
        "note": "News provider configured.",
    }


def evaluate_alerts(
    rules: list[dict[str, Any]],
    data_service: MarketDataService,
) -> list[dict[str, Any]]:
    """Evaluate user alert rules against verified/cached market bars."""
    evaluated: list[dict[str, Any]] = []
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    for rule in rules:
        sym = str(rule["symbol"]).upper()
        atype = rule["alert_type"]
        threshold = float(rule.get("threshold", 0.0))
        df = data_service.get_ohlcv(sym)
        if df.empty or len(df) < 21:
            evaluated.append({**rule, "triggered": False, "status": "UNAVAILABLE", "checked_at": now})
            continue

        last_close = float(df["close"].iloc[-1])
        high_20 = float(df["high"].iloc[-21:-1].max())
        avg_vol20 = float(df["volume"].iloc[-21:-1].mean())
        last_vol = float(df["volume"].iloc[-1])
        vol_ratio = last_vol / max(avg_vol20, 1.0)

        triggered = False
        message = f"{sym} latest close {last_close:.2f}"
        if atype == "price_above" and last_close >= threshold:
            triggered = True
            message = f"{sym} crossed above {threshold:.2f} (latest: {last_close:.2f})."
        elif atype == "price_below" and last_close <= threshold:
            triggered = True
            message = f"{sym} dropped below {threshold:.2f} (latest: {last_close:.2f})."
        elif atype == "breakout" and last_close > high_20:
            triggered = True
            message = f"{sym} broke above 20-bar high {high_20:.2f} (latest: {last_close:.2f})."
        elif atype == "volume_spike" and vol_ratio >= max(threshold, 1.5):
            triggered = True
            message = f"{sym} volume spike {vol_ratio:.2f}x 20-day average."

        evaluated.append(
            {
                **rule,
                "latest_price": round(last_close, 2),
                "triggered": triggered,
                "message": message,
                "data_timestamp": str(df["date"].iloc[-1]),
                "checked_at": now,
            }
        )
    return evaluated
