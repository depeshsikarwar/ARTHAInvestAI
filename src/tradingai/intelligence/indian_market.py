"""Indian Market Specialisation: IST session status, NSE/BSE holidays, indices & derivatives readiness."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from tradingai.data import MarketDataService

IST = timezone(timedelta(hours=5, minutes=30))

NSE_HOLIDAYS_2026: list[dict[str, str]] = [
    {"date": "2026-01-26", "occasion": "Republic Day"},
    {"date": "2026-03-03", "occasion": "Holi"},
    {"date": "2026-03-26", "occasion": "Ram Navami"},
    {"date": "2026-03-31", "occasion": "Mahavir Jayanti"},
    {"date": "2026-04-03", "occasion": "Good Friday"},
    {"date": "2026-04-14", "occasion": "Dr. Baba Saheb Ambedkar Jayanti"},
    {"date": "2026-05-01", "occasion": "Maharashtra Day"},
    {"date": "2026-08-15", "occasion": "Independence Day"},
    {"date": "2026-10-02", "occasion": "Mahatma Gandhi Jayanti"},
    {"date": "2026-10-20", "occasion": "Dussehra"},
    {"date": "2026-11-08", "occasion": "Diwali (Laxmi Pujan)"},
    {"date": "2026-11-24", "occasion": "Gurunanak Jayanti"},
    {"date": "2026-12-25", "occasion": "Christmas"},
]


def get_ist_session_status(now_utc: datetime | None = None) -> dict[str, Any]:
    now_ist = (now_utc or datetime.now(timezone.utc)).astimezone(IST)
    today_str = now_ist.strftime("%Y-%m-%d")
    holiday = next((h for h in NSE_HOLIDAYS_2026 if h["date"] == today_str), None)
    if holiday:
        status = f"CLOSED (Holiday: {holiday['occasion']})"
    elif now_ist.weekday() >= 5:
        status = "CLOSED (Weekend)"
    else:
        hhmm = now_ist.hour * 100 + now_ist.minute
        if 900 <= hhmm < 908:
            status = "PRE-OPEN SESSION (09:00–09:08 IST)"
        elif 915 <= hhmm <= 1530:
            status = "NORMAL MARKET OPEN (09:15–15:30 IST)"
        else:
            status = "CLOSED (After Hours)"

    return {
        "timezone": "Asia/Kolkata (IST)",
        "current_ist": now_ist.strftime("%Y-%m-%d %H:%M IST"),
        "session_status": status,
        "upcoming_holidays": [h for h in NSE_HOLIDAYS_2026 if h["date"] >= today_str][:5],
    }


def get_indian_market_pulse(data_service: MarketDataService) -> dict[str, Any]:
    """Return Indian indices snapshot, IST session status, and honest F&O/VIX/FII-DII availability."""
    indices = []
    for sym, label in [("NIFTY50", "NIFTY 50"), ("BANKNIFTY", "BANK NIFTY"), ("FINNIFTY", "FINNIFTY"), ("SENSEX", "SENSEX")]:
        df = data_service.get_ohlcv(sym)
        if len(df) >= 2:
            last = float(df["close"].iloc[-1])
            prev = float(df["close"].iloc[-2])
            chg = round(((last / prev) - 1.0) * 100.0, 2) if prev > 0 else 0.0
            indices.append({"symbol": sym, "name": label, "close": round(last, 2), "pct_change": chg, "as_of": str(df["date"].iloc[-1])})

    return {
        "session": get_ist_session_status(),
        "indices": indices,
        "derivatives_and_institutional": {
            "option_chain_oi_pcr": {
                "available": False,
                "reason": "Live NSE Option Chain, Open Interest, and Put-Call Ratio require an authorized broker/NSE feed.",
            },
            "india_vix": {
                "available": False,
                "reason": "Live India VIX requires an authorized exchange feed.",
            },
            "fii_dii_activity": {
                "available": False,
                "reason": "Daily FII/DII cash & F&O provisional data requires an authorized NSE/NSDL feed.",
            },
        },
        "charges_model": "NSE Delivery (₹0 brokerage, 0.1% STT) & Intraday (max ₹20/order, 0.025% sell STT, 18% GST) active in backtests.",
    }
