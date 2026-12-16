"""Institutional Activity Intelligence (India FII/DII & US SEC/Congressional disclosures)."""

from __future__ import annotations

import os
from typing import Any, Literal


def get_institutional_activity(region: Literal["IN", "US"] = "IN") -> dict[str, Any]:
    """Return structured institutional activity status without fabricating disclosures."""
    if region == "US":
        has_sec = bool(os.getenv("SEC_API_KEY") or os.getenv("QUIVER_API_KEY"))
        return {
            "region": "US",
            "methodology": "SEC Form 4 / 13F & Public Congressional Disclosures",
            "available": has_sec,
            "status": "ACTIVE" if has_sec else "NOT CONFIGURED",
            "disclosures": [],
            "note": (
                "No SEC/Congressional disclosure API key (SEC_API_KEY / QUIVER_API_KEY) configured. "
                "ARTHA never fabricates insider or congressional trades."
            ),
            "disclaimer": "Public disclosures are delayed reports and do not prove insider knowledge or predict future returns.",
        }

    has_in = bool(os.getenv("KITE_API_KEY") or os.getenv("NSE_DATA_API_KEY"))
    return {
        "region": "IN",
        "methodology": "NSE/BSE FII & DII Provisional Cash/F&O & Bulk/Block Deals",
        "available": has_in,
        "status": "ACTIVE" if has_in else "NOT CONFIGURED",
        "disclosures": [],
        "note": (
            "No authorized Indian exchange/broker institutional feed (NSE_DATA_API_KEY / KITE_API_KEY) configured. "
            "ARTHA never fabricates FII/DII or bulk deal numbers."
        ),
        "disclaimer": "Institutional flow data is informational only and not a standalone buy/sell signal.",
    }
