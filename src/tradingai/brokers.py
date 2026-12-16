"""Modular Broker Adapter Architecture (Paper Trading Active; Live Execution Gated)."""

from __future__ import annotations

from abc import ABC, abstractmethod
import os
from typing import Any


class BaseBrokerAdapter(ABC):
    """Provider-independent broker adapter interface."""

    name: str
    is_live: bool = False

    @abstractmethod
    def test_connection(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def get_funds(self) -> dict[str, Any]:
        raise NotImplementedError

    def place_live_order(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise PermissionError(
            "Live order execution is disabled by default (SEBI Phase 1). "
            "Use Paper Trading or complete SEBI/exchange/broker compliance."
        )


class PaperBrokerAdapter(BaseBrokerAdapter):
    """Default virtual broker adapter backed by ARTHA's persistent paper engine."""

    name = "artha_paper_engine"
    is_live = False

    def test_connection(self) -> dict[str, Any]:
        return {"connected": True, "mode": "PAPER_TRADING_ACTIVE", "message": "Paper trading engine ready."}

    def get_funds(self) -> dict[str, Any]:
        return {"mode": "PAPER", "currency": "INR"}


class ZerodhaKiteBrokerAdapter(BaseBrokerAdapter):
    """Zerodha Kite Connect adapter (OAuth + static IP required for live orders)."""

    name = "zerodha_kite"
    is_live = True

    def __init__(self) -> None:
        self.api_key = os.getenv("KITE_API_KEY", "").strip()
        self.access_token = os.getenv("KITE_ACCESS_TOKEN", "").strip()

    def test_connection(self) -> dict[str, Any]:
        if not self.api_key or not self.access_token:
            return {
                "connected": False,
                "status": "NOT CONFIGURED",
                "message": "KITE_API_KEY / KITE_ACCESS_TOKEN not configured.",
            }
        return {
            "connected": False,
            "status": "CREDENTIALS_PRESENT_LIVE_DISABLED",
            "message": "Kite credentials present; live execution disabled in Phase 1.",
        }

    def get_funds(self) -> dict[str, Any]:
        return {"connected": False, "reason": "Live broker session not active."}


class UpstoxBrokerAdapter(BaseBrokerAdapter):
    """Upstox API v2 adapter."""

    name = "upstox"
    is_live = True

    def __init__(self) -> None:
        self.api_key = os.getenv("UPSTOX_API_KEY", "").strip()
        self.access_token = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()

    def test_connection(self) -> dict[str, Any]:
        if not self.api_key or not self.access_token:
            return {
                "connected": False,
                "status": "NOT CONFIGURED",
                "message": "UPSTOX_API_KEY / UPSTOX_ACCESS_TOKEN not configured.",
            }
        return {
            "connected": False,
            "status": "CREDENTIALS_PRESENT_LIVE_DISABLED",
            "message": "Upstox credentials present; live execution disabled in Phase 1.",
        }

    def get_funds(self) -> dict[str, Any]:
        return {"connected": False, "reason": "Live broker session not active."}


def get_broker_status() -> dict[str, Any]:
    """Return honest paper vs live broker connection status."""
    paper = PaperBrokerAdapter().test_connection()
    kite = ZerodhaKiteBrokerAdapter().test_connection()
    upstox = UpstoxBrokerAdapter().test_connection()
    live_connected = False
    return {
        "banner": "PAPER TRADING ACTIVE — LIVE BROKER NOT CONNECTED",
        "live_trading_enabled": False,
        "paper_engine": paper,
        "live_adapters": {
            "zerodha_kite": kite,
            "upstox": upstox,
        },
        "live_connected": live_connected,
    }
