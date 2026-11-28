"""Tests for Independent Risk Guardian, Multi-Agent Pipeline, and Auth/API isolation."""

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from tradingai.agents import ArthaOrchestrator
from tradingai.api import app
from tradingai.data import MarketDataService
from tradingai.risk_engine import PortfolioState, RiskGuardian, RiskLimits, TradeProposal


def test_risk_guardian_approves_valid_trade() -> None:
    guardian = RiskGuardian()
    decision = guardian.evaluate(
        proposal=TradeProposal(symbol="TCS", side="BUY", quantity=5, price=3000.0, stop_loss_pct=3.0),
        portfolio=PortfolioState(total_equity=100_000.0, available_cash=100_000.0),
        limits=RiskLimits(),
    )
    assert decision.approved is True
    assert decision.status == "APPROVED"


def test_risk_guardian_rejects_violations_and_kill_switch() -> None:
    guardian = RiskGuardian()
    portfolio = PortfolioState(total_equity=100_000.0, available_cash=100_000.0, daily_pnl_inr=-4_000.0)

    # Exceeds max_position_value_inr (50,000) & missing stop-loss & daily loss breached & kill switch active
    limits = RiskLimits(kill_switch_active=True, max_position_value_inr=10_000.0, blocked_symbols=["YESBANK"])
    decision = guardian.evaluate(
        proposal=TradeProposal(symbol="YESBANK", side="BUY", quantity=1000, price=20.0, stop_loss_pct=None),
        portfolio=portfolio,
        limits=limits,
    )
    assert decision.approved is False
    assert decision.status == "REJECTED"
    assert any("kill switch" in r.lower() for r in decision.reasons)
    assert any("blocked" in r.lower() for r in decision.reasons)
    assert any("stop-loss" in r.lower() for r in decision.reasons)
    assert any("daily loss" in r.lower() for r in decision.reasons)


def test_risk_guardian_fail_closed_on_invalid_equity() -> None:
    guardian = RiskGuardian()
    decision = guardian.evaluate(
        proposal=TradeProposal(symbol="TCS", side="BUY", quantity=1, price=3000.0, stop_loss_pct=2.0),
        portfolio=PortfolioState(total_equity=0.0, available_cash=0.0),
        limits=RiskLimits(),
    )
    assert decision.approved is False
    assert decision.status == "REJECTED"


def test_multi_agent_orchestrator_end_to_end(tmp_path: Path) -> None:
    svc = MarketDataService(db_path=tmp_path / "agents.duckdb", allow_network=False)
    orch = ArthaOrchestrator(data_service=svc)
    report = asyncio.run(
        orch.run_research_pipeline(
            "Buy Reliance when RSI(14) is below 45 and price is above 20 EMA, 3% SL, 7% target."
        )
    )
    assert report["technical_snapshots"][0]["symbol"] == "RELIANCE"
    assert "reproducibility" in report["backtest"]
    assert "verdict" in report["adversarial_review"]
    assert any(c["category"] == "Concentration Risk" for c in report["adversarial_review"]["challenges"])


def test_api_auth_and_risk_guarded_paper_order() -> None:
    client = TestClient(app)
    reg = client.post(
        "/api/auth/register",
        json={"email": "quant@artha.in", "password": "strongpassword123", "full_name": "Quant Tester"},
    )
    # Handle re-runs cleanly if DB already has user
    if reg.status_code == 409:
        reg = client.post(
            "/api/auth/login",
            json={"email": "quant@artha.in", "password": "strongpassword123"},
        )
    assert reg.status_code == 200
    token = reg.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    client.post("/api/paper/reset", json={"initial_capital": 100_000}, headers=headers)
    # Oversized order (100 * 3000 = 3,00,000 > 50,000 max_position_value_inr) must be REJECTED (403)
    rej = client.post(
        "/api/paper/order",
        json={"symbol": "TCS", "side": "BUY", "quantity": 100, "price": 3000.0, "stop_loss_pct": 3.0},
        headers=headers,
    )
    assert rej.status_code == 403
    assert rej.json()["detail"]["risk_decision"]["status"] == "REJECTED"

    # Valid order (5 * 3000 = 15,000) must be APPROVED & FILLED
    ok = client.post(
        "/api/paper/order",
        json={"symbol": "TCS", "side": "BUY", "quantity": 5, "price": 3000.0, "stop_loss_pct": 3.0},
        headers=headers,
    )
    assert ok.status_code == 200
    assert ok.json()["risk_decision"]["status"] == "APPROVED"
    assert ok.json()["order"]["status"] == "FILLED_PAPER"
