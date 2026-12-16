"""Tests for AI Trading Intelligence modular services & API endpoints."""

from fastapi.testclient import TestClient

from tradingai.api import app


def test_ai_scanner_india_and_global() -> None:
    client = TestClient(app)

    nse = client.get("/api/intelligence/scanner?universe=NSE_CORE&setup=ALL")
    assert nse.status_code == 200
    assert nse.json()["exchange"] == "NSE"
    assert nse.json()["matched_count"] > 0

    us = client.get("/api/intelligence/scanner?universe=US_TECH&setup=ALL")
    assert us.status_code == 200
    assert us.json()["currency"] == "USD"
    assert us.json()["matched_count"] > 0


def test_entry_exit_time_machine_budget_and_alerts() -> None:
    client = TestClient(app)

    ep = client.get("/api/intelligence/entry-plan/TCS")
    assert ep.status_code == 200
    assert ep.json()["entry_zone"]["low"] > 0
    assert ep.json()["stop_loss"] < ep.json()["entry_zone"]["high"]

    ex = client.get(f"/api/intelligence/exit-plan/TCS?entry_price={ep.json()['latest_price']}")
    assert ex.status_code == 200
    assert len(ex.json()["targets"]) == 3
    assert len(ex.json()["scenarios"]) == 3

    tm = client.post(
        "/api/intelligence/time-machine",
        json={"symbol": "RELIANCE", "style": "momentum", "capital": 100000},
    )
    assert tm.status_code == 200
    assert tm.json()["monte_carlo_simulation"]["paths_simulated"] == 10000

    bm = client.post(
        "/api/intelligence/budget-plan",
        json={
            "capital": 100000,
            "risk_per_trade_pct": 1.0,
            "market": "NSE",
            "symbol": "TCS",
            "entry_price": 3000,
            "stop_loss_price": 2910,
        },
    )
    assert bm.status_code == 200
    assert bm.json()["quantity"] > 0
    assert bm.json()["risk_guardian_decision"]["approved"] is True

    # Alerts CRUD & evaluation
    al = client.post("/api/intelligence/alerts", json={"symbol": "TCS", "alert_type": "price_above", "threshold": 1.0})
    assert al.status_code == 200
    aid = al.json()["id"]
    listed = client.get("/api/intelligence/alerts")
    assert listed.status_code == 200
    assert any(a["id"] == aid and a["triggered"] is True for a in listed.json())
    assert client.delete(f"/api/intelligence/alerts/{aid}").status_code == 200


def test_indian_pulse_news_and_global_analyst() -> None:
    client = TestClient(app)

    pulse = client.get("/api/intelligence/indian-pulse")
    assert pulse.status_code == 200
    assert pulse.json()["session"]["timezone"] == "Asia/Kolkata (IST)"
    assert pulse.json()["derivatives_and_institutional"]["option_chain_oi_pcr"]["available"] is False

    news = client.get("/api/intelligence/news?symbol=TCS")
    assert news.status_code == 200
    assert news.json()["available"] is False

    ga = client.post("/api/intelligence/global-analyst", json={"question": "Analyze AAPL technicals"})
    assert ga.status_code == 200
    assert ga.json()["instrument"] == "AAPL"
    assert ga.json()["currency"] == "USD"
    assert len(ga.json()["tool_calls"]) >= 1
