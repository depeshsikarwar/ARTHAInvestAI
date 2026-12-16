"""Tests for System Health Monitor, Institutional Activity, and Trading Journal."""

from fastapi.testclient import TestClient

from tradingai.api import app


def test_system_health_monitor_and_institutional() -> None:
    client = TestClient(app)

    hm = client.get("/api/intelligence/health-monitor")
    assert hm.status_code == 200
    data = hm.json()
    assert data["summary"]["FAIL"] == 0
    assert data["summary"]["PASS"] >= 9
    assert data["summary"]["NOT CONFIGURED"] >= 1
    assert any(c["module_name"] == "Risk Guardian" and c["status"] == "PASS" for c in data["checks"])

    inst_in = client.get("/api/intelligence/institutional?region=IN")
    assert inst_in.status_code == 200
    assert inst_in.json()["region"] == "IN"

    inst_us = client.get("/api/intelligence/institutional?region=US")
    assert inst_us.status_code == 200
    assert inst_us.json()["region"] == "US"


def test_trading_journal_crud() -> None:
    client = TestClient(app)

    created = client.post(
        "/api/intelligence/journal",
        json={
            "symbol": "TCS",
            "side": "BUY",
            "setup_type": "Breakout",
            "thesis": "20-day high breakout with volume",
            "outcome": "WIN",
            "pnl_inr": 2500.0,
            "lessons": "Followed stop-loss discipline",
        },
    )
    assert created.status_code == 200
    jid = created.json()["id"]

    listed = client.get("/api/intelligence/journal")
    assert listed.status_code == 200
    assert any(r["id"] == jid and r["symbol"] == "TCS" for r in listed.json())

    assert client.delete(f"/api/intelligence/journal/{jid}").status_code == 200
