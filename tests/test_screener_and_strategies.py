"""Tests for Interactive Strategy CRUD, Versioning, Dynamic Stock Screener, and Company Detail."""

from pathlib import Path

from fastapi.testclient import TestClient

from tradingai.api import app
from tradingai.data import MarketDataService
from tradingai.dsl import Condition, IndicatorSpec, StrategyDSL
from tradingai.screener import screen_strategy


def test_screener_recalculates_on_threshold_and_and_or_logic(tmp_path: Path) -> None:
    svc = MarketDataService(db_path=tmp_path / "screener.duckdb", allow_network=False)

    # Tight RSI < 30 vs broader RSI < 60
    tight_dsl = StrategyDSL(
        name="Tight RSI",
        universe=["RELIANCE", "TCS"],
        entry_logic="AND",
        entry_rules=[Condition(left=IndicatorSpec(name="rsi", period=14), operator="<", right=30.0)],
    )
    broad_dsl = StrategyDSL(
        name="Broad RSI",
        universe=["RELIANCE", "TCS"],
        entry_logic="AND",
        entry_rules=[Condition(left=IndicatorSpec(name="rsi", period=14), operator="<", right=75.0)],
    )
    res_tight = screen_strategy(tight_dsl, svc)
    res_broad = screen_strategy(broad_dsl, svc)
    assert res_tight["evaluated_count"] == 20
    assert res_broad["matched_count"] >= res_tight["matched_count"]

    # OR logic should match at least as many as AND logic for identical rules
    rules = [
        Condition(left=IndicatorSpec(name="rsi", period=14), operator="<", right=65.0),
        Condition(left=IndicatorSpec(name="close"), operator=">", right=IndicatorSpec(name="ema", period=50)),
    ]
    and_res = screen_strategy(StrategyDSL(name="AND", universe=["TCS"], entry_logic="AND", entry_rules=rules), svc)
    or_res = screen_strategy(StrategyDSL(name="OR", universe=["TCS"], entry_logic="OR", entry_rules=rules), svc)
    assert or_res["matched_count"] >= and_res["matched_count"]

    # Between operator
    btw_dsl = StrategyDSL(
        name="Between RSI",
        universe=["TCS"],
        entry_rules=[Condition(left=IndicatorSpec(name="rsi", period=14), operator="between", right=20.0, right_upper=80.0)],
    )
    btw_res = screen_strategy(btw_dsl, svc)
    assert btw_res["matched_count"] > 0


def test_strategy_crud_versioning_restore_and_company_detail() -> None:
    client = TestClient(app)

    dsl_v1 = {
        "name": "Screener Test Strategy",
        "universe": ["RELIANCE", "TCS"],
        "entry_logic": "AND",
        "entry_rules": [{"left": {"name": "rsi", "period": 14}, "operator": "<", "right": 35}],
    }
    created = client.post("/api/strategies", json={"dsl": dsl_v1, "note": "v1"})
    assert created.status_code == 200
    sid = created.json()["strategy"]["id"]
    assert created.json()["strategy"]["version"] == 1

    # Update -> creates v2
    dsl_v2 = {
        **dsl_v1,
        "entry_rules": [{"left": {"name": "rsi", "period": 14}, "operator": "<", "right": 70}],
    }
    updated = client.put(f"/api/strategies/{sid}", json={"dsl": dsl_v2, "note": "Widened RSI to 70"})
    assert updated.status_code == 200
    assert updated.json()["strategy"]["version"] == 2

    # Version history has 2 versions
    vers = client.get(f"/api/strategies/{sid}/versions")
    assert vers.status_code == 200
    assert len(vers.json()) == 2

    # Restore v1 -> creates v3
    restored = client.post(f"/api/strategies/{sid}/versions/1/restore")
    assert restored.status_code == 200
    assert restored.json()["strategy"]["version"] == 3
    assert restored.json()["strategy"]["dsl"]["entry_rules"][0]["right"] == 35

    # Company detail
    comp = client.get(f"/api/instruments/TCS?strategy_id={sid}")
    assert comp.status_code == 200
    assert comp.json()["symbol"] == "TCS"
    assert len(comp.json()["bars"]) > 0
    assert len(comp.json()["condition_breakdown"]) == 1

    # Duplicate & Delete
    dup = client.post(f"/api/strategies/{sid}/duplicate")
    assert dup.status_code == 200
    dup_id = dup.json()["strategy"]["id"]
    assert dup_id != sid

    assert client.delete(f"/api/strategies/{sid}").status_code == 200
    assert client.delete(f"/api/strategies/{dup_id}").status_code == 200
