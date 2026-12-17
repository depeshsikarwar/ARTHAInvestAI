"""Tests for PaperTradingEngine and FastAPI endpoints."""

from pathlib import Path

from fastapi.testclient import TestClient

from tradingai.api import app
from tradingai.data import MarketDataService
from tradingai.paper_engine import PaperTradingEngine


def test_paper_engine_buy_sell_cycle(tmp_path: Path) -> None:
    svc = MarketDataService(db_path=tmp_path / "paper.duckdb", allow_network=False)
    engine = PaperTradingEngine(initial_capital=100_000.0, data_service=svc)

    buy = engine.place_order("TCS", "BUY", quantity=10, price=3000.0, stop_loss_pct=3.0, take_profit_pct=8.0)
    assert buy["status"] == "FILLED_PAPER"
    assert buy["stop_loss"] == 2910.0
    assert buy["take_profit"] == 3240.0

    summary = engine.portfolio_summary()
    assert summary["mode"] == "PAPER_TRADING_ONLY"
    assert len(summary["positions"]) == 1
    assert summary["cash"] < 70_000.0

    sell = engine.place_order("TCS", "SELL", quantity=10, price=3100.0)
    assert sell["side"] == "SELL"
    after = engine.portfolio_summary()
    assert len(after["positions"]) == 0
    assert after["total_pnl"] > 0


def test_api_compile_and_paper_endpoints() -> None:
    client = TestClient(app)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["mode"] == "white_box_paper_only"

    comp = client.post(
        "/api/compile",
        json={"prompt": "Buy Nifty IT when RSI(14) < 40 and price is above 50 EMA, 3% SL"},
    )
    assert comp.status_code == 200
    body = comp.json()
    assert body["audit"]["compliance_mode"] == "white_box_paper_only"

    reset = client.post("/api/paper/reset", json={"initial_capital": 100000})
    assert reset.status_code == 200
    assert reset.json()["cash"] == 100000.0

    # Quote + buy with explicit rate & stop-loss price + live P&L
    q = client.get("/api/paper/quote/TCS")
    assert q.status_code == 200
    live_px = q.json()["price"]
    buy_rate = round(live_px * 0.98, 2)
    sl_rate = round(buy_rate * 0.95, 2)
    tp_rate = round(buy_rate * 1.10, 2)

    ord_res = client.post(
        "/api/paper/order",
        json={
            "symbol": "TCS",
            "side": "BUY",
            "quantity": 2,
            "order_type": "LIMIT",
            "price": buy_rate,
            "stop_loss_price": sl_rate,
            "take_profit_price": tp_rate,
        },
    )
    assert ord_res.status_code == 200
    port = ord_res.json()["portfolio"]
    assert len(port["positions"]) == 1
    pos = port["positions"][0]
    assert pos["avg_price"] == buy_rate
    assert pos["stop_loss"] == sl_rate
    assert pos["take_profit"] == tp_rate
    # Live mark-to-market reflects difference between live market price and buy_rate
    assert pos["last_price"] == live_px
    assert pos["unrealized_pnl"] == round((live_px - buy_rate) * 2, 2)

    # Update SL/TP on open position
    upd = client.put("/api/paper/position/TCS", json={"stop_loss": round(live_px * 0.94, 2)})
    assert upd.status_code == 200
    assert upd.json()["positions"][0]["stop_loss"] == round(live_px * 0.94, 2)

    client.post("/api/paper/reset", json={"initial_capital": 100000})
