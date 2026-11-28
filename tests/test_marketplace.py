"""Tests for Market Movers (Gainers/Losers), Market Dashboard, Global Search, Watchlist, and AI Context."""

from fastapi.testclient import TestClient

from tradingai.api import app


def test_top_gainers_and_losers_sorting_and_filters() -> None:
    client = TestClient(app)

    gainers = client.get("/api/markets/movers?direction=gainers&universe=NIFTY50&timeframe=1w&sort_by=pct")
    assert gainers.status_code == 200
    g_data = gainers.json()
    assert g_data["direction"] == "gainers"
    assert all(item["pct_change"] > 0 for item in g_data["items"])
    pcts = [item["pct_change"] for item in g_data["items"]]
    assert pcts == sorted(pcts, reverse=True)

    losers = client.get("/api/markets/movers?direction=losers&universe=ALL&timeframe=1m&sort_by=pct")
    assert losers.status_code == 200
    l_data = losers.json()
    assert l_data["direction"] == "losers"
    assert all(item["pct_change"] < 0 for item in l_data["items"])
    assert "not guaranteed investment opportunities" in l_data["disclaimer"].lower()


def test_markets_dashboard_search_watchlist_and_ai_context() -> None:
    client = TestClient(app)

    dash = client.get("/api/markets/dashboard")
    assert dash.status_code == 200
    d_json = dash.json()
    assert d_json["is_demo_data"] is True
    assert len(d_json["indices"]) >= 3
    assert d_json["breadth"]["total"] == 20
    assert len(d_json["sectors"]) >= 5

    # Watchlist add / filter / remove
    assert client.post("/api/watchlist/TCS").status_code == 200
    wl = client.get("/api/watchlist")
    assert "TCS" in wl.json()
    assert client.delete("/api/watchlist/TCS").status_code == 200

    # Global search
    sr = client.get("/api/search?q=Reliance")
    assert sr.status_code == 200
    assert any(s["symbol"] == "RELIANCE" for s in sr.json()["stocks"])

    # Context-aware AI on Company Detail
    comp = client.get("/api/instruments/TCS").json()
    ai = client.post(
        "/api/assistant/chat",
        json={
            "message": "Analyze TCS",
            "context": {"page": "company", "page_data": comp},
        },
    )
    assert ai.status_code == 200
    assert ai.json()["intent"] == "page_context"
    assert "TCS" in ai.json()["reply"]
