"""Tests for ARTHA AI conversational assistant, market overview, and learn endpoints."""

from fastapi.testclient import TestClient

from tradingai.api import app


def test_guided_strategy_conversation_flow() -> None:
    client = TestClient(app)

    # Step 1: User expresses broad intent -> AI asks clarifying question
    r1 = client.post("/api/assistant/chat", json={"message": "I want to create a trading strategy."})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["intent"] == "clarify_market"
    assert "NIFTY 50" in d1["options"]

    # Step 2: User picks NIFTY 50 -> AI asks for approach
    r2 = client.post(
        "/api/assistant/chat",
        json={"message": "NIFTY 50", "context": d1["context"]},
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["intent"] == "clarify_approach"

    # Step 3: User picks an approach -> AI compiles White-Box StrategyDSL
    r3 = client.post(
        "/api/assistant/chat",
        json={"message": "Buy when prices fall (RSI below 35)", "context": d2["context"]},
    )
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["intent"] == "strategy_ready"
    assert "dsl" in d3
    assert "RELIANCE" in d3["dsl"]["universe"]


def test_learn_jargon_and_market_overview() -> None:
    client = TestClient(app)

    learn_q = client.post("/api/assistant/chat", json={"message": "Explain RSI in simple words"})
    assert learn_q.status_code == 200
    assert learn_q.json()["intent"] == "learn"
    assert "momentum" in learn_q.json()["reply"].lower()

    mkt = client.get("/api/market/overview")
    assert mkt.status_code == 200
    assert mkt.json()["is_demo_data"] is True
    assert len(mkt.json()["indices"]) == 3

    topics = client.get("/api/learn/topics")
    assert topics.status_code == 200
    assert len(topics.json()) >= 10
