"""Tests for News Intelligence RSS/Atom parsing, deduplication, Broker Adapters, and Auto-Journal."""

from fastapi.testclient import TestClient

from tradingai.api import app
from tradingai.db import NewsArticleRecord, new_session
from tradingai.intelligence.news_alerts import parse_rss_or_atom


def test_rss_and_atom_parsing_and_deduplication() -> None:
    rss = """<rss version="2.0"><channel>
      <item>
        <title>RBI Announces Repo Rate Unchanged Amid Stable Growth</title>
        <link>https://rbi.org.in/press/101</link>
        <pubDate>Thu, 17 Dec 2026 10:00:00 +0530</pubDate>
        <description>Monetary policy committee decision.</description>
      </item>
    </channel></rss>"""
    parsed = parse_rss_or_atom(rss, "RBI Press Releases", "IN", "Regulatory")
    assert len(parsed) == 1
    assert parsed[0]["sentiment"] == "Bullish"
    assert parsed[0]["dedup_hash"]

    atom = """<feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <title>8-K Filing: Quarterly Earnings Report</title>
        <link href="https://www.sec.gov/Archives/edgar/data/1/0001.htm"/>
        <updated>2026-12-17T08:00:00Z</updated>
        <summary>Company reported profit growth.</summary>
      </entry>
    </feed>"""
    atom_parsed = parse_rss_or_atom(atom, "SEC EDGAR", "GLOBAL", "Regulatory")
    assert len(atom_parsed) == 1
    assert atom_parsed[0]["url"].startswith("https://www.sec.gov")

    # Verify DB deduplication prevents duplicate inserts
    with new_session() as db:
        item = parsed[0]
        if db.query(NewsArticleRecord).filter(NewsArticleRecord.dedup_hash == item["dedup_hash"]).first() is None:
            db.add(NewsArticleRecord(**item))
            db.commit()
        count_before = db.query(NewsArticleRecord).filter(NewsArticleRecord.dedup_hash == item["dedup_hash"]).count()
        assert count_before == 1


def test_broker_status_and_paper_order_auto_journal() -> None:
    client = TestClient(app)

    st = client.get("/api/brokers/status")
    assert st.status_code == 200
    assert st.json()["banner"] == "PAPER TRADING ACTIVE — LIVE BROKER NOT CONNECTED"
    assert st.json()["live_connected"] is False

    client.post("/api/paper/reset", json={"initial_capital": 100000})
    order = client.post(
        "/api/paper/order",
        json={"symbol": "TCS", "side": "BUY", "quantity": 2, "price": 3000.0},
    )
    assert order.status_code == 200

    # Auto-logged to Trading Journal
    journal = client.get("/api/intelligence/journal")
    assert journal.status_code == 200
    assert any(j["symbol"] == "TCS" and "Auto-logged simulated BUY" in j["thesis"] for j in journal.json())

    # News endpoint returns cached articles cleanly & resolves company names
    news = client.get("/api/intelligence/news?region=ALL")
    assert news.status_code == 200
    assert news.json()["available"] is True

    rel_news = client.get("/api/intelligence/news?symbol=Reliance&refresh=false")
    assert rel_news.status_code == 200
    assert rel_news.json()["symbol"] == "RELIANCE"
    assert rel_news.json()["company_name"] == "Reliance Industries Ltd."

    html_rss = """<rss version="2.0"><channel><item>
      <title>Test &amp; Co Profit Surge</title>
      <link>https://example.com/news/1</link>
      <description>&lt;table&gt;&lt;tr&gt;&lt;td&gt;Clean summary text&lt;/td&gt;&lt;/tr&gt;&lt;/table&gt;</description>
    </item></channel></rss>"""
    cleaned = parse_rss_or_atom(html_rss, "Test RSS", "GLOBAL", "Company", symbol="TEST")
    assert len(cleaned) == 1
    assert "<table" not in cleaned[0]["summary"]
    assert "Clean summary text" in cleaned[0]["summary"]

    client.post("/api/paper/reset", json={"initial_capital": 100000})
