"""AI News Intelligence (Official RSS/Atom + DB Caching + Deduplication) & AI Alerts Engine."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import os
from typing import Any
import xml.etree.ElementTree as ET

import httpx
from sqlalchemy.orm import Session

from tradingai.data import MarketDataService
from tradingai.db import NewsArticleRecord

OFFICIAL_RSS_SOURCES: list[dict[str, str]] = [
    {
        "id": "rbi_press",
        "name": "RBI Press Releases",
        "region": "IN",
        "category": "Regulatory",
        "url": "https://rbi.org.in/pressreleases_rss.xml",
    },
    {
        "id": "sec_edgar_8k",
        "name": "SEC EDGAR 8-K Filings",
        "region": "GLOBAL",
        "category": "Regulatory",
        "url": "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=8-K&count=15&output=atom",
    },
]

BULLISH_WORDS = {"surge", "growth", "profit", "beat", "expansion", "approval", "upgrade", "gain", "record", "dividend"}
BEARISH_WORDS = {"loss", "decline", "penalty", "fraud", "downgrade", "cut", "default", "warning", "investigation", "drop"}


def _classify_sentiment(text: str) -> tuple[str, float]:
    lower = text.lower()
    b_hits = sum(1 for w in BULLISH_WORDS if w in lower)
    s_hits = sum(1 for w in BEARISH_WORDS if w in lower)
    if b_hits > s_hits:
        return "Bullish", min(0.85, 0.55 + 0.1 * (b_hits - s_hits))
    if s_hits > b_hits:
        return "Bearish", min(0.85, 0.55 + 0.1 * (s_hits - b_hits))
    return "Neutral", 0.5


def parse_rss_or_atom(xml_text: str, source_name: str, region: str, category: str, symbol: str = "MARKET") -> list[dict[str, Any]]:
    """Parse standard RSS 2.0 or Atom XML into normalized news items."""
    root = ET.fromstring(xml_text)
    items: list[dict[str, Any]] = []

    # RSS 2.0 <item>
    for el in root.findall(".//item"):
        title = (el.findtext("title") or "").strip()
        link = (el.findtext("link") or "").strip()
        pub = (el.findtext("pubDate") or "").strip()
        desc = (el.findtext("description") or "").strip()[:400]
        if not title or not link:
            continue
        sent, conf = _classify_sentiment(f"{title} {desc}")
        dedup = hashlib.sha256(f"{link}|{title}".encode("utf-8")).hexdigest()
        items.append(
            {
                "dedup_hash": dedup,
                "source": source_name,
                "region": region,
                "category": category,
                "symbol": symbol,
                "title": title[:490],
                "url": link[:990],
                "summary": desc or title,
                "sentiment": sent,
                "confidence": conf,
                "published_at": pub,
            }
        )

    # Atom <entry>
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    for el in root.findall(".//atom:entry", ns) + root.findall(".//entry"):
        title = (el.findtext("atom:title", namespaces=ns) or el.findtext("title") or "").strip()
        link_el = el.find("atom:link", ns)
        if link_el is None:
            link_el = el.find("link")
        link = (link_el.attrib.get("href", "") if link_el is not None else "").strip()
        pub = (el.findtext("atom:updated", namespaces=ns) or el.findtext("updated") or "").strip()
        summary = (el.findtext("atom:summary", namespaces=ns) or el.findtext("summary") or "").strip()[:400]
        if not title or not link:
            continue
        sent, conf = _classify_sentiment(f"{title} {summary}")
        dedup = hashlib.sha256(f"{link}|{title}".encode("utf-8")).hexdigest()
        items.append(
            {
                "dedup_hash": dedup,
                "source": source_name,
                "region": region,
                "category": category,
                "symbol": symbol,
                "title": title[:490],
                "url": link[:990],
                "summary": summary or title,
                "sentiment": sent,
                "confidence": conf,
                "published_at": pub,
            }
        )

    return items


def refresh_official_news(db: Session, symbol: str | None = None, timeout: float = 6.0) -> dict[str, Any]:
    """Fetch official RSS/Atom feeds, deduplicate, and store in database."""
    sources_to_fetch = list(OFFICIAL_RSS_SOURCES)
    if symbol:
        sym = symbol.strip().upper()
        yf_sym = sym if ("." in sym or "-" in sym or sym in {"AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "TSLA"}) else f"{sym}.NS"
        sources_to_fetch.append(
            {
                "id": f"yf_{sym}",
                "name": f"Yahoo Finance RSS ({sym})",
                "region": "GLOBAL" if yf_sym == sym else "IN",
                "category": "Company",
                "url": f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={yf_sym}&region=US&lang=en-US",
                "symbol": sym,
            }
        )

    source_statuses: list[dict[str, Any]] = []
    inserted = 0
    headers = {"User-Agent": "ARTHA-Research-Terminal/1.0 (contact@artha.local)"}

    for src in sources_to_fetch:
        try:
            with httpx.Client(timeout=timeout, follow_redirects=True) as client:
                resp = client.get(src["url"], headers=headers)
                resp.raise_for_status()
            parsed = parse_rss_or_atom(
                resp.text,
                source_name=src["name"],
                region=src["region"],
                category=src["category"],
                symbol=src.get("symbol", "MARKET"),
            )
            for item in parsed:
                exists = db.query(NewsArticleRecord).filter(NewsArticleRecord.dedup_hash == item["dedup_hash"]).first()
                if exists is None:
                    db.add(NewsArticleRecord(**item))
                    inserted += 1
            source_statuses.append({"source": src["name"], "status": "ACTIVE", "fetched": len(parsed)})
        except Exception as exc:
            source_statuses.append({"source": src["name"], "status": "UNREACHABLE", "error": str(exc)[:120]})

    db.commit()
    return {"inserted": inserted, "sources": source_statuses}


def get_news_intelligence(
    symbol: str | None = None,
    region: str = "ALL",
    db: Session | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    """Retrieve deduplicated news from official RSS/Atom + DB cache."""
    refresh_meta: dict[str, Any] = {"inserted": 0, "sources": []}
    if db is not None and refresh:
        refresh_meta = refresh_official_news(db, symbol=symbol)

    articles: list[dict[str, Any]] = []
    if db is not None:
        q = db.query(NewsArticleRecord)
        if region in {"IN", "GLOBAL"}:
            q = q.filter(NewsArticleRecord.region == region)
        if symbol:
            sym = symbol.strip().upper()
            q = q.filter((NewsArticleRecord.symbol == sym) | (NewsArticleRecord.title.ilike(f"%{sym}%")))
        rows = q.order_by(NewsArticleRecord.id.desc()).limit(40).all()
        articles = [
            {
                "id": r.id,
                "source": r.source,
                "region": r.region,
                "category": r.category,
                "symbol": r.symbol,
                "title": r.title,
                "url": r.url,
                "summary": r.summary,
                "sentiment": r.sentiment,
                "confidence": r.confidence,
                "published_at": r.published_at,
                "retrieved_at": r.retrieved_at.isoformat(timespec="seconds"),
            }
            for r in rows
        ]

    has_licensed = bool(os.getenv("NEWS_API_KEY") or os.getenv("ALPHA_VANTAGE_KEY"))
    return {
        "symbol": symbol.strip().upper() if symbol else "MARKET",
        "region": region,
        "available": True,
        "licensed_provider_configured": has_licensed,
        "count": len(articles),
        "articles": articles,
        "refresh_meta": refresh_meta,
        "note": "Sentiment is an automated keyword interpretation, not a price prediction. Always verify official exchange announcements.",
    }


def evaluate_alerts(
    rules: list[dict[str, Any]],
    data_service: MarketDataService,
) -> list[dict[str, Any]]:
    """Evaluate user alert rules against verified/cached market bars."""
    evaluated: list[dict[str, Any]] = []
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    for rule in rules:
        sym = str(rule["symbol"]).upper()
        atype = rule["alert_type"]
        threshold = float(rule.get("threshold", 0.0))
        df = data_service.get_ohlcv(sym)
        if df.empty or len(df) < 21:
            evaluated.append({**rule, "triggered": False, "status": "UNAVAILABLE", "checked_at": now})
            continue

        last_close = float(df["close"].iloc[-1])
        high_20 = float(df["high"].iloc[-21:-1].max())
        avg_vol20 = float(df["volume"].iloc[-21:-1].mean())
        last_vol = float(df["volume"].iloc[-1])
        vol_ratio = last_vol / max(avg_vol20, 1.0)

        triggered = False
        message = f"{sym} latest close {last_close:.2f}"
        if atype == "price_above" and last_close >= threshold:
            triggered = True
            message = f"{sym} crossed above {threshold:.2f} (latest: {last_close:.2f})."
        elif atype == "price_below" and last_close <= threshold:
            triggered = True
            message = f"{sym} dropped below {threshold:.2f} (latest: {last_close:.2f})."
        elif atype == "breakout" and last_close > high_20:
            triggered = True
            message = f"{sym} broke above 20-bar high {high_20:.2f} (latest: {last_close:.2f})."
        elif atype == "volume_spike" and vol_ratio >= max(threshold, 1.5):
            triggered = True
            message = f"{sym} volume spike {vol_ratio:.2f}x 20-day average."

        evaluated.append(
            {
                **rule,
                "latest_price": round(last_close, 2),
                "triggered": triggered,
                "message": message,
                "data_timestamp": str(df["date"].iloc[-1]),
                "checked_at": now,
            }
        )
    return evaluated
