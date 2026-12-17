"""AI News Intelligence (Official RSS/Atom + Google News + Yahoo Finance + DB Caching) & AI Alerts Engine."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import html
import os
import re
from typing import Any
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET

import httpx
from sqlalchemy.orm import Session

from tradingai.data import MarketDataService, resolve_yahoo_ticker
from tradingai.db import NewsArticleRecord
from tradingai.screener import INSTRUMENT_MAP, NSE_INSTRUMENTS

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
        "url": "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&CIK=&type=8-K&company=&dateb=&owner=include&start=0&count=20&output=atom",
    },
    {
        "id": "global_market_news",
        "name": "Global Markets RSS",
        "region": "GLOBAL",
        "category": "Markets",
        "url": "https://news.google.com/rss/search?q=stock+market+earnings+fed+rbi&hl=en-US&gl=US&ceid=US:en",
    },
]

COMPANY_ALIASES: dict[str, tuple[str, str, str]] = {
    "APPLE": ("AAPL", "Apple Inc.", "GLOBAL"),
    "AAPL": ("AAPL", "Apple Inc.", "GLOBAL"),
    "MICROSOFT": ("MSFT", "Microsoft Corp.", "GLOBAL"),
    "MSFT": ("MSFT", "Microsoft Corp.", "GLOBAL"),
    "NVIDIA": ("NVDA", "NVIDIA Corp.", "GLOBAL"),
    "NVDA": ("NVDA", "NVIDIA Corp.", "GLOBAL"),
    "GOOGLE": ("GOOGL", "Alphabet Inc.", "GLOBAL"),
    "ALPHABET": ("GOOGL", "Alphabet Inc.", "GLOBAL"),
    "GOOGL": ("GOOGL", "Alphabet Inc.", "GLOBAL"),
    "AMAZON": ("AMZN", "Amazon.com Inc.", "GLOBAL"),
    "AMZN": ("AMZN", "Amazon.com Inc.", "GLOBAL"),
    "TESLA": ("TSLA", "Tesla Inc.", "GLOBAL"),
    "TSLA": ("TSLA", "Tesla Inc.", "GLOBAL"),
    "META": ("META", "Meta Platforms Inc.", "GLOBAL"),
    "FACEBOOK": ("META", "Meta Platforms Inc.", "GLOBAL"),
    "BITCOIN": ("BTC-USD", "Bitcoin", "GLOBAL"),
    "BTC": ("BTC-USD", "Bitcoin", "GLOBAL"),
    "ETHEREUM": ("ETH-USD", "Ethereum", "GLOBAL"),
    "ETH": ("ETH-USD", "Ethereum", "GLOBAL"),
}

BULLISH_WORDS = {"surge", "growth", "profit", "beat", "expansion", "approval", "upgrade", "gain", "record", "dividend", "rally", "soar"}
BEARISH_WORDS = {"loss", "decline", "penalty", "fraud", "downgrade", "cut", "default", "warning", "investigation", "drop", "slump", "plunge"}


def _clean_html_text(raw: str) -> str:
    """Strip HTML tags/entities from RSS descriptions so summaries render cleanly."""
    if not raw:
        return ""
    text = html.unescape(raw)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def resolve_company_query(query: str) -> tuple[str, str, str]:
    """Resolve a user-entered company name or ticker into (symbol, display_name, region)."""
    raw = query.strip()
    upper = raw.upper().replace(".NS", "")
    if upper in COMPANY_ALIASES:
        return COMPANY_ALIASES[upper]
    if upper in INSTRUMENT_MAP:
        meta = INSTRUMENT_MAP[upper]
        return meta["symbol"], meta["company_name"], "IN"

    # Substring match against NSE company names (e.g. "Reliance", "Tata Consultancy", "HDFC Bank")
    lower = raw.lower()
    for item in NSE_INSTRUMENTS:
        if lower in item["company_name"].lower() or lower == item["symbol"].lower():
            return item["symbol"], item["company_name"], "IN"

    # Fallback: treat as global/custom ticker or company query
    region = "GLOBAL" if ("." in upper or "-" in upper or upper.isalpha() and len(upper) <= 5) else "GLOBAL"
    return upper, raw, region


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
        title = _clean_html_text(el.findtext("title") or "")
        link = (el.findtext("link") or "").strip()
        pub = (el.findtext("pubDate") or "").strip()
        desc = _clean_html_text(el.findtext("description") or "")[:400]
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
        title = _clean_html_text(el.findtext("atom:title", namespaces=ns) or el.findtext("title") or "")
        link_el = el.find("atom:link", ns)
        if link_el is None:
            link_el = el.find("link")
        link = (link_el.attrib.get("href", "") if link_el is not None else "").strip()
        pub = (el.findtext("atom:updated", namespaces=ns) or el.findtext("updated") or "").strip()
        summary = _clean_html_text(el.findtext("atom:summary", namespaces=ns) or el.findtext("summary") or "")[:400]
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
    """Fetch official RSS/Atom + Yahoo/Google News company feeds, deduplicate, and store in database."""
    sources_to_fetch = list(OFFICIAL_RSS_SOURCES) if not symbol else []
    if symbol:
        sym, company_name, region = resolve_company_query(symbol)
        yf_sym = resolve_yahoo_ticker(sym)
        sources_to_fetch.append(
            {
                "id": f"yf_{sym}",
                "name": f"Yahoo Finance RSS ({sym})",
                "region": region,
                "category": "Company",
                "url": f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={quote_plus(yf_sym)}&region=US&lang=en-US",
                "symbol": sym,
            }
        )
        gl = "IN" if region == "IN" else "US"
        ceid = "IN:en" if region == "IN" else "US:en"
        query_term = quote_plus(f"{company_name} {sym} stock")
        sources_to_fetch.append(
            {
                "id": f"gnews_{sym}",
                "name": f"Google News ({company_name})",
                "region": region,
                "category": "Company",
                "url": f"https://news.google.com/rss/search?q={query_term}&hl=en-{gl}&gl={gl}&ceid={ceid}",
                "symbol": sym,
            }
        )

    source_statuses: list[dict[str, Any]] = []
    inserted = 0
    sec_ua = os.getenv("SEC_USER_AGENT", "ARTHA Research Terminal artha.research@example.com")

    for src in sources_to_fetch:
        headers = {
            "User-Agent": sec_ua if "sec.gov" in src["url"] else "Mozilla/5.0 (compatible; ARTHA-Terminal/1.0)",
            "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml, */*",
        }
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
    """Retrieve deduplicated news from official RSS/Atom + Google/Yahoo company feeds + DB cache."""
    resolved_sym: str | None = None
    company_name: str | None = None
    if symbol and symbol.strip():
        resolved_sym, company_name, _ = resolve_company_query(symbol)

    refresh_meta: dict[str, Any] = {"inserted": 0, "sources": []}
    if db is not None and refresh:
        refresh_meta = refresh_official_news(db, symbol=symbol)

    def _query_articles() -> list[dict[str, Any]]:
        if db is None:
            return []
        q = db.query(NewsArticleRecord)
        if region in {"IN", "GLOBAL"}:
            q = q.filter(NewsArticleRecord.region == region)
        if resolved_sym:
            raw_kw = symbol.strip() if symbol else resolved_sym
            short_name = company_name.split()[0] if company_name else raw_kw
            q = q.filter(
                (NewsArticleRecord.symbol == resolved_sym)
                | (NewsArticleRecord.title.ilike(f"%{resolved_sym}%"))
                | (NewsArticleRecord.title.ilike(f"%{raw_kw}%"))
                | (NewsArticleRecord.title.ilike(f"%{short_name}%"))
                | (NewsArticleRecord.summary.ilike(f"%{short_name}%"))
            )
        rows = q.order_by(NewsArticleRecord.id.desc()).limit(40).all()
        return [
            {
                "id": r.id,
                "source": r.source,
                "region": r.region,
                "category": r.category,
                "symbol": r.symbol,
                "title": r.title,
                "url": r.url,
                "summary": _clean_html_text(r.summary),
                "sentiment": r.sentiment,
                "confidence": r.confidence,
                "published_at": r.published_at,
                "retrieved_at": r.retrieved_at.isoformat(timespec="seconds"),
            }
            for r in rows
        ]

    articles = _query_articles()
    # Auto-fetch company feeds once if user screened for a company with zero cached matches
    if db is not None and resolved_sym and not articles and not refresh:
        refresh_meta = refresh_official_news(db, symbol=symbol)
        articles = _query_articles()

    has_licensed = bool(os.getenv("NEWS_API_KEY") or os.getenv("ALPHA_VANTAGE_KEY"))
    return {
        "symbol": resolved_sym or "MARKET",
        "company_name": company_name or "All Markets",
        "region": region,
        "available": True,
        "licensed_provider_configured": has_licensed,
        "count": len(articles),
        "articles": articles,
        "refresh_meta": refresh_meta,
        "note": "Headlines are leads from open RSS/Atom feeds—always open the full source before acting. Sentiment is keyword-based, not advice.",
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
