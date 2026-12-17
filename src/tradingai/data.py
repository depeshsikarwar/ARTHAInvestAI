"""Market data service with in-memory TTL cache, DuckDB/SQLite persistence,
real-time online open-source Yahoo Finance feed, synthetic offline fallback,
and BrokerAdapter interfaces for Zerodha Kite Connect & Upstox.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

import httpx
import numpy as np
import pandas as pd

try:
    if not os.getenv("VERCEL"):
        import duckdb  # type: ignore
    else:
        duckdb = None  # type: ignore
except ImportError:
    duckdb = None  # type: ignore


INDEX_YAHOO_MAP: dict[str, str] = {
    "NIFTY50": "^NSEI",
    "NIFTY 50": "^NSEI",
    "SENSEX": "^BSESN",
    "BANKNIFTY": "^NSEBANK",
    "BANK NIFTY": "^NSEBANK",
    "NIFTYIT": "^CNXIT",
    "NIFTY IT": "^CNXIT",
    "FINNIFTY": "NIFTY_FIN_SERVICE.NS",
}

NSE_TICKER_ALIASES: dict[str, str] = {
    "TATAMOTORS": "TMPV.NS",
}

GLOBAL_YAHOO_TICKERS: set[str] = {
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "TSLA", "META",
    "BTC-USD", "ETH-USD", "USDINR=X", "EURUSD=X", "GC=F", "CL=F",
}


def resolve_yahoo_ticker(symbol: str) -> str:
    """Resolve an ARTHA symbol (NSE equity, Indian index, or global ticker) to Yahoo Finance."""
    sym = symbol.strip().upper().replace(".NS", "")
    if sym in INDEX_YAHOO_MAP:
        return INDEX_YAHOO_MAP[sym]
    if sym in NSE_TICKER_ALIASES:
        return NSE_TICKER_ALIASES[sym]
    if sym in GLOBAL_YAHOO_TICKERS or "." in sym or "=" in sym or "-" in sym or sym.startswith("^"):
        return sym
    return f"{sym}.NS"


class BrokerAdapter(ABC):
    """Unified broker interface. Live order placement is disabled in Phase 1."""

    name: str

    @abstractmethod
    def fetch_historical(self, symbol: str, start: str, end: str, timeframe: str = "1d") -> pd.DataFrame:
        raise NotImplementedError

    @abstractmethod
    def get_ltp(self, symbol: str) -> float:
        raise NotImplementedError

    def place_live_order(self, *args: Any, **kwargs: Any) -> None:
        raise PermissionError(
            "Live order placement is disabled in Phase 1 (White-Box Backtest & Paper Trading only). "
            "See ARCHITECTURE.md for SEBI Phase 2/3 compliance requirements."
        )


class KiteConnectAdapter(BrokerAdapter):
    """Stub adapter for Zerodha Kite Connect (respects 3 req/s historical limit)."""

    name = "zerodha_kite"

    def __init__(self, api_key: str = "", access_token: str = "") -> None:
        self.api_key = api_key
        self.access_token = access_token

    def fetch_historical(self, symbol: str, start: str, end: str, timeframe: str = "1d") -> pd.DataFrame:
        raise NotImplementedError("Connect Kite OAuth access_token to fetch directly from Kite Connect.")

    def get_ltp(self, symbol: str) -> float:
        raise NotImplementedError("Connect Kite OAuth access_token for live LTP.")


class UpstoxAdapter(BrokerAdapter):
    """Stub adapter for Upstox API v2."""

    name = "upstox"

    def __init__(self, access_token: str = "") -> None:
        self.access_token = access_token

    def fetch_historical(self, symbol: str, start: str, end: str, timeframe: str = "1d") -> pd.DataFrame:
        raise NotImplementedError("Connect Upstox OAuth access_token to fetch directly from Upstox.")

    def get_ltp(self, symbol: str) -> float:
        raise NotImplementedError("Connect Upstox OAuth access_token for live LTP.")


def _generate_synthetic_ohlcv(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Deterministic synthetic NSE daily OHLCV generator for offline/dev fallback."""
    seed = int(hashlib.sha256(symbol.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    dates = pd.bdate_range(start=start, end=end)
    if len(dates) == 0:
        dates = pd.bdate_range(end=datetime.today(), periods=252)

    base_price = 500.0 + (seed % 3000)
    t = np.linspace(0, 6 * np.pi, len(dates))
    regime = 0.0004 + 0.0015 * np.sin(t)
    shocks = rng.normal(loc=0.0, scale=0.016, size=len(dates))
    returns = regime + shocks

    closes = base_price * np.cumprod(1.0 + returns)
    opens = np.roll(closes, 1) * (1.0 + rng.normal(0.0, 0.003, size=len(dates)))
    opens[0] = base_price
    spread = np.abs(rng.normal(0.008, 0.004, size=len(dates)))
    highs = np.maximum(opens, closes) * (1.0 + spread)
    lows = np.minimum(opens, closes) * (1.0 - spread)
    volumes = rng.integers(200_000, 5_000_000, size=len(dates))

    return pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "open": np.round(opens, 2),
            "high": np.round(highs, 2),
            "low": np.round(lows, 2),
            "close": np.round(closes, 2),
            "volume": volumes.astype(int),
        }
    )


class MarketDataService:
    """Provides real-time online OHLCV bars via Yahoo Finance with 60s TTL memory cache,
    DuckDB/SQLite persistence, and deterministic offline synthetic fallback.
    """

    def __init__(
        self,
        db_path: str | Path = "data/market_cache.duckdb",
        allow_network: bool = True,
        cache_ttl_seconds: float = 60.0,
    ) -> None:
        self._db_lock = threading.RLock()
        self._mem_lock = threading.RLock()
        self.cache_ttl_seconds = cache_ttl_seconds
        self._mem_cache: dict[str, tuple[float, pd.DataFrame, str, dict[str, Any]]] = {}
        self._last_source: dict[str, str] = {}
        self._last_meta: dict[str, dict[str, Any]] = {}

        self.use_duckdb = duckdb is not None
        if not self.use_duckdb and str(db_path).endswith(".duckdb"):
            db_path = str(db_path).replace(".duckdb", ".sqlite")
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.allow_network = allow_network
        self._init_db()

    def _init_db(self) -> None:
        ddl = """
            CREATE TABLE IF NOT EXISTS ohlcv_daily (
                symbol TEXT,
                date TEXT,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume INTEGER,
                source TEXT,
                PRIMARY KEY (symbol, date)
            )
        """
        with self._db_lock:
            if self.use_duckdb:
                try:
                    with duckdb.connect(str(self.db_path)) as con:
                        con.execute(ddl)
                    return
                except Exception:
                    # Fall back to SQLite if DuckDB file is locked or unsupported
                    self.use_duckdb = False
                    if str(self.db_path).endswith(".duckdb"):
                        self.db_path = Path(str(self.db_path).replace(".duckdb", ".sqlite"))
            with sqlite3.connect(str(self.db_path)) as con:
                con.execute(ddl)

    def get_source(self, symbol: str) -> str:
        sym = symbol.strip().upper().replace(".NS", "")
        with self._mem_lock:
            return self._last_source.get(sym, "cached")

    def get_quote_meta(self, symbol: str) -> dict[str, Any]:
        sym = symbol.strip().upper().replace(".NS", "")
        with self._mem_lock:
            return dict(self._last_meta.get(sym, {}))

    def _fetch_via_yfinance(self, yf_ticker: str, start_dt: str, end_dt: str) -> tuple[pd.DataFrame | None, dict[str, Any]]:
        try:
            import yfinance as yf  # type: ignore

            ticker = yf.Ticker(yf_ticker)
            hist = ticker.history(start=start_dt, end=end_dt, auto_adjust=True)
            if hist.empty:
                return None, {}
            hist = hist.reset_index()
            date_col = "Date" if "Date" in hist.columns else hist.columns[0]
            df = pd.DataFrame(
                {
                    "date": pd.to_datetime(hist[date_col]).dt.strftime("%Y-%m-%d"),
                    "open": hist["Open"].round(2),
                    "high": hist["High"].round(2),
                    "low": hist["Low"].round(2),
                    "close": hist["Close"].round(2),
                    "volume": hist["Volume"].fillna(0).astype(int),
                }
            ).dropna(subset=["open", "high", "low", "close"])
            return (df if not df.empty else None), {}
        except Exception:
            return None, {}

    def _fetch_via_httpx(self, yf_ticker: str, start_dt: str, end_dt: str) -> tuple[pd.DataFrame | None, dict[str, Any]]:
        try:
            start_ts = int(datetime.strptime(start_dt, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
            end_ts = int((datetime.strptime(end_dt, "%Y-%m-%d") + timedelta(days=2)).replace(tzinfo=timezone.utc).timestamp())
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yf_ticker}"
            resp = httpx.get(
                url,
                params={"period1": start_ts, "period2": end_ts, "interval": "1d", "events": "history"},
                headers={"User-Agent": "Mozilla/5.0 (compatible; ARTHA/1.0)"},
                timeout=6.0,
            )
            if resp.status_code != 200:
                return None, {}
            payload = resp.json()
            results = payload.get("chart", {}).get("result") or []
            if not results:
                return None, {}
            res = results[0]
            meta = res.get("meta") or {}
            timestamps = res.get("timestamp") or []
            quote = (res.get("indicators") or {}).get("quote", [{}])[0]
            opens = quote.get("open") or []
            highs = quote.get("high") or []
            lows = quote.get("low") or []
            closes = quote.get("close") or []
            volumes = quote.get("volume") or []

            rows: list[dict[str, Any]] = []
            for idx, ts in enumerate(timestamps):
                c = closes[idx] if idx < len(closes) else None
                o = opens[idx] if idx < len(opens) else c
                h = highs[idx] if idx < len(highs) else c
                l = lows[idx] if idx < len(lows) else c
                v = volumes[idx] if idx < len(volumes) else 0
                if c is None or o is None or h is None or l is None:
                    continue
                dt_str = datetime.fromtimestamp(ts, tz=timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d")
                rows.append(
                    {
                        "date": dt_str,
                        "open": round(float(o), 2),
                        "high": round(float(h), 2),
                        "low": round(float(l), 2),
                        "close": round(float(c), 2),
                        "volume": int(v or 0),
                    }
                )

            if not rows:
                return None, {}

            df = pd.DataFrame(rows).drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)

            # Apply live regularMarketPrice to the latest bar if available
            reg_px = meta.get("regularMarketPrice")
            reg_time = meta.get("regularMarketTime")
            if reg_px is not None and reg_time is not None:
                live_px = round(float(reg_px), 2)
                live_dt = datetime.fromtimestamp(int(reg_time), tz=timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d")
                last_dt = str(df["date"].iloc[-1])
                if live_dt == last_dt:
                    df.at[df.index[-1], "close"] = live_px
                    df.at[df.index[-1], "high"] = max(float(df["high"].iloc[-1]), live_px)
                    df.at[df.index[-1], "low"] = min(float(df["low"].iloc[-1]), live_px)
                elif live_dt > last_dt:
                    new_row = pd.DataFrame(
                        [
                            {
                                "date": live_dt,
                                "open": round(float(meta.get("regularMarketOpen") or live_px), 2),
                                "high": round(float(meta.get("regularMarketDayHigh") or live_px), 2),
                                "low": round(float(meta.get("regularMarketDayLow") or live_px), 2),
                                "close": live_px,
                                "volume": int(meta.get("regularMarketVolume") or 0),
                            }
                        ]
                    )
                    df = pd.concat([df, new_row], ignore_index=True)

            return df, {
                "regular_market_price": meta.get("regularMarketPrice"),
                "previous_close": meta.get("chartPreviousClose") or meta.get("previousClose"),
                "market_state": meta.get("marketState"),
                "exchange_name": meta.get("exchangeName"),
                "currency": meta.get("currency"),
                "yahoo_ticker": yf_ticker,
            }
        except Exception:
            return None, {}

    def _fetch_online_ohlcv(self, sym: str, start_dt: str, end_dt: str) -> tuple[pd.DataFrame | None, dict[str, Any]]:
        yf_ticker = resolve_yahoo_ticker(sym)
        # Prefer yfinance if available, with httpx public Yahoo chart API fallback (also enriches live metadata)
        df, meta = self._fetch_via_yfinance(yf_ticker, start_dt, end_dt)
        if df is not None and not df.empty:
            _, live_meta = self._fetch_via_httpx(yf_ticker, (datetime.today() - timedelta(days=7)).strftime("%Y-%m-%d"), end_dt)
            return df, live_meta
        return self._fetch_via_httpx(yf_ticker, start_dt, end_dt)

    def _read_db_cache(self, sym: str, start_dt: str, end_dt: str) -> tuple[pd.DataFrame, set[str]]:
        query = """
            SELECT date, open, high, low, close, volume, source
            FROM ohlcv_daily
            WHERE symbol = ? AND date >= ? AND date <= ?
            ORDER BY date ASC
        """
        with self._db_lock:
            if self.use_duckdb:
                with duckdb.connect(str(self.db_path)) as con:
                    df = con.execute(query, [sym, start_dt, end_dt]).df()
            else:
                with sqlite3.connect(str(self.db_path)) as con:
                    df = pd.read_sql_query(query, con, params=(sym, start_dt, end_dt))
        if df.empty:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"]), set()
        sources = set(df["source"].dropna().astype(str).tolist())
        clean = df[["date", "open", "high", "low", "close", "volume"]].dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
        return clean, sources

    def _write_db_cache(self, sym: str, df: pd.DataFrame, source: str, replace_symbol: bool = False) -> None:
        with self._db_lock:
            if self.use_duckdb:
                with duckdb.connect(str(self.db_path)) as con:
                    if replace_symbol:
                        con.execute("DELETE FROM ohlcv_daily WHERE symbol = ?", [sym])
                    to_store = df.copy()
                    to_store.insert(0, "symbol", sym)
                    to_store["source"] = source
                    con.register("df_view", to_store)
                    con.execute(
                        """
                        INSERT OR REPLACE INTO ohlcv_daily
                        SELECT symbol, date, open, high, low, close, volume, source FROM df_view
                        """
                    )
            else:
                with sqlite3.connect(str(self.db_path)) as con:
                    if replace_symbol:
                        con.execute("DELETE FROM ohlcv_daily WHERE symbol = ?", (sym,))
                    rows = [
                        (sym, r["date"], float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"]), int(r["volume"]), source)
                        for _, r in df.iterrows()
                    ]
                    con.executemany(
                        "INSERT OR REPLACE INTO ohlcv_daily (symbol, date, open, high, low, close, volume, source) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        rows,
                    )

    def prefetch_symbols(self, symbols: list[str], start: str | None = None, end: str | None = None) -> None:
        """Concurrently warm cache for a list of symbols."""
        if not symbols:
            return
        unique = list(dict.fromkeys(s.strip().upper().replace(".NS", "") for s in symbols if s))
        if not self.allow_network or len(unique) <= 1:
            for s in unique:
                self.get_ohlcv(s, start=start, end=end)
            return
        with ThreadPoolExecutor(max_workers=min(8, len(unique))) as pool:
            list(pool.map(lambda s: self.get_ohlcv(s, start=start, end=end), unique))

    def get_ohlcv(
        self,
        symbol: str,
        start: str | None = None,
        end: str | None = None,
        use_synthetic_fallback: bool = True,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        sym = symbol.strip().upper().replace(".NS", "")
        end_dt = end or datetime.today().strftime("%Y-%m-%d")
        start_dt = start or (datetime.today() - timedelta(days=730)).strftime("%Y-%m-%d")
        now = time.monotonic()

        # 1. Fast 60-second in-memory TTL cache
        if not force_refresh:
            with self._mem_lock:
                entry = self._mem_cache.get(sym)
                if entry is not None:
                    ts, mem_df, mem_src, mem_meta = entry
                    if (now - ts) < self.cache_ttl_seconds and not mem_df.empty:
                        first_mem = str(mem_df["date"].iloc[0])
                        if first_mem <= start_dt or mem_src == "yahoo_realtime":
                            sliced = mem_df[(mem_df["date"] >= start_dt) & (mem_df["date"] <= end_dt)].reset_index(drop=True)
                            if not sliced.empty:
                                self._last_source[sym] = mem_src
                                self._last_meta[sym] = mem_meta
                                return sliced

        # 2. Check persistent DB cache
        cached, cached_sources = self._read_db_cache(sym, start_dt, end_dt)
        if not self.allow_network:
            if len(cached) >= 60:
                with self._mem_lock:
                    self._last_source[sym] = next(iter(cached_sources), "cached")
                return cached
        elif not force_refresh and len(cached) >= 60 and "synthetic" not in cached_sources:
            # If persistent cache already holds today's bar and was recently written, reuse briefly
            last_bar_date = str(cached["date"].iloc[-1])
            today_ist = datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d")
            if last_bar_date >= today_ist and "yahoo_realtime" in cached_sources:
                with self._mem_lock:
                    self._mem_cache[sym] = (now, cached, "yahoo_realtime", self._last_meta.get(sym, {}))
                    self._last_source[sym] = "yahoo_realtime"
                return cached

        # 3. Fetch real-time online open-source Yahoo Finance data when network is enabled
        df: pd.DataFrame | None = None
        meta: dict[str, Any] = {}
        source = "yahoo_realtime"
        if self.allow_network:
            fetch_start = min(start_dt, (datetime.today() - timedelta(days=730)).strftime("%Y-%m-%d"))
            df, meta = self._fetch_online_ohlcv(sym, fetch_start, end_dt)

        if df is not None and not df.empty:
            df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
            self._write_db_cache(sym, df, source=source, replace_symbol=("synthetic" in cached_sources))
            with self._mem_lock:
                self._mem_cache[sym] = (now, df, source, meta)
                self._last_source[sym] = source
                self._last_meta[sym] = meta
            return df[(df["date"] >= start_dt) & (df["date"] <= end_dt)].reset_index(drop=True)

        # 4. Fallback to cached non-empty bars if online fetch failed
        if not cached.empty:
            with self._mem_lock:
                self._last_source[sym] = next(iter(cached_sources), "cached")
            return cached

        # 5. Deterministic synthetic fallback only if offline / no cache
        if use_synthetic_fallback:
            df = _generate_synthetic_ohlcv(sym, start_dt, end_dt)
            source = "synthetic"
            self._write_db_cache(sym, df, source=source, replace_symbol=False)
            with self._mem_lock:
                self._mem_cache[sym] = (now, df, source, {})
                self._last_source[sym] = source
                self._last_meta[sym] = {}
            return df.reset_index(drop=True)

        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
