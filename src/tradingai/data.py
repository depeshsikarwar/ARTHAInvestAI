"""Market data service with DuckDB caching, Yahoo Finance NSE feed, synthetic fallback,
and BrokerAdapter interfaces for Zerodha Kite Connect & Upstox.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timedelta
import hashlib
import os
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
import pandas as pd

try:
    if not os.getenv("VERCEL"):
        import duckdb  # type: ignore
    else:
        duckdb = None  # type: ignore
except ImportError:
    duckdb = None  # type: ignore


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
    # Realistic drift + mean-reverting/oscillating regime so RSI & EMA strategies trigger trades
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
    """Provides OHLCV bars with DuckDB/SQLite caching, Yahoo Finance (.NS), and synthetic fallback."""

    def __init__(self, db_path: str | Path = "data/market_cache.duckdb", allow_network: bool = True) -> None:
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
        if self.use_duckdb:
            with duckdb.connect(str(self.db_path)) as con:
                con.execute(ddl)
        else:
            with sqlite3.connect(str(self.db_path)) as con:
                con.execute(ddl)

    def get_ohlcv(
        self,
        symbol: str,
        start: str | None = None,
        end: str | None = None,
        use_synthetic_fallback: bool = True,
    ) -> pd.DataFrame:
        sym = symbol.strip().upper().replace(".NS", "")
        end_dt = end or datetime.today().strftime("%Y-%m-%d")
        start_dt = start or (datetime.today() - timedelta(days=730)).strftime("%Y-%m-%d")

        query = """
            SELECT date, open, high, low, close, volume
            FROM ohlcv_daily
            WHERE symbol = ? AND date >= ? AND date <= ?
            ORDER BY date ASC
        """
        if self.use_duckdb:
            with duckdb.connect(str(self.db_path)) as con:
                cached = con.execute(query, [sym, start_dt, end_dt]).df()
        else:
            with sqlite3.connect(str(self.db_path)) as con:
                cached = pd.read_sql_query(query, con, params=(sym, start_dt, end_dt))

        if len(cached) >= 60:
            return cached.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)

        df: pd.DataFrame | None = None
        source = "yfinance"
        if self.allow_network:
            try:
                import yfinance as yf

                # Global US/Crypto/Forex/Commodity tickers don't use .NS suffix
                global_known = {
                    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "TSLA", "META",
                    "BTC-USD", "ETH-USD", "USDINR=X", "EURUSD=X", "GC=F", "CL=F",
                }
                yf_ticker = sym if (sym in global_known or "." in sym or "=" in sym or "-" in sym) else f"{sym}.NS"
                hist = yf.Ticker(yf_ticker).history(start=start_dt, end=end_dt, auto_adjust=True)
                if not hist.empty:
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
            except Exception:
                df = None

        if (df is None or df.empty) and use_synthetic_fallback:
            df = _generate_synthetic_ohlcv(sym, start_dt, end_dt)
            source = "synthetic"

        if df is None or df.empty:
            return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

        df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)

        if self.use_duckdb:
            with duckdb.connect(str(self.db_path)) as con:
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
                rows = [
                    (sym, r["date"], float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"]), int(r["volume"]), source)
                    for _, r in df.iterrows()
                ]
                con.executemany(
                    "INSERT OR REPLACE INTO ohlcv_daily (symbol, date, open, high, low, close, volume, source) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    rows,
                )

        return df.reset_index(drop=True)
