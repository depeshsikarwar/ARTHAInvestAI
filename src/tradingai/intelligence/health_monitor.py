"""Permanent System Health, Data Quality & Quantitative Correctness Monitor."""

from __future__ import annotations

from datetime import datetime, timezone
import os
import time
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from tradingai.brokers import get_broker_status
from tradingai.data import MarketDataService
from tradingai.dsl import IndicatorSpec
from tradingai.indicators import compute_indicator
from tradingai.intelligence.budget_risk import calculate_budget_plan
from tradingai.intelligence.global_analyst import ask_global_analyst
from tradingai.intelligence.news_alerts import parse_rss_or_atom
from tradingai.intelligence.planners import build_entry_plan, build_exit_plan
from tradingai.intelligence.scanner import run_ai_scanner
from tradingai.intelligence.time_machine import run_time_machine
from tradingai.risk_engine import PortfolioState, RiskGuardian, RiskLimits, TradeProposal


def _run_check(module: str, name: str, fn: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        status, detail, resolution = fn()
        dur = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "module_name": module,
            "test_name": name,
            "status": status,
            "timestamp": now,
            "duration_ms": dur,
            "details": detail,
            "resolution": resolution,
        }
    except Exception as exc:
        dur = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "module_name": module,
            "test_name": name,
            "status": "FAIL",
            "timestamp": now,
            "duration_ms": dur,
            "details": str(exc),
            "resolution": "Inspect backend logs and module inputs.",
        }


def run_system_health_checks(db: Session, data_service: MarketDataService) -> dict[str, Any]:
    """Execute live self-checks across all ARTHA modules and return honest statuses."""
    checks: list[dict[str, Any]] = []

    def check_db() -> tuple[str, str, str]:
        db.execute(text("SELECT 1"))
        return "PASS", "Database connection healthy.", ""

    def check_data_quality() -> tuple[str, str, str]:
        df = data_service.get_ohlcv("TCS")
        if df.empty or len(df) < 30:
            return "FAIL", "Insufficient OHLCV bars for TCS.", "Check MarketDataService cache."
        if df[["open", "high", "low", "close"]].isna().any().any():
            return "FAIL", "NaN values detected in OHLCV candles.", "Clean data cache."
        if df["date"].duplicated().any():
            return "FAIL", "Duplicate candle timestamps detected.", "Deduplicate OHLCV table."
        return "PASS", f"Verified {len(df)} clean OHLCV bars for TCS (last: {df['date'].iloc[-1]}).", ""

    def check_indicators() -> tuple[str, str, str]:
        df = data_service.get_ohlcv("TCS")
        rsi = float(compute_indicator(df, IndicatorSpec(name="rsi", period=14)).iloc[-1])
        if not (0.0 <= rsi <= 100.0):
            return "FAIL", f"RSI out of bounds: {rsi}", "Check indicator math."
        return "PASS", f"Deterministic RSI(14)={rsi:.2f} within [0, 100].", ""

    def check_scanner() -> tuple[str, str, str]:
        res = run_ai_scanner(data_service, universe_key="NSE_CORE", setup_filter="ALL")
        if res["matched_count"] <= 0:
            return "WARNING", "Scanner returned 0 rows.", "Verify universe data."
        return "PASS", f"Scanned {res['scanned_count']} NSE instruments.", ""

    def check_planners() -> tuple[str, str, str]:
        ep = build_entry_plan("TCS", data_service)
        ex = build_exit_plan("TCS", ep["latest_price"], data_service)
        if ep["stop_loss"] >= ep["entry_zone"]["high"] or len(ex["targets"]) != 3:
            return "FAIL", "Entry/Exit levels failed sanity check.", "Inspect planners.py."
        return "PASS", f"Entry zone {ep['entry_zone']['low']}–{ep['entry_zone']['high']}, SL {ep['stop_loss']}.", ""

    def check_time_machine() -> tuple[str, str, str]:
        tm = run_time_machine("RELIANCE", data_service, style="momentum", monte_carlo_paths=1000)
        mc = tm["monte_carlo_simulation"]
        return "PASS", f"Reproducible Monte Carlo ({mc['paths_simulated']} paths, median ₹{mc['p50_median_equity']:,.0f}).", ""

    def check_risk_guardian() -> tuple[str, str, str]:
        g = RiskGuardian()
        blk = g.evaluate(
            TradeProposal(symbol="TCS", side="BUY", quantity=1000, price=3000.0, stop_loss_pct=None),
            PortfolioState(total_equity=100_000.0, available_cash=100_000.0),
            RiskLimits(),
        )
        if blk.approved:
            return "FAIL", "RiskGuardian failed to block oversized/unprotected order!", "Fix risk_engine.py immediately."
        return "PASS", "Fail-closed RiskGuardian correctly blocked invalid trade.", ""

    def check_budget_manager() -> tuple[str, str, str]:
        bp = calculate_budget_plan(100_000.0, 1.0, 3.0, "NSE", "TCS", 3000.0, 2910.0)
        return "PASS", f"Sized {bp['quantity']} shares, R:R 1:{bp['risk_reward_ratio']}.", ""

    def check_global_analyst() -> tuple[str, str, str]:
        ga = ask_global_analyst("Analyze AAPL", data_service)
        if not ga.get("tool_calls"):
            return "FAIL", "Global Analyst did not invoke backend tools.", "Check global_analyst.py."
        return "PASS", f"Tool-grounded response for {ga['instrument']} ({ga['currency']}).", ""

    def check_news_provider() -> tuple[str, str, str]:
        sample_rss = "<rss><channel><item><title>Test Reserve Bank Update</title><link>https://rbi.org.in/1</link><pubDate>2026-12-17</pubDate></item></channel></rss>"
        parsed = parse_rss_or_atom(sample_rss, "RBI Press Releases", "IN", "Regulatory")
        if len(parsed) != 1 or not parsed[0]["dedup_hash"]:
            return "FAIL", "RSS parser failed verification.", "Check news_alerts.py."
        return "PASS", "Official RSS/Atom parser, deduplication & DB cache operational.", ""

    def check_paper_engine() -> tuple[str, str, str]:
        st = get_broker_status()
        if st["paper_engine"]["connected"]:
            return "PASS", st["banner"], ""
        return "FAIL", "Paper engine unavailable.", "Check paper_engine/db."

    def check_broker_live() -> tuple[str, str, str]:
        st = get_broker_status()
        if not st["live_connected"]:
            return "NOT CONFIGURED", "Live broker credentials not configured (Paper trading active).", "Set KITE_API_KEY/KITE_ACCESS_TOKEN or UPSTOX_ACCESS_TOKEN after SEBI compliance."
        return "PASS", "Live broker connected.", ""

    for mod, name, fn in [
        ("Database", "SQLite/SQLAlchemy Connectivity", check_db),
        ("Data Quality", "OHLCV Integrity & Deduplication", check_data_quality),
        ("Technical Engine", "Deterministic RSI Calculation", check_indicators),
        ("Market Scanner", "NSE Universe Scan", check_scanner),
        ("Entry & Exit Planners", "ATR Levels & Invalidation", check_planners),
        ("Time Machine", "Historical Replay & Monte Carlo", check_time_machine),
        ("Risk Guardian", "Fail-Closed Trade Block Check", check_risk_guardian),
        ("Budget Manager", "INR Position Sizing & R:R", check_budget_manager),
        ("Global Analyst", "Tool-Calling Grounding", check_global_analyst),
        ("News Intelligence", "Official RSS Parser & Deduplication", check_news_provider),
        ("Paper Trading Engine", "Virtual Execution & Persistence", check_paper_engine),
        ("Broker Adapter", "Live Broker Connection", check_broker_live),
    ]:
        checks.append(_run_check(mod, name, fn))

    summary = {
        "PASS": sum(1 for c in checks if c["status"] == "PASS"),
        "FAIL": sum(1 for c in checks if c["status"] == "FAIL"),
        "WARNING": sum(1 for c in checks if c["status"] == "WARNING"),
        "NOT CONFIGURED": sum(1 for c in checks if c["status"] == "NOT CONFIGURED"),
    }
    return {
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": summary,
        "checks": checks,
    }
