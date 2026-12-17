"""ARTHA FastAPI application with Auth, Persistence, Risk Guardian, Multi-Agent Research & Paper Trading."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Literal

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from tradingai.agents import ArthaOrchestrator
from tradingai.assistant import (
    format_backtest_plain_english,
    format_risk_plain_english,
    handle_chat_turn,
)
from tradingai.auth import (
    create_access_token,
    get_current_user,
    hash_password,
    verify_password,
)
from tradingai.backtester import run_backtest
from tradingai.brokers import get_broker_status
from tradingai.compiler import compile_strategy
from tradingai.costs import compute_trade_costs
from tradingai.data import MarketDataService
from tradingai.learn import LEARN_TOPICS
from tradingai.db import (
    AlertRuleRecord,
    AuditLogRecord,
    BacktestRunRecord,
    JournalEntryRecord,
    PaperAccount,
    PaperOrderRecord,
    PaperPositionRecord,
    RiskConfigurationRecord,
    RiskDecisionRecord,
    ScreeningResultRecord,
    ScreeningRunRecord,
    StrategyRecord,
    StrategyVersionRecord,
    User,
    WatchlistRecord,
    configure_db,
    get_session,
)
from tradingai.dsl import StrategyDSL
from tradingai.explorer import get_stock_chart, get_stock_profile
from tradingai.intelligence import (
    GLOBAL_UNIVERSES,
    ask_global_analyst,
    build_entry_plan,
    build_exit_plan,
    calculate_budget_plan,
    evaluate_alerts,
    get_indian_market_pulse,
    get_news_intelligence,
    run_ai_scanner,
    run_time_machine,
)
from tradingai.intelligence.health_monitor import run_system_health_checks
from tradingai.intelligence.institutional import get_institutional_activity
from tradingai.markets import get_market_dashboard, get_market_movers, global_search
from tradingai.risk_engine import PortfolioState, RiskGuardian, RiskLimits, TradeProposal
from tradingai.screener import NSE_INSTRUMENTS, get_company_detail, screen_strategy

ROOT_DIR = Path(__file__).resolve().parents[2]
STATIC_DIR = ROOT_DIR / "static" if (ROOT_DIR / "static").exists() else Path.cwd() / "static"

configure_db()

app = FastAPI(
    title="ARTHA — Autonomous Research, Trading & Human Approval",
    description="Open-source AI-powered financial research, White-Box strategy compiler, Risk Guardian & Paper Trading",
    version="0.2.0",
)

_cache_path = Path("/tmp/market_cache.duckdb") if os.getenv("VERCEL") else (ROOT_DIR / "data" / "market_cache.duckdb")
data_service = MarketDataService(db_path=_cache_path)
orchestrator = ArthaOrchestrator(data_service=data_service)
risk_guardian = RiskGuardian()


class AuthRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=6, max_length=128)
    full_name: str = Field(default="ARTHA Researcher", max_length=120)


class CompileRequest(BaseModel):
    prompt: str = Field(..., min_length=5, max_length=2000)


class BacktestRequest(BaseModel):
    strategy: StrategyDSL
    start: str | None = None
    end: str | None = None
    slippage_bps: float = Field(default=5.0, ge=0.0, le=100.0)


class PaperOrderRequest(BaseModel):
    symbol: str
    side: Literal["BUY", "SELL"]
    quantity: int = Field(..., ge=1)
    order_type: Literal["MARKET", "LIMIT", "SL"] = "MARKET"
    price: float | None = Field(default=None, gt=0)
    trigger_price: float | None = Field(default=None, gt=0)
    stop_loss_pct: float = Field(default=3.0, ge=0.2, le=50.0)
    take_profit_pct: float = Field(default=8.0, ge=0.5, le=200.0)
    stop_loss_price: float | None = Field(default=None, gt=0)
    take_profit_price: float | None = Field(default=None, gt=0)
    product_type: Literal["delivery", "intraday"] = "delivery"


class PaperPositionUpdateRequest(BaseModel):
    stop_loss: float | None = Field(default=None, gt=0)
    take_profit: float | None = Field(default=None, gt=0)


class PaperResetRequest(BaseModel):
    initial_capital: float = Field(default=100_000.0, ge=1_000.0, le=100_000_000.0)


class KillSwitchRequest(BaseModel):
    active: bool


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    context: dict[str, object] | None = None


class StrategyCreateRequest(BaseModel):
    dsl: StrategyDSL
    status: Literal["active", "draft", "paused"] = "active"
    note: str = "Initial version"


class StrategyUpdateRequest(BaseModel):
    dsl: StrategyDSL
    status: Literal["active", "draft", "paused"] | None = None
    note: str = "Updated conditions"


class ScreenerPreviewRequest(BaseModel):
    dsl: StrategyDSL
    scope: Literal["all_nse", "universe"] = "all_nse"


class TimeMachineRequest(BaseModel):
    symbol: str
    style: Literal["breakout", "momentum", "reversal"] = "momentum"
    capital: float = Field(default=100_000.0, ge=1_000.0, le=100_000_000.0)


class BudgetPlanRequest(BaseModel):
    capital: float = Field(..., gt=0)
    risk_per_trade_pct: float = Field(default=1.0, ge=0.1, le=10.0)
    max_daily_loss_pct: float = Field(default=3.0, ge=0.5, le=25.0)
    market: str = "NSE"
    symbol: str
    entry_price: float = Field(..., gt=0)
    stop_loss_price: float = Field(..., gt=0)
    target_price: float | None = None


class AlertCreateRequest(BaseModel):
    symbol: str
    alert_type: Literal["price_above", "price_below", "breakout", "volume_spike"]
    threshold: float = 0.0


class GlobalAnalystRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)


class JournalEntryRequest(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=32)
    side: Literal["BUY", "SELL"] = "BUY"
    setup_type: str = Field(default="Custom", max_length=64)
    thesis: str = Field(default="", max_length=2000)
    outcome: Literal["OPEN", "WIN", "LOSS", "SCRATCH"] = "OPEN"
    pnl_inr: float = 0.0
    lessons: str = Field(default="", max_length=2000)


def _get_or_create_paper_account(db: Session, user_id: int) -> PaperAccount:
    acc = db.query(PaperAccount).filter(PaperAccount.user_id == user_id).first()
    if acc is None:
        acc = PaperAccount(user_id=user_id, initial_capital=100_000.0, cash=100_000.0)
        db.add(acc)
        db.commit()
        db.refresh(acc)
    return acc


def _get_or_create_risk_limits(db: Session, user_id: int) -> tuple[RiskConfigurationRecord, RiskLimits]:
    rec = db.query(RiskConfigurationRecord).filter(RiskConfigurationRecord.user_id == user_id).first()
    if rec is None:
        limits = RiskLimits()
        rec = RiskConfigurationRecord(
            user_id=user_id,
            limits_json=limits.model_dump_json(),
            kill_switch_active=False,
        )
        db.add(rec)
        db.commit()
        db.refresh(rec)
        return rec, limits
    limits = RiskLimits.model_validate_json(rec.limits_json)
    limits.kill_switch_active = rec.kill_switch_active
    return rec, limits


def _paper_summary_from_db(db: Session, acc: PaperAccount, refresh_live: bool = True) -> dict[str, object]:
    positions = db.query(PaperPositionRecord).filter(PaperPositionRecord.account_id == acc.id).all()
    orders = (
        db.query(PaperOrderRecord)
        .filter(PaperOrderRecord.account_id == acc.id)
        .order_by(PaperOrderRecord.id.desc())
        .limit(50)
        .all()
    )
    if refresh_live and positions:
        data_service.prefetch_symbols([p.symbol for p in positions])

    holdings_value = 0.0
    unrealized_total = 0.0
    pos_list = []
    dirty = False
    live_hits = 0
    for p in positions:
        live_px = p.last_price
        if refresh_live:
            try:
                df = data_service.get_ohlcv(p.symbol)
                if not df.empty:
                    live_px = round(float(df["close"].iloc[-1]), 2)
                    if live_px != p.last_price:
                        p.last_price = live_px
                        dirty = True
                if data_service.get_source(p.symbol) == "yahoo_realtime":
                    live_hits += 1
            except Exception:
                live_px = p.last_price
        mkt_val = p.quantity * live_px
        cost_val = p.quantity * p.avg_price
        unrealized = mkt_val - cost_val
        unrealized_pct = round(((live_px / p.avg_price) - 1.0) * 100.0, 2) if p.avg_price > 0 else 0.0
        holdings_value += mkt_val
        unrealized_total += unrealized
        pos_list.append(
            {
                "symbol": p.symbol,
                "quantity": p.quantity,
                "avg_price": p.avg_price,
                "last_price": live_px,
                "stop_loss": p.stop_loss,
                "take_profit": p.take_profit,
                "product_type": p.product_type,
                "cost_basis": round(cost_val, 2),
                "market_value": round(mkt_val, 2),
                "unrealized_pnl": round(unrealized, 2),
                "unrealized_pnl_pct": unrealized_pct,
                "price_source": "Live Yahoo Finance" if data_service.get_source(p.symbol) == "yahoo_realtime" else "Cached Snapshot",
            }
        )
    if dirty:
        db.commit()

    total_equity = acc.cash + holdings_value
    unrealized_total = round(unrealized_total, 2)
    total_pnl = round(total_equity - acc.initial_capital, 2)
    realized_pnl = round(total_pnl - unrealized_total, 2)
    return {
        "mode": "PAPER_TRADING_ONLY",
        "broker_banner": get_broker_status()["banner"],
        "market_feed": "Live Online Open-Source Feed (Yahoo Finance)" if live_hits > 0 else "Cached Snapshot",
        "initial_capital": round(acc.initial_capital, 2),
        "cash": round(acc.cash, 2),
        "holdings_value": round(holdings_value, 2),
        "total_equity": round(total_equity, 2),
        "total_pnl": total_pnl,
        "realized_pnl": realized_pnl,
        "unrealized_pnl": unrealized_total,
        "positions": pos_list,
        "orders": [
            {
                "order_id": o.order_code,
                "symbol": o.symbol,
                "side": o.side,
                "quantity": o.quantity,
                "fill_price": o.fill_price,
                "charges": o.charges,
                "status": o.status,
                "timestamp": o.created_at.isoformat(timespec="seconds"),
            }
            for o in orders
        ],
    }


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "platform": "ARTHA", "mode": "white_box_paper_only"}


@app.post("/api/auth/register")
def auth_register(req: AuthRequest, db: Session = Depends(get_session)) -> dict[str, object]:
    email = req.email.strip().lower()
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="Email already registered")
    user = User(email=email, full_name=req.full_name, password_hash=hash_password(req.password))
    db.add(user)
    db.commit()
    db.refresh(user)
    token = create_access_token(user.id, user.email)
    return {"access_token": token, "token_type": "bearer", "user": {"id": user.id, "email": user.email, "full_name": user.full_name}}


@app.post("/api/auth/login")
def auth_login(req: AuthRequest, db: Session = Depends(get_session)) -> dict[str, object]:
    email = req.email.strip().lower()
    user = db.query(User).filter(User.email == email).first()
    if user is None or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    token = create_access_token(user.id, user.email)
    return {"access_token": token, "token_type": "bearer", "user": {"id": user.id, "email": user.email, "full_name": user.full_name}}


@app.get("/api/auth/me")
def auth_me(user: User = Depends(get_current_user)) -> dict[str, object]:
    return {"id": user.id, "email": user.email, "full_name": user.full_name}


@app.post("/api/compile")
async def api_compile(req: CompileRequest) -> dict[str, object]:
    result = await compile_strategy(req.prompt)
    dsl: StrategyDSL = result["dsl"]
    return {
        "compiler": result["compiler"],
        "dsl": dsl.model_dump(),
        "audit": dsl.explain(),
    }


@app.post("/api/backtest")
def api_backtest(
    req: BacktestRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    try:
        res = run_backtest(
            strategy=req.strategy,
            data_service=data_service,
            start=req.start,
            end=req.end,
            slippage_bps=req.slippage_bps,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    repro = res["reproducibility"]
    db.add(
        BacktestRunRecord(
            user_id=user.id,
            strategy_name=req.strategy.name,
            engine_version=repro["engine_version"],
            dataset_id=repro["dataset_id"],
            parameters_hash=repro["parameters_hash"],
            metrics_json=json.dumps(res["metrics"]),
        )
    )
    db.commit()
    return res


@app.post("/api/research/analyze")
async def api_research_analyze(
    req: CompileRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    """Run the full ARTHA multi-agent pipeline and persist strategy + backtest + audit log."""
    try:
        report = await orchestrator.run_research_pipeline(req.prompt)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    dsl_dict = report["dsl"]
    repro = report["backtest"]["reproducibility"]
    strat_rec = StrategyRecord(
        user_id=user.id,
        name=dsl_dict["name"],
        source_prompt=req.prompt,
        dsl_json=json.dumps(dsl_dict),
        version=1,
        status="active",
    )
    db.add(strat_rec)
    db.flush()
    db.add(
        StrategyVersionRecord(
            strategy_id=strat_rec.id,
            version=1,
            dsl_json=json.dumps(dsl_dict),
            note="Created from ARTHA AI Research",
        )
    )
    db.add(
        BacktestRunRecord(
            user_id=user.id,
            strategy_name=dsl_dict["name"],
            engine_version=repro["engine_version"],
            dataset_id=repro["dataset_id"],
            parameters_hash=repro["parameters_hash"],
            metrics_json=json.dumps(report["backtest"]["metrics"]),
        )
    )
    db.add(
        AuditLogRecord(
            user_id=user.id,
            action="MULTI_AGENT_RESEARCH",
            detail=f"Analyzed '{dsl_dict['name']}' -> verdict {report['adversarial_review']['verdict']}",
        )
    )
    db.commit()
    report["human_summary"] = format_backtest_plain_english(report["backtest"])
    report["human_risk"] = format_risk_plain_english(report["backtest"], report["adversarial_review"])
    return report


@app.post("/api/assistant/chat")
async def api_assistant_chat(
    req: ChatRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    acc = _get_or_create_paper_account(db, user.id)
    portfolio = _paper_summary_from_db(db, acc)
    return await handle_chat_turn(
        req.message,
        context=req.context,
        portfolio_summary=portfolio,
        data_service=data_service,
    )


@app.get("/api/market/overview")
def api_market_overview() -> dict[str, object]:
    """Return NIFTY 50, SENSEX, and BANK NIFTY overview using live Yahoo Finance or cached bars."""
    benchmarks = [
        ("NIFTY50", "NIFTY 50"),
        ("SENSEX", "SENSEX"),
        ("BANKNIFTY", "BANK NIFTY"),
    ]
    data_service.prefetch_symbols([sym for sym, _ in benchmarks])
    items = []
    live_hits = 0
    for sym, label in benchmarks:
        df = data_service.get_ohlcv(sym)
        if data_service.get_source(sym) == "yahoo_realtime":
            live_hits += 1
        if len(df) >= 2:
            last = float(df["close"].iloc[-1])
            prev = float(df["close"].iloc[-2])
            chg_pct = round(((last / prev) - 1.0) * 100.0, 2)
            as_of = str(df["date"].iloc[-1])
            items.append(
                {
                    "symbol": sym,
                    "name": label,
                    "close": round(last, 2),
                    "change_pct": chg_pct,
                    "as_of": as_of,
                    "summary": f"{label} moved {'up' if chg_pct >= 0 else 'down'} {abs(chg_pct)}% on {as_of}.",
                }
            )
    is_live = live_hits > 0
    return {
        "market_status": "Live Online Open-Source Feed (Yahoo Finance)" if is_live else "Cached / Offline Snapshot",
        "is_demo_data": True,
        "is_realtime": is_live,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "indices": items,
    }


@app.get("/api/learn/topics")
def api_learn_topics() -> list[dict[str, object]]:
    return LEARN_TOPICS


@app.get("/api/markets/movers")
def api_market_movers(
    direction: Literal["gainers", "losers"] = "gainers",
    universe: str = "ALL",
    timeframe: Literal["1d", "1w", "1m"] = "1d",
    sort_by: Literal["pct", "abs", "volume"] = "pct",
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    watchlist = [
        w.symbol for w in db.query(WatchlistRecord).filter(WatchlistRecord.user_id == user.id).all()
    ]
    return get_market_movers(
        data_service=data_service,
        direction=direction,
        universe=universe,
        timeframe=timeframe,
        sort_by=sort_by,
        watchlist=watchlist,
    )


@app.get("/api/markets/dashboard")
def api_markets_dashboard() -> dict[str, object]:
    return get_market_dashboard(data_service)


@app.get("/api/search")
def api_global_search(
    q: str = "",
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    rows = (
        db.query(StrategyRecord)
        .filter(StrategyRecord.user_id == user.id)
        .order_by(StrategyRecord.id.desc())
        .limit(50)
        .all()
    )
    strats = [{"id": r.id, "name": r.name, "version": r.version} for r in rows]
    return global_search(q, strategies=strats)


@app.get("/api/watchlist")
def api_get_watchlist(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> list[str]:
    return [w.symbol for w in db.query(WatchlistRecord).filter(WatchlistRecord.user_id == user.id).all()]


@app.post("/api/watchlist/{symbol}")
def api_add_watchlist(
    symbol: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    sym = symbol.strip().upper().replace(".NS", "")
    existing = (
        db.query(WatchlistRecord)
        .filter(WatchlistRecord.user_id == user.id, WatchlistRecord.symbol == sym)
        .first()
    )
    if existing is None:
        db.add(WatchlistRecord(user_id=user.id, symbol=sym))
        db.commit()
    return {"symbol": sym, "in_watchlist": True}


@app.delete("/api/watchlist/{symbol}")
def api_remove_watchlist(
    symbol: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    sym = symbol.strip().upper().replace(".NS", "")
    db.query(WatchlistRecord).filter(WatchlistRecord.user_id == user.id, WatchlistRecord.symbol == sym).delete()
    db.commit()
    return {"symbol": sym, "in_watchlist": False}


@app.get("/api/stocks/{symbol}/profile")
def api_stock_profile(symbol: str) -> dict[str, object]:
    try:
        profile = get_stock_profile(symbol, data_service)
        if data_service.get_source(symbol) == "yahoo_realtime" and isinstance(profile.get("price"), dict):
            profile["price"]["data_freshness"] = "Live Online Open-Source Feed (Yahoo Finance)"
        return profile
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/stocks/{symbol}/chart")
def api_stock_chart(symbol: str, range: str = "1Y") -> dict[str, object]:
    try:
        chart = get_stock_chart(symbol, range, data_service)
        if data_service.get_source(symbol) == "yahoo_realtime":
            chart["data_source"] = "Yahoo Finance (Live Online Open-Source Feed)"
            chart["data_freshness"] = "Real-time / Latest Market Session"
        return chart
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/stocks/{symbol}/add-to-strategy/{strategy_id}")
def api_add_stock_to_strategy(
    symbol: str,
    strategy_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    sym = symbol.strip().upper().replace(".NS", "")
    rec = db.query(StrategyRecord).filter(StrategyRecord.id == strategy_id, StrategyRecord.user_id == user.id).first()
    if rec is None:
        raise HTTPException(status_code=404, detail="Strategy not found")
    dsl = StrategyDSL.model_validate_json(rec.dsl_json)
    if sym not in dsl.universe:
        dsl.universe.append(sym)
        return api_update_strategy(
            strategy_id,
            StrategyUpdateRequest(dsl=dsl, note=f"Added {sym} from Stock Explorer"),
            user=user,
            db=db,
        )
    return {"strategy": _serialize_strategy(db, rec), "added": False}


# --- AI Trading Intelligence Endpoints ---

@app.get("/api/intelligence/universes")
def api_intel_universes() -> dict[str, object]:
    return GLOBAL_UNIVERSES


@app.get("/api/intelligence/scanner")
def api_intel_scanner(
    universe: str = "NSE_CORE",
    setup: str = "ALL",
    symbols: str | None = None,
) -> dict[str, object]:
    custom = [s.strip() for s in symbols.split(",") if s.strip()] if symbols else None
    return run_ai_scanner(data_service, universe_key=universe, setup_filter=setup, custom_symbols=custom)


@app.get("/api/intelligence/news")
def api_intel_news(
    symbol: str | None = None,
    region: Literal["ALL", "IN", "GLOBAL"] = "ALL",
    refresh: bool = False,
    db: Session = Depends(get_session),
) -> dict[str, object]:
    return get_news_intelligence(symbol=symbol, region=region, db=db, refresh=refresh)


@app.get("/api/brokers/status")
def api_brokers_status() -> dict[str, object]:
    return get_broker_status()


@app.get("/api/intelligence/entry-plan/{symbol}")
def api_intel_entry_plan(symbol: str) -> dict[str, object]:
    try:
        return build_entry_plan(symbol, data_service)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/intelligence/exit-plan/{symbol}")
def api_intel_exit_plan(symbol: str, entry_price: float) -> dict[str, object]:
    try:
        return build_exit_plan(symbol, entry_price, data_service)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/intelligence/time-machine")
def api_intel_time_machine(req: TimeMachineRequest) -> dict[str, object]:
    try:
        return run_time_machine(req.symbol, data_service, style=req.style, capital=req.capital)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/intelligence/budget-plan")
def api_intel_budget_plan(
    req: BudgetPlanRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    _, limits = _get_or_create_risk_limits(db, user.id)
    try:
        return calculate_budget_plan(
            capital=req.capital,
            risk_per_trade_pct=req.risk_per_trade_pct,
            max_daily_loss_pct=req.max_daily_loss_pct,
            market=req.market,
            symbol=req.symbol,
            entry_price=req.entry_price,
            stop_loss_price=req.stop_loss_price,
            target_price=req.target_price,
            limits=limits,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/intelligence/indian-pulse")
def api_intel_indian_pulse() -> dict[str, object]:
    return get_indian_market_pulse(data_service)


@app.post("/api/intelligence/global-analyst")
def api_intel_global_analyst(req: GlobalAnalystRequest) -> dict[str, object]:
    try:
        return ask_global_analyst(req.question, data_service)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/intelligence/alerts")
def api_intel_get_alerts(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> list[dict[str, object]]:
    rows = db.query(AlertRuleRecord).filter(AlertRuleRecord.user_id == user.id, AlertRuleRecord.active.is_(True)).all()
    rules = [{"id": r.id, "symbol": r.symbol, "alert_type": r.alert_type, "threshold": r.threshold} for r in rows]
    return evaluate_alerts(rules, data_service)


@app.post("/api/intelligence/alerts")
def api_intel_create_alert(
    req: AlertCreateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    rec = AlertRuleRecord(
        user_id=user.id,
        symbol=req.symbol.strip().upper(),
        alert_type=req.alert_type,
        threshold=req.threshold,
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return {"id": rec.id, "symbol": rec.symbol, "alert_type": rec.alert_type, "threshold": rec.threshold}


@app.delete("/api/intelligence/alerts/{alert_id}")
def api_intel_delete_alert(
    alert_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    db.query(AlertRuleRecord).filter(AlertRuleRecord.id == alert_id, AlertRuleRecord.user_id == user.id).delete()
    db.commit()
    return {"deleted": True, "id": alert_id}


@app.get("/api/intelligence/institutional")
def api_intel_institutional(region: Literal["IN", "US"] = "IN") -> dict[str, object]:
    return get_institutional_activity(region=region)


@app.get("/api/intelligence/health-monitor")
def api_intel_health_monitor(db: Session = Depends(get_session)) -> dict[str, object]:
    return run_system_health_checks(db=db, data_service=data_service)


@app.get("/api/intelligence/journal")
def api_intel_get_journal(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> list[dict[str, object]]:
    rows = (
        db.query(JournalEntryRecord)
        .filter(JournalEntryRecord.user_id == user.id)
        .order_by(JournalEntryRecord.id.desc())
        .limit(50)
        .all()
    )
    return [
        {
            "id": r.id,
            "symbol": r.symbol,
            "side": r.side,
            "setup_type": r.setup_type,
            "thesis": r.thesis,
            "outcome": r.outcome,
            "pnl_inr": r.pnl_inr,
            "lessons": r.lessons,
            "created_at": r.created_at.isoformat(timespec="seconds"),
        }
        for r in rows
    ]


@app.post("/api/intelligence/journal")
def api_intel_create_journal(
    req: JournalEntryRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    rec = JournalEntryRecord(
        user_id=user.id,
        symbol=req.symbol.strip().upper(),
        side=req.side,
        setup_type=req.setup_type,
        thesis=req.thesis,
        outcome=req.outcome,
        pnl_inr=req.pnl_inr,
        lessons=req.lessons,
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return {"id": rec.id, "symbol": rec.symbol, "outcome": rec.outcome}


@app.delete("/api/intelligence/journal/{entry_id}")
def api_intel_delete_journal(
    entry_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    db.query(JournalEntryRecord).filter(JournalEntryRecord.id == entry_id, JournalEntryRecord.user_id == user.id).delete()
    db.commit()
    return {"deleted": True, "id": entry_id}


def _serialize_strategy(db: Session, r: StrategyRecord) -> dict[str, object]:
    dsl = StrategyDSL.model_validate_json(r.dsl_json)
    last_run = (
        db.query(ScreeningRunRecord)
        .filter(ScreeningRunRecord.strategy_id == r.id)
        .order_by(ScreeningRunRecord.id.desc())
        .first()
    )
    updated = r.updated_at or r.created_at
    return {
        "id": r.id,
        "name": r.name,
        "description": dsl.description or dsl.explain()["white_box_audit"]["entry_logic"],
        "status": r.status or "active",
        "version": r.version,
        "condition_count": len(dsl.entry_rules),
        "entry_logic": dsl.entry_logic,
        "universe": dsl.universe,
        "timeframe": dsl.timeframe,
        "source_prompt": r.source_prompt,
        "dsl": dsl.model_dump(),
        "last_matched_count": last_run.matched_count if last_run else None,
        "last_screened_at": last_run.ran_at.isoformat(timespec="seconds") if last_run else None,
        "created_at": r.created_at.isoformat(timespec="seconds"),
        "updated_at": updated.isoformat(timespec="seconds"),
    }


def _persist_screening_run(db: Session, strategy_id: int, version: int, screen_res: dict[str, object]) -> None:
    run = ScreeningRunRecord(
        strategy_id=strategy_id,
        version=version,
        evaluated_count=int(screen_res["evaluated_count"]),
        matched_count=int(screen_res["matched_count"]),
        failed_count=int(screen_res["failed_count"]),
        data_source=str(screen_res["data_source"]),
    )
    db.add(run)
    db.flush()
    for item in screen_res["matched"]:  # type: ignore[attr-defined]
        db.add(
            ScreeningResultRecord(
                run_id=run.id,
                symbol=item["symbol"],
                company_name=item["company_name"],
                exchange=item["exchange"],
                sector=item["sector"],
                latest_price=item["latest_price"],
                change_pct=item["change_pct"],
                indicators_json=json.dumps(item["indicators"]),
                matched_conditions_json=json.dumps(item["matched_conditions"]),
                data_timestamp=item["data_timestamp"],
            )
        )


@app.get("/api/strategies/history")
def api_strategy_history(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> list[dict[str, object]]:
    return api_list_strategies(user=user, db=db)


@app.get("/api/strategies")
def api_list_strategies(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> list[dict[str, object]]:
    rows = (
        db.query(StrategyRecord)
        .filter(StrategyRecord.user_id == user.id)
        .order_by(StrategyRecord.id.desc())
        .limit(50)
        .all()
    )
    return [_serialize_strategy(db, r) for r in rows]


@app.post("/api/strategies")
def api_create_strategy(
    req: StrategyCreateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    now = datetime.now(timezone.utc)
    rec = StrategyRecord(
        user_id=user.id,
        name=req.dsl.name,
        source_prompt=req.dsl.source_prompt,
        dsl_json=req.dsl.model_dump_json(),
        version=1,
        status=req.status,
        created_at=now,
        updated_at=now,
    )
    db.add(rec)
    db.flush()
    db.add(StrategyVersionRecord(strategy_id=rec.id, version=1, dsl_json=rec.dsl_json, note=req.note))
    screen_res = screen_strategy(req.dsl, data_service)
    _persist_screening_run(db, rec.id, 1, screen_res)
    db.commit()
    db.refresh(rec)
    return {"strategy": _serialize_strategy(db, rec), "screening": screen_res}


@app.get("/api/strategies/{strategy_id}")
def api_get_strategy(
    strategy_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    rec = db.query(StrategyRecord).filter(StrategyRecord.id == strategy_id, StrategyRecord.user_id == user.id).first()
    if rec is None:
        raise HTTPException(status_code=404, detail="Strategy not found")
    versions = (
        db.query(StrategyVersionRecord)
        .filter(StrategyVersionRecord.strategy_id == rec.id)
        .order_by(StrategyVersionRecord.version.desc())
        .all()
    )
    dsl = StrategyDSL.model_validate_json(rec.dsl_json)
    screen_res = screen_strategy(dsl, data_service)
    return {
        "strategy": _serialize_strategy(db, rec),
        "versions": [
            {
                "version": v.version,
                "note": v.note,
                "dsl": json.loads(v.dsl_json),
                "created_at": v.created_at.isoformat(timespec="seconds"),
            }
            for v in versions
        ],
        "screening": screen_res,
    }


@app.put("/api/strategies/{strategy_id}")
def api_update_strategy(
    strategy_id: int,
    req: StrategyUpdateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    rec = db.query(StrategyRecord).filter(StrategyRecord.id == strategy_id, StrategyRecord.user_id == user.id).first()
    if rec is None:
        raise HTTPException(status_code=404, detail="Strategy not found")

    new_ver = rec.version + 1
    rec.name = req.dsl.name
    rec.dsl_json = req.dsl.model_dump_json()
    rec.version = new_ver
    if req.status:
        rec.status = req.status
    rec.updated_at = datetime.now(timezone.utc)

    db.add(StrategyVersionRecord(strategy_id=rec.id, version=new_ver, dsl_json=rec.dsl_json, note=req.note))
    screen_res = screen_strategy(req.dsl, data_service)
    _persist_screening_run(db, rec.id, new_ver, screen_res)
    db.commit()
    db.refresh(rec)
    return {"strategy": _serialize_strategy(db, rec), "screening": screen_res}


@app.post("/api/strategies/{strategy_id}/duplicate")
def api_duplicate_strategy(
    strategy_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    rec = db.query(StrategyRecord).filter(StrategyRecord.id == strategy_id, StrategyRecord.user_id == user.id).first()
    if rec is None:
        raise HTTPException(status_code=404, detail="Strategy not found")
    dsl = StrategyDSL.model_validate_json(rec.dsl_json)
    dsl.name = f"{dsl.name} (Copy)"[:120]
    return api_create_strategy(StrategyCreateRequest(dsl=dsl, note=f"Duplicated from #{rec.id}"), user=user, db=db)


@app.delete("/api/strategies/{strategy_id}")
def api_delete_strategy(
    strategy_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    rec = db.query(StrategyRecord).filter(StrategyRecord.id == strategy_id, StrategyRecord.user_id == user.id).first()
    if rec is None:
        raise HTTPException(status_code=404, detail="Strategy not found")
    run_ids = [r.id for r in db.query(ScreeningRunRecord).filter(ScreeningRunRecord.strategy_id == rec.id).all()]
    if run_ids:
        db.query(ScreeningResultRecord).filter(ScreeningResultRecord.run_id.in_(run_ids)).delete(synchronize_session=False)
    db.query(ScreeningRunRecord).filter(ScreeningRunRecord.strategy_id == rec.id).delete()
    db.query(StrategyVersionRecord).filter(StrategyVersionRecord.strategy_id == rec.id).delete()
    db.delete(rec)
    db.commit()
    return {"deleted": True, "id": strategy_id}


@app.get("/api/strategies/{strategy_id}/versions")
def api_strategy_versions(
    strategy_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> list[dict[str, object]]:
    rec = db.query(StrategyRecord).filter(StrategyRecord.id == strategy_id, StrategyRecord.user_id == user.id).first()
    if rec is None:
        raise HTTPException(status_code=404, detail="Strategy not found")
    versions = (
        db.query(StrategyVersionRecord)
        .filter(StrategyVersionRecord.strategy_id == rec.id)
        .order_by(StrategyVersionRecord.version.desc())
        .all()
    )
    return [
        {
            "version": v.version,
            "note": v.note,
            "dsl": json.loads(v.dsl_json),
            "created_at": v.created_at.isoformat(timespec="seconds"),
        }
        for v in versions
    ]


@app.post("/api/strategies/{strategy_id}/versions/{version}/restore")
def api_restore_strategy_version(
    strategy_id: int,
    version: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    rec = db.query(StrategyRecord).filter(StrategyRecord.id == strategy_id, StrategyRecord.user_id == user.id).first()
    if rec is None:
        raise HTTPException(status_code=404, detail="Strategy not found")
    target = (
        db.query(StrategyVersionRecord)
        .filter(StrategyVersionRecord.strategy_id == rec.id, StrategyVersionRecord.version == version)
        .first()
    )
    if target is None:
        raise HTTPException(status_code=404, detail="Version not found")
    dsl = StrategyDSL.model_validate_json(target.dsl_json)
    return api_update_strategy(
        strategy_id,
        StrategyUpdateRequest(dsl=dsl, note=f"Restored from v{version}"),
        user=user,
        db=db,
    )


@app.post("/api/strategies/{strategy_id}/screen")
def api_screen_strategy(
    strategy_id: int,
    scope: Literal["all_nse", "universe"] = "all_nse",
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    rec = db.query(StrategyRecord).filter(StrategyRecord.id == strategy_id, StrategyRecord.user_id == user.id).first()
    if rec is None:
        raise HTTPException(status_code=404, detail="Strategy not found")
    dsl = StrategyDSL.model_validate_json(rec.dsl_json)
    res = screen_strategy(dsl, data_service, scope=scope)
    _persist_screening_run(db, rec.id, rec.version, res)
    db.commit()
    return res


@app.post("/api/screener/evaluate")
def api_screener_evaluate(req: ScreenerPreviewRequest) -> dict[str, object]:
    """Live preview screening for unsaved/debounced condition edits."""
    return screen_strategy(req.dsl, data_service, scope=req.scope)


@app.get("/api/instruments")
def api_list_instruments() -> list[dict[str, str]]:
    return NSE_INSTRUMENTS


@app.get("/api/instruments/{symbol}")
def api_instrument_detail(
    symbol: str,
    strategy_id: int | None = None,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    dsl: StrategyDSL | None = None
    if strategy_id is not None:
        rec = db.query(StrategyRecord).filter(StrategyRecord.id == strategy_id, StrategyRecord.user_id == user.id).first()
        if rec is not None:
            dsl = StrategyDSL.model_validate_json(rec.dsl_json)
    try:
        return get_company_detail(symbol, data_service, dsl=dsl)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/risk/limits")
def api_get_risk_limits(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    _, limits = _get_or_create_risk_limits(db, user.id)
    return limits.model_dump()


@app.put("/api/risk/limits")
def api_update_risk_limits(
    limits: RiskLimits,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    rec, _ = _get_or_create_risk_limits(db, user.id)
    rec.limits_json = limits.model_dump_json()
    rec.kill_switch_active = limits.kill_switch_active
    rec.updated_at = datetime.now(timezone.utc)
    db.add(AuditLogRecord(user_id=user.id, action="RISK_LIMITS_UPDATED", detail=rec.limits_json))
    db.commit()
    return limits.model_dump()


@app.post("/api/risk/kill-switch")
def api_toggle_kill_switch(
    req: KillSwitchRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    rec, limits = _get_or_create_risk_limits(db, user.id)
    limits.kill_switch_active = req.active
    rec.kill_switch_active = req.active
    rec.limits_json = limits.model_dump_json()
    rec.updated_at = datetime.now(timezone.utc)
    db.add(AuditLogRecord(user_id=user.id, action="KILL_SWITCH", detail=f"active={req.active}"))
    db.commit()
    return {"kill_switch_active": req.active}


@app.get("/api/risk/decisions")
def api_risk_decisions(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> list[dict[str, object]]:
    rows = (
        db.query(RiskDecisionRecord)
        .filter(RiskDecisionRecord.user_id == user.id)
        .order_by(RiskDecisionRecord.id.desc())
        .limit(30)
        .all()
    )
    return [
        {
            "id": r.id,
            "symbol": r.symbol,
            "side": r.side,
            "notional_inr": r.notional_inr,
            "approved": r.approved,
            "reasons": json.loads(r.reasons_json),
            "created_at": r.created_at.isoformat(timespec="seconds"),
        }
        for r in rows
    ]


@app.get("/api/paper/portfolio")
def api_paper_portfolio(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    acc = _get_or_create_paper_account(db, user.id)
    return _paper_summary_from_db(db, acc)


@app.get("/api/paper/quote/{symbol}")
def api_paper_quote(symbol: str) -> dict[str, object]:
    sym = symbol.strip().upper().replace(".NS", "")
    df = data_service.get_ohlcv(sym)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No quote available for {sym}")
    last = round(float(df["close"].iloc[-1]), 2)
    prev = round(float(df["close"].iloc[-2]), 2) if len(df) >= 2 else last
    chg_pct = round(((last / prev) - 1.0) * 100.0, 2) if prev > 0 else 0.0
    return {
        "symbol": sym,
        "price": last,
        "change_pct": chg_pct,
        "as_of": str(df["date"].iloc[-1]),
        "source": "Live Online Open-Source Feed (Yahoo Finance)" if data_service.get_source(sym) == "yahoo_realtime" else "Cached Snapshot",
    }


@app.put("/api/paper/position/{symbol}")
def api_update_paper_position(
    symbol: str,
    req: PaperPositionUpdateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    acc = _get_or_create_paper_account(db, user.id)
    sym = symbol.strip().upper().replace(".NS", "")
    pos = (
        db.query(PaperPositionRecord)
        .filter(PaperPositionRecord.account_id == acc.id, PaperPositionRecord.symbol == sym)
        .first()
    )
    if pos is None:
        raise HTTPException(status_code=404, detail=f"No open paper position for {sym}")
    if req.stop_loss is not None:
        if req.stop_loss >= pos.last_price:
            raise HTTPException(status_code=400, detail=f"Stop-loss (₹{req.stop_loss}) must be below current price (₹{pos.last_price}).")
        pos.stop_loss = round(float(req.stop_loss), 2)
    if req.take_profit is not None:
        if req.take_profit <= pos.last_price:
            raise HTTPException(status_code=400, detail=f"Target price (₹{req.take_profit}) must be above current price (₹{pos.last_price}).")
        pos.take_profit = round(float(req.take_profit), 2)
    db.commit()
    return _paper_summary_from_db(db, acc)


@app.post("/api/paper/order")
def api_paper_order(
    req: PaperOrderRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    acc = _get_or_create_paper_account(db, user.id)
    _, limits = _get_or_create_risk_limits(db, user.id)
    sym = req.symbol.strip().upper().replace(".NS", "")

    df = data_service.get_ohlcv(sym)
    live_market_px = float(df["close"].iloc[-1]) if not df.empty else None
    if req.price and req.price > 0:
        fill_px = float(req.price)
    elif live_market_px is not None:
        fill_px = live_market_px
    else:
        raise HTTPException(status_code=400, detail=f"No price data available for {sym}")

    # Resolve Stop-Loss & Take-Profit from explicit prices or percentages
    eff_sl_pct = req.stop_loss_pct
    if req.stop_loss_price is not None:
        if req.side == "BUY" and req.stop_loss_price >= fill_px:
            raise HTTPException(status_code=400, detail=f"Stop-loss rate (₹{req.stop_loss_price}) must be below buy rate (₹{fill_px:.2f}).")
        eff_sl_pct = max(0.1, round((abs(fill_px - req.stop_loss_price) / fill_px) * 100.0, 2))
        stop_loss_val = round(float(req.stop_loss_price), 2)
    else:
        stop_loss_val = round(fill_px * (1.0 - eff_sl_pct / 100.0), 2)

    eff_tp_pct = req.take_profit_pct
    if req.take_profit_price is not None:
        if req.side == "BUY" and req.take_profit_price <= fill_px:
            raise HTTPException(status_code=400, detail=f"Target rate (₹{req.take_profit_price}) must be above buy rate (₹{fill_px:.2f}).")
        eff_tp_pct = max(0.1, round((abs(req.take_profit_price - fill_px) / fill_px) * 100.0, 2))
        take_profit_val = round(float(req.take_profit_price), 2)
    else:
        take_profit_val = round(fill_px * (1.0 + eff_tp_pct / 100.0), 2)

    positions = db.query(PaperPositionRecord).filter(PaperPositionRecord.account_id == acc.id).all()
    holdings_val = sum(p.quantity * p.last_price for p in positions)
    total_equity = acc.cash + holdings_val
    today_str = datetime.now(timezone.utc).date()
    orders_today = sum(
        1
        for o in db.query(PaperOrderRecord).filter(PaperOrderRecord.account_id == acc.id).all()
        if o.created_at.date() == today_str
    )

    # Independent fail-closed Risk Guardian evaluation
    decision = risk_guardian.evaluate(
        proposal=TradeProposal(
            symbol=sym,
            side=req.side,
            quantity=req.quantity,
            price=fill_px,
            stop_loss_pct=eff_sl_pct,
            take_profit_pct=eff_tp_pct,
        ),
        portfolio=PortfolioState(
            total_equity=total_equity,
            available_cash=acc.cash,
            current_exposure_inr=holdings_val,
            daily_pnl_inr=total_equity - acc.initial_capital,
            open_positions_count=len(positions),
            open_symbols=[p.symbol for p in positions],
            orders_today=orders_today,
        ),
        limits=limits,
    )

    db.add(
        RiskDecisionRecord(
            user_id=user.id,
            symbol=sym,
            side=req.side,
            notional_inr=decision.proposed_notional_inr,
            approved=decision.approved,
            reasons_json=json.dumps(decision.reasons),
        )
    )

    if not decision.approved:
        db.commit()
        raise HTTPException(
            status_code=403,
            detail={"message": "Order REJECTED by Independent Risk Guardian", "risk_decision": decision.model_dump()},
        )

    costs = compute_trade_costs(req.side, req.quantity, fill_px, req.product_type)
    pos = (
        db.query(PaperPositionRecord)
        .filter(PaperPositionRecord.account_id == acc.id, PaperPositionRecord.symbol == sym)
        .first()
    )
    mark_px = round(live_market_px if live_market_px is not None else fill_px, 2)

    if req.side == "BUY":
        required = req.quantity * fill_px + costs.total
        if required > acc.cash:
            db.commit()
            raise HTTPException(status_code=400, detail=f"Insufficient paper cash including charges (₹{required:,.2f})")
        acc.cash -= required
        if pos is None:
            db.add(
                PaperPositionRecord(
                    account_id=acc.id,
                    symbol=sym,
                    quantity=req.quantity,
                    avg_price=round(fill_px, 2),
                    last_price=mark_px,
                    stop_loss=stop_loss_val,
                    take_profit=take_profit_val,
                    product_type=req.product_type,
                )
            )
        else:
            total_qty = pos.quantity + req.quantity
            pos.avg_price = round((pos.avg_price * pos.quantity + fill_px * req.quantity) / total_qty, 2)
            pos.quantity = total_qty
            pos.last_price = mark_px
            pos.stop_loss = stop_loss_val
            pos.take_profit = take_profit_val
    else:
        if pos is None or pos.quantity < req.quantity:
            db.commit()
            raise HTTPException(status_code=400, detail=f"Insufficient paper holdings in {sym}")
        acc.cash += req.quantity * fill_px - costs.total
        pos.quantity -= req.quantity
        pos.last_price = mark_px
        if pos.quantity == 0:
            db.delete(pos)

    order_code = f"PAPER-{int(datetime.now(timezone.utc).timestamp())}"
    order_rec = PaperOrderRecord(
        account_id=acc.id,
        order_code=order_code,
        symbol=sym,
        side=req.side,
        quantity=req.quantity,
        fill_price=round(fill_px, 2),
        charges=costs.total,
        product_type=req.product_type,
        status="FILLED_PAPER",
    )
    db.add(order_rec)
    # Automatically log simulated trade in Trading Journal
    db.add(
        JournalEntryRecord(
            user_id=user.id,
            symbol=sym,
            side=req.side,
            setup_type=f"Paper {req.order_type}",
            thesis=f"Auto-logged simulated {req.side} {req.quantity} {sym} @ ₹{round(fill_px, 2)} (Charges ₹{costs.total})",
            outcome="OPEN" if req.side == "BUY" else "WIN",
            pnl_inr=0.0,
        )
    )
    db.commit()

    return {
        "risk_decision": decision.model_dump(),
        "order": {
            "order_id": order_code,
            "symbol": sym,
            "side": req.side,
            "quantity": req.quantity,
            "fill_price": round(fill_px, 2),
            "charges": costs.total,
            "status": "FILLED_PAPER",
        },
        "portfolio": _paper_summary_from_db(db, acc),
    }


@app.post("/api/paper/reset")
def api_paper_reset(
    req: PaperResetRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_session),
) -> dict[str, object]:
    acc = _get_or_create_paper_account(db, user.id)
    db.query(PaperPositionRecord).filter(PaperPositionRecord.account_id == acc.id).delete()
    db.query(PaperOrderRecord).filter(PaperOrderRecord.account_id == acc.id).delete()
    acc.initial_capital = float(req.initial_capital)
    acc.cash = float(req.initial_capital)
    db.commit()
    return _paper_summary_from_db(db, acc)


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
@app.get("/api/index")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
