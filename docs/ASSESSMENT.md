# ARTHA — Technical Assessment & Implementation Roadmap

**Date:** 2026-11-28  
**Repository:** `/Users/depeshsikarwar/Desktop/TradingAI`  
**Target:** Transform the Phase 1 `TradingAI` MVP into **ARTHA (Autonomous Research, Trading & Human Approval)**.

---

## 1. Existing Repository Assessment

### Existing Architecture & Stack
- **Backend:** Python 3.11+, FastAPI (`src/tradingai/api.py`), Pydantic v2, Pandas, NumPy, DuckDB (`data/market_cache.duckdb`), `yfinance`, `httpx`.
- **Frontend:** Single-page HTML + Tailwind CDN + TradingView Lightweight Charts (`static/index.html`).
- **Tests:** Pytest (`tests/test_dsl_compiler.py`, `tests/test_costs_backtester.py`, `tests/test_paper_and_api.py`) — 6/6 passing.

### Retained Working Components
1. `src/tradingai/dsl.py`: Strict Pydantic `StrategyDSL` with White-Box `.explain()` audit output (prevents arbitrary LLM code execution).
2. `src/tradingai/compiler.py`: Plain-English to `StrategyDSL` compiler with OpenAI structured-output support + deterministic offline NLP fallback.
3. `src/tradingai/indicators.py`: Deterministic `SMA`, `EMA`, `RSI`, `MACD`, `BB`, `ATR` and crossover evaluator.
4. `src/tradingai/costs.py`: Accurate Indian NSE equity statutory cost model (Brokerage, STT, Exchange Txn, SEBI Fee, Stamp Duty, 18% GST).
5. `src/tradingai/data.py`: DuckDB-cached OHLCV service + `BrokerAdapter` interface (`KiteConnectAdapter`, `UpstoxAdapter` stubs with live orders blocked).

### Missing Features, Technical Debt & Security Gaps
| Area | Gap / Risk | Priority |
| :--- | :--- | :--- |
| **Risk Management** | No independent, fail-closed Risk Guardian. Paper engine & backtester lack centralized exposure, daily loss, order-qty, frequency, instrument-restriction, and kill-switch enforcement. | **P0** |
| **Persistence & Audit** | `PaperTradingEngine` is in-memory only; strategies, backtest runs, risk decisions, and audit logs are lost on restart. | **P0** |
| **Authentication & Isolation** | No user accounts, password hashing, or user-level data isolation on API endpoints. | **P1** |
| **Backtester Rigor** | Missing Sortino, Profit Factor, Consecutive Wins/Losses, Benchmark comparison, Train/Test (Out-of-Sample) split, and reproducibility metadata (`engine_version`, `dataset_id`, `params_hash`). | **P1** |
| **Multi-Agent System** | Only a single-step compiler exists. Missing specialized Technical, Backtesting, Adversarial Reviewer, Portfolio Analyst, and Explanation agents. | **P1** |
| **Open-Source & Ops** | Missing `.env.example`, `LICENSE` (Apache 2.0), `CONTRIBUTING.md`, structured logging, and `sqlalchemy` persistence. | **P2** |

---

## 2. Implementation Roadmap (Incremental)

1. **Independent Risk Guardian (`src/tradingai/risk_engine.py`)**
   - Fail-closed `RiskGuardian.evaluate(proposal, portfolio_state, config) -> RiskDecision`.
   - Enforces: kill switch, max daily loss, max position size, max portfolio exposure, stop-loss/take-profit presence & bounds, max open positions, max order quantity, trading frequency cap, and allowed/restricted instruments.
2. **Persistence & Auth (`src/tradingai/db.py`, `src/tradingai/auth.py`)**
   - SQLAlchemy ORM with SQLite default (`DATABASE_URL` configurable for PostgreSQL).
   - Tables: `users`, `strategies`, `backtest_runs`, `paper_accounts`, `paper_orders`, `paper_positions`, `risk_configurations`, `risk_decisions`, `audit_logs`.
   - PBKDF2-HMAC-SHA256 password hashing + HMAC-signed bearer tokens.
3. **Quantitative Backtester Upgrade (`src/tradingai/backtester.py`)**
   - Add Sortino, Profit Factor, Avg Win/Loss, Max Consecutive Wins/Losses, Benchmark comparison, Out-of-Sample split (`in_sample` vs `out_of_sample`), and reproducibility manifest.
4. **Multi-Agent Pipeline (`src/tradingai/agents/`)**
   - `StrategyEngineerAgent`, `TechnicalAnalysisAgent`, `BacktestingAgent`, `AdversarialReviewerAgent`, `PortfolioAnalystAgent`, `ExplanationAgent` orchestrated deterministically with clear data provenance.
5. **API, UI & Docs (`src/tradingai/api.py`, `static/index.html`, `README.md`)**
   - Wire Risk Center, Multi-Agent Research & Adversarial Review, Strategy History, and Paper Trading with persistent accounts into the API and UI.
