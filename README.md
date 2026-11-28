# ARTHA — Autonomous Research, Trading & Human Approval

An open-source, India-first AI investment research, White-Box strategy compiler, Indian cost-aware backtester, independent fail-closed Risk Guardian, and paper trading platform.

> **Philosophy:** `Think → Research → Build → Test → Challenge → Validate Risk → Simulate → Human Decision`

## Key Features

- **White-Box Strategy Compiler (`src/tradingai/dsl.py`, `compiler.py`):** Converts plain English into a validated, inspectable `StrategyDSL` (zero arbitrary LLM code execution). Works offline via deterministic NLP or with `OPENAI_API_KEY`.
- **Multi-Agent Research Pipeline (`src/tradingai/agents/`):**
  - `TechnicalAnalysisAgent`: Computes verified indicators (`RSI`, `EMA`, `SMA`, `MACD`, `Bollinger`, `ATR`).
  - `BacktestingAgent`: Next-bar-open simulation with Indian statutory charges (STT, Stamp Duty, NSE txn, SEBI fee, 18% GST), Sortino, Profit Factor, Benchmark comparison, and 70/30 In-Sample / Out-of-Sample validation.
  - `AdversarialReviewerAgent`: Challenges strategies for overfitting, OOS decay, transaction cost drag, drawdown, and concentration.
  - `PortfolioAnalystAgent` & `ExplanationAgent`: Summarizes facts, assumptions, and cautions.
- **Independent Risk Guardian (`src/tradingai/risk_engine.py`):** Fail-closed deterministic validator enforcing kill switch, max daily loss, max position size, max portfolio exposure, stop-loss bounds, max open positions, max order quantity, daily order cap, and restricted symbols.
- **Persistence & Auth (`src/tradingai/db.py`, `auth.py`):** SQLAlchemy ORM (SQLite default, PostgreSQL-ready via `ARTHA_DATABASE_URL`) + PBKDF2 password hashing and HMAC-signed bearer tokens.

## Quickstart

```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env
pytest -v
uvicorn tradingai.api:app --reload --port 8000
```

Open `http://127.0.0.1:8000` in your browser.

## Documentation & License

- [Architecture & SEBI Compliance](ARCHITECTURE.md)
- [Technical Assessment & Roadmap](docs/ASSESSMENT.md)
- [Contributing Guide](CONTRIBUTING.md)
- Licensed under [Apache 2.0](LICENSE)
