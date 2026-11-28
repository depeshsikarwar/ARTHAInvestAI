# TradingAI (India) — Architecture & SEBI Compliance Blueprint

> **Concept:** A Catalyst-inspired, plain-English investment & trading strategy builder, backtester, and paper-trading platform built for Indian markets (NSE/BSE) on top of Indian broker APIs (Zerodha Kite Connect, Upstox), designed from day one around SEBI's 2025–2026 retail algorithmic trading framework.

---

## 1. Product Core & Differentiation

| Dimension | Catalyst (US Reference) | TradingAI (India Adaptation) |
| :--- | :--- | :--- |
| **Input** | Plain-English investment thesis | Plain-English trading/investing idea (Equities first, F&O later) |
| **AI Role** | Signal gathering, backtesting, sizing, stop-loss | Compiles natural language into a **transparent White-Box Strategy DSL**, backtests with Indian taxes/charges, sizes positions within risk limits |
| **Execution** | Human-in-the-loop confirmation before order placement | **Phase 1:** Backtest & Paper Trading only<br>**Phase 2:** User-confirmed order/basket execution<br>**Phase 3:** SEBI-compliant empanelled algo execution |
| **Differentiation vs. Streak / Tradetron / AlgoTest** | Agentic UX vs. drag-and-drop / form builders | Natural-language-to-deterministic-DSL workflow + institutional-grade risk/cost modeling + strict white-box transparency |

---

## 2. SEBI Regulatory & Compliance Architecture

SEBI's **"Safer Participation of Retail Investors in Algorithmic Trading"** circular (issued Feb 4, 2025; fully enforced across brokers by **April 1, 2026**) governs all retail API/algo activity in India:

1. **White-Box vs. Black-Box Rule (Critical Design Constraint)**
   - **White-Box Algos:** Underlying logic is fully visible, inspectable, and replicable by the retail user.
   - **Black-Box Algos:** Hidden/proprietary logic requires the provider to register as a **SEBI Research Analyst (RA)**, maintain research reports, and treat every code change as a new strategy approval.
   - **Architectural Decision:** TradingAI **must operate strictly as a White-Box compiler**. Every plain-English prompt must compile into a human-readable, deterministic **Strategy DSL (JSON + plain-English breakdown)** that the user can inspect, edit, and verify before running.

2. **Phased Compliance Path**
   - **Phase 1 — Backtesting & Paper Trading Only (No Live Orders):**
     - No orders are routed to exchanges; no Exchange Algo-ID, Static IP order-whitelisting, or exchange empanelment is required.
     - Market data is fetched via authorized broker APIs (Kite Connect / Upstox) or licensed data feeds.
   - **Phase 2 — Human-in-the-Loop (HITL) Order Confirmation:**
     - User explicitly reviews and clicks **Confirm** for every order/basket.
     - Orders are routed through the user's own authenticated broker session (OAuth + 2FA).
   - **Phase 3 — Automated Live Execution (Future):**
     - **Broker-Principal Model:** Stockbrokers are legally accountable principals; TradingAI (as tech vendor/agent) must be **empanelled with NSE/BSE**.
     - **Unique Algo-ID:** Every automated order must carry an exchange-assigned Algo-ID.
     - **Static IP Mandate:** All order-placement API traffic must originate from whitelisted primary/backup static IPv4/IPv6 addresses.
     - **Velocity & Kill Switch:** Enforce `≤ 10 orders/second` retail threshold, per-strategy max loss, daily drawdown circuit breakers, and instant broker/exchange kill-switch hooks.

---

## 3. System Architecture

```mermaid
flowchart TD
    U["User (Plain English Prompt)"] --> LLM["Strategy Compiler Agent (Structured Output)"]
    LLM --> DSL["White-Box Strategy DSL (JSON + Rules Summary)"]
    DSL --> VAL["Validator & Instrument Resolver (NSE/BSE Master)"]
    VAL --> BT["Deterministic Backtest Engine (Indian Cost Model)"]
    VAL --> PT["Paper Trading Engine (Simulated Fills & Risk Limits)"]
    BT --> UI["Web UI (Equity Curve, Drawdown, Trade Log, Risk Metrics)"]
    PT --> UI
    UI --> HITL["Human-in-the-Loop Confirmation Gate (Phase 2+)"]
    HITL -. "Disabled in Phase 1" .-> BA["Broker Adapter Layer"]
    BA --> KITE["Zerodha Kite Connect"]
    BA --> UPSTOX["Upstox API"]
    KITE --> CACHE["Local Market Data Store (Parquet / DuckDB)"]
    UPSTOX --> CACHE
```

---

## 4. Core Components

### A. Strategy Compiler (AI -> Deterministic DSL)
Instead of letting an LLM execute arbitrary generated Python (unsafe and non-reproducible), the LLM outputs a strict **Strategy DSL** validated via Pydantic/JSON Schema:
- **Universe:** NSE symbol list or index constituents (e.g., `NIFTY50`, `RELIANCE`, `TCS`), validated against the broker's daily instrument master.
- **Timeframe:** `1m`, `5m`, `15m`, `1h`, `1d`.
- **Entry / Exit Conditions:** Composable indicator expressions (`RSI(14) < 35`, `Close > EMA(200)`, `MACD_Cross_Above`).
- **Risk & Position Sizing:**
  - `max_risk_per_trade_pct` (e.g., `1.0%` of capital)
  - `stop_loss_pct` or `ATR` multiplier
  - `take_profit_pct` / trailing stop
  - `max_open_positions` & `max_daily_drawdown_pct`

### B. Deterministic Backtest Engine (Indian Market Realism)
A backtest in India is misleading without local transaction costs. The engine must model:
- **Brokerage:** Zero (equity delivery) or flat ₹20/order (intraday/F&O).
- **STT (Securities Transaction Tax):** Delivery vs. Intraday/F&O rates.
- **Exchange Transaction Charges, SEBI Turnover Fee, Stamp Duty, and GST (18% on brokerage + txn charges).**
- **Slippage & Liquidity:** Configurable bps slippage and next-bar open execution (preventing look-ahead bias).
- **Outputs:** CAGR, Total Return, Max Drawdown, Sharpe, Sortino, Win Rate, Profit Factor, Expectancy, and per-trade ledger.

### C. Broker Adapter Layer & Rate-Limit Strategy

| Capability | Zerodha Kite Connect | Upstox API |
| :--- | :--- | :--- |
| **Pricing** | ₹500/month (Connect tier for historical + WebSocket) | Free base API access |
| **Historical Data** | `3 req/sec` limit | Dedicated historical & expired F&O endpoints |
| **Quotes / WebSocket** | `1 req/sec` REST; WebSocket for live ticks | Up to `50 req/sec` OHLC/quotes; WebSocket ticks |
| **Orders (Phase 2+)** | `10 req/sec`, `400/min`, `5,000/day` | `10 req/sec` regular (`50 req/sec` registered) |
| **Auth & IP** | Daily OAuth + 2FA; Static IP mandatory for orders | Daily OAuth + 2FA (analytics read-only token option); Static IP for automated orders |

**Caching Strategy:** Because Kite Connect caps historical candle fetches at `3 req/sec`, all fetched OHLCV data is cached locally in **DuckDB / Parquet** partitioned by `symbol` and `timeframe`, only fetching incremental deltas.

### D. Paper Trading Engine
- Subscribes to live WebSocket ticks (or 1-minute polled quotes in dev) from the connected broker.
- Evaluates active White-Box strategies on candle close.
- Simulates fills against bid/ask or last-traded price + slippage, tracks virtual cash, margin, unrealized/realized P&L, and triggers virtual stop-losses/targets.
- Logs every signal and simulated order for full auditability.

---

## 5. Recommended Tech Stack

- **Backend & Quant Engine:** Python 3.11+, `FastAPI`, `Pydantic`, `Polars` / `Pandas`, `DuckDB` (market data & fast vectorized/event-driven backtesting), `SQLite` / `PostgreSQL` (strategies, backtests, paper trades).
- **Frontend:** `Next.js` (TypeScript, Tailwind CSS) + `TradingView Lightweight Charts` for interactive candlestick, indicator, and equity-curve visualization.
- **Broker SDKs:** `kiteconnect` (official Python SDK) & `upstox-python-sdk`.

---

## 6. Phased Implementation Plan

1. **Phase 1: Core Engine & Local MVP (No Broker Order Risk)**
   - Define `StrategyDSL` Pydantic schema + LLM plain-English compiler.
   - Build historical data ingestion/cache (DuckDB/Parquet) with Kite Connect / Upstox (or Yahoo Finance/NSE fallback for offline dev).
   - Build deterministic backtester with full Indian tax/charge model.
   - Build Paper Trading engine + Next.js dashboard (chat input -> inspectable DSL -> backtest charts -> paper portfolio).
2. **Phase 2: Live Broker Data & HITL Order Preview**
   - Integrate Kite/Upstox OAuth + daily token refresh flow.
   - Live WebSocket feed driving real-time paper trading & alerts.
   - User-confirmed order placement (explicit "Approve & Send Order" modal).
3. **Phase 3: SEBI-Compliant Live Algo Execution**
   - Static IP cloud deployment (primary + secondary IPv4).
   - Broker-principal partnership & NSE/BSE Algo Provider empanelment.
   - Exchange Algo-ID tagging, `≤ 10 OPS` rate limiter, and kill-switch controls.
