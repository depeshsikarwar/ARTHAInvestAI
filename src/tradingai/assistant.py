"""Human-centric conversational assistant (ARTHA AI) & plain-English result formatters."""

from __future__ import annotations

import re
from typing import Any

from tradingai.compiler import compile_strategy
from tradingai.dsl import StrategyDSL
from tradingai.learn import find_learn_topic


def format_backtest_plain_english(backtest: dict[str, Any]) -> dict[str, Any]:
    """Translate quantitative backtest metrics into ordinary, clear English."""
    m = backtest["metrics"]
    trades = m["total_trades"]
    wins = round(trades * (m["win_rate_pct"] / 100.0)) if trades else 0
    losses = max(0, trades - wins)
    pnl_inr = round(m["final_equity"] - m["initial_capital"], 2)
    direction = "gained" if pnl_inr >= 0 else "lost"

    summary = (
        f"Your strategy was tested on historical market data with ₹{m['initial_capital']:,.0f} in simulated capital. "
        f"It placed {trades} simulated trades — making money in {wins} trades and losing money in {losses} trades. "
        f"After Indian taxes and charges (₹{m['total_charges']:,.0f}), it {direction} ₹{abs(pnl_inr):,.0f} "
        f"({m['total_return_pct']}%), compared to {m['benchmark_return_pct']}% for simply holding the same stocks. "
        f"During its worst peak-to-trough decline, the simulated portfolio fell by {m['max_drawdown_pct']}%."
    )

    return {
        "plain_english_summary": summary,
        "winning_trades": wins,
        "losing_trades": losses,
        "net_profit_inr": pnl_inr,
        "disclaimer": "This is a historical simulation, not a guarantee of future returns.",
    }


def format_risk_plain_english(backtest: dict[str, Any], adversarial: dict[str, Any]) -> dict[str, Any]:
    """Explain strategy risk in everyday language without arbitrary opaque scores."""
    m = backtest["metrics"]
    verdict = adversarial.get("verdict", "PASS_WITH_CAUTIONS")

    if verdict == "HIGH_RISK" or m["max_drawdown_pct"] > 15.0:
        level = "High Historical Risk"
    elif verdict == "RESILIENT" and m["max_drawdown_pct"] <= 8.0:
        level = "Moderate / Controlled Historical Risk"
    else:
        level = "Moderate Historical Risk"

    reasons = [c["finding"] for c in adversarial.get("challenges", [])]
    if m["max_consecutive_losses"] >= 3:
        reasons.append(f"It had a streak of {m['max_consecutive_losses']} losing trades in a row.")

    improvements = [
        "Consider testing with a smaller position size per trade (for example, 10% instead of 20%).",
        "Diversify across 3–5 stocks from different sectors rather than relying on a single stock.",
    ]

    return {
        "risk_level": level,
        "reasons": reasons,
        "improvements": improvements,
        "limitation": "Historical risk checks cannot predict sudden market crashes or future regime changes.",
    }


def _has_market_mention(text: str) -> bool:
    lower = text.lower()
    keywords = [
        "nifty", "bank", "it", "pharma", "auto", "reliance", "tcs", "infy",
        "infosys", "hdfc", "icici", "sbi", "wipro", "hcl", "airtel", "itc", "maruti",
        "stock", "indian",
    ]
    return any(k in lower for k in keywords)


def _has_rule_mention(text: str) -> bool:
    lower = text.lower()
    keywords = [
        "rsi", "macd", "sma", "ema", "bollinger", "fall", "drop", "break",
        "above", "below", "cross", "trend", "pullback", "dip", "momentum",
    ]
    return any(k in lower for k in keywords)


async def handle_chat_turn(
    message: str,
    context: dict[str, Any] | None = None,
    portfolio_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Conversational router for ARTHA AI.

    Understands intent, asks one helpful clarification question when needed,
    explains concepts simply, or compiles a White-Box StrategyDSL.
    """
    msg = message.strip()
    lower = msg.lower()
    ctx = context or {}

    # 0. Context-aware page analysis (Top Gainers, Top Losers, Company Detail)
    page = ctx.get("page")
    page_data = ctx.get("page_data")
    if page in {"top_gainers", "top_losers"} and isinstance(page_data, dict):
        items = page_data.get("items", [])[:5]
        if not items:
            return {
                "reply": "There are no matching stocks in the current movers list for the selected filter. Try switching to All NSE or a 1W/1M timeframe.",
                "intent": "page_context",
                "options": ["Create a strategy", "Ask another question"],
            }
        lines = [
            f"- **{it['symbol']}** ({it['sector']}): ₹{it['latest_price']} ({'+' if it['pct_change'] >= 0 else ''}{it['pct_change']}%)"
            for it in items
        ]
        label = "gainers" if page == "top_gainers" else "decliners"
        return {
            "reply": (
                f"**Observed Facts ({page_data.get('timeframe', '1d').upper()} {label} in {page_data.get('universe', 'ALL')}):**\n\n"
                + "\n".join(lines)
                + "\n\n**Important Note:** These figures come from cached end-of-day price bars. "
                "Price movement alone does not tell us *why* a stock moved (such as earnings or news) without a live news feed, "
                "and past moves do not guarantee future direction."
            ),
            "intent": "page_context",
            "options": [f"Create a strategy for {items[0]['symbol']}", "Explain RSI in simple words"],
        }

    if page == "company" and isinstance(page_data, dict) and page_data.get("symbol"):
        ind = page_data.get("indicators", {})
        sym = page_data["symbol"]
        return {
            "reply": (
                f"**Verified Technical Snapshot for {page_data.get('company_name', sym)} ({sym}):**\n\n"
                f"- **Latest Price:** ₹{page_data.get('latest_price')} ({page_data.get('change_pct')}%) as of {page_data.get('data_timestamp')}\n"
                f"- **RSI(14):** {ind.get('rsi_14', '-')} · **EMA(50):** {ind.get('ema_50', '-')} · **SMA(20):** {ind.get('sma_20', '-')}\n\n"
                f"**Interpretation:** An RSI below 30 is commonly viewed as oversold, while above 70 is overbought. "
                f"Would you like to build and backtest a strategy specifically for {sym}?"
            ),
            "intent": "page_context",
            "options": [f"Create a strategy for {sym} when RSI(14) < 35", "Explain RSI in simple words"],
        }

    # 1. Portfolio explanation intent
    if any(p in lower for p in ["my portfolio", "explain portfolio", "what do i own", "my holdings"]):
        if not portfolio_summary:
            return {
                "reply": "I don't see an active paper portfolio yet. You can start with ₹1,00,000 in simulated cash in the Paper Portfolio tab.",
                "intent": "portfolio_explain",
                "options": ["Go to Paper Portfolio", "Create a strategy"],
            }
        cash = portfolio_summary.get("cash", 0)
        holdings = portfolio_summary.get("holdings_value", 0)
        pnl = portfolio_summary.get("total_pnl", 0)
        positions = portfolio_summary.get("positions", [])
        pos_desc = (
            ", ".join(f"{p['symbol']} ({p['quantity']} shares)" for p in positions)
            if positions
            else "no stocks yet"
        )
        return {
            "reply": (
                f"Here is your simulated paper portfolio in plain English: "
                f"You currently have ₹{cash:,.0f} in virtual cash and ₹{holdings:,.0f} invested across {pos_desc}. "
                f"Overall, your simulated portfolio is {'up' if pnl >= 0 else 'down'} ₹{abs(pnl):,.0f}."
            ),
            "intent": "portfolio_explain",
            "options": ["Create a new strategy", "Learn about diversification"],
        }

    # 2. Investment budget guidance (e.g., "I have ₹10,000")
    if re.search(r"i have\s*(?:₹|rs\.?|inr)?\s*[\d,]+", lower) and not _has_rule_mention(lower):
        return {
            "reply": (
                "That's a great place to start! With a set budget, the most important first step is deciding how much risk "
                "you're comfortable taking and never putting all of it into a single stock. "
                "Would you like to test a simple beginner strategy on NIFTY 50 stocks using virtual paper money first?"
            ),
            "intent": "guidance",
            "options": [
                "Yes, build a NIFTY 50 strategy",
                "Explain diversification first",
                "Show me how backtesting works",
            ],
        }

    # 3. Educational / jargon question
    if any(lower.startswith(prefix) for prefix in ["explain ", "what is ", "what does ", "how does "]) or "drawdown" in lower:
        topic = find_learn_topic(lower)
        if topic:
            extra = ""
            if "drawdown" in lower:
                extra = "Specifically, **Maximum Drawdown** measures the biggest peak-to-bottom drop your portfolio experienced during a test—so you know how bumpy the ride was. "
            return {
                "reply": (
                    f"{extra}**{topic['title']}**\n\n"
                    f"{topic['definition']}\n\n"
                    f"**Example:** {topic['example']}\n\n"
                    f"**Common mistake to avoid:** {topic['common_mistakes']}"
                ),
                "intent": "learn",
                "options": ["Create a strategy using this", "Ask another question"],
            }

    # 4. Market overview question
    if "market" in lower and any(w in lower for w in ["today", "happening", "overview", "how is"]):
        return {
            "reply": (
                "You can view the latest NIFTY 50, SENSEX, and BANK NIFTY snapshot right on the **Home** tab. "
                "Note that in local/offline mode, ARTHA clearly labels cached or demo data and never invents live exchange prices. "
                "Would you like to test a strategy on NIFTY 50 or BANK NIFTY?"
            ),
            "intent": "market_overview",
            "options": ["Create a NIFTY 50 strategy", "Create a BANK NIFTY strategy"],
        }

    # 5. Guided Strategy Creation: check if market or rule is missing
    pending_market = ctx.get("pending_market")
    combined_prompt = f"{pending_market} {msg}".strip() if pending_market else msg

    if any(w in lower for w in ["create a strategy", "create a trading strategy", "build a strategy", "want to create"]) and not _has_rule_mention(lower):
        if not _has_market_mention(lower):
            return {
                "reply": "Absolutely! Let's build one together step by step. First, which market are you interested in?",
                "intent": "clarify_market",
                "context": {"step": "awaiting_market"},
                "options": ["NIFTY 50", "BANK NIFTY", "NIFTY IT", "Reliance & TCS"],
            }
        return {
            "reply": f"Great choice! What kind of approach would you like to explore for **{msg}**?",
            "intent": "clarify_approach",
            "context": {"pending_market": msg, "step": "awaiting_approach"},
            "options": [
                "Buy when prices fall (RSI below 35)",
                "Follow moving average trends (above 50 EMA)",
                "MACD bullish crossover",
                "I have my own idea",
            ],
        }

    if ctx.get("step") == "awaiting_market" and not _has_rule_mention(lower):
        return {
            "reply": f"Got it — we'll focus on **{msg}**. What kind of approach would you like to explore?",
            "intent": "clarify_approach",
            "context": {"pending_market": msg, "step": "awaiting_approach"},
            "options": [
                "Buy when prices fall (RSI below 35)",
                "Follow moving average trends (above 50 EMA)",
                "MACD bullish crossover",
                "I have my own idea",
            ],
        }

    if lower == "i have my own idea":
        return {
            "reply": "Perfect! Describe it in your own words — for example: 'Buy NIFTY IT stocks when they dip (RSI below 35) and exit with a 3% stop-loss or 8% profit target.' You don't need to know technical terms.",
            "intent": "awaiting_idea",
            "context": {"pending_market": pending_market, "step": "awaiting_idea"},
            "options": [],
        }

    # 6. Compile strategy from natural language
    compiled = await compile_strategy(combined_prompt)
    dsl: StrategyDSL = compiled["dsl"]
    audit = dsl.explain()["white_box_audit"]

    summary = (
        f"Here is what I understood from your idea:\n\n"
        f"- **Stocks to watch:** {', '.join(dsl.universe)}\n"
        f"- **When to buy:** {audit['entry_logic']}\n"
        f"- **When to exit:** {audit['exit_logic']}\n"
        f"- **Safety limits:** Stop-loss at {dsl.risk.stop_loss_pct}%, target at {dsl.risk.take_profit_pct}%, "
        f"using ₹{dsl.risk.initial_capital:,.0f} in simulated paper money.\n\n"
        f"No real money will be used. Would you like to test this on historical data?"
    )

    return {
        "reply": summary,
        "intent": "strategy_ready",
        "compiler": compiled["compiler"],
        "dsl": dsl.model_dump(),
        "audit": dsl.explain(),
        "context": {},
        "options": ["Test This Strategy", "Edit Stop-Loss / Target"],
    }
