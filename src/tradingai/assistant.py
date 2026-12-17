"""Human-centric conversational assistant (ARTHA AI) & plain-English result formatters.

All market/price answers are strictly tool-grounded (MarketDataService + deterministic
indicators/planners). Unknown facts are never fabricated, and no future returns are promised.
"""

from __future__ import annotations

import re
from typing import Any

from tradingai.compiler import compile_strategy
from tradingai.data import MarketDataService
from tradingai.dsl import StrategyDSL
from tradingai.intelligence.global_analyst import ask_global_analyst, detect_symbol_in_question
from tradingai.learn import find_learn_topic

TRADING_CONCEPTS: list[tuple[tuple[str, ...], dict[str, str]]] = [
    (
        ("vwap", "volume weighted"),
        {
            "title": "VWAP (Volume Weighted Average Price)",
            "definition": "VWAP is the average price a security traded at over a lookback window, weighted by trading volume.",
            "example": "Institutions often treat price holding above VWAP as intraday/short-term buyer control, and below VWAP as seller control.",
            "mistake": "Treating VWAP as a hard support wall in a strong news-driven selloff.",
        },
    ),
    (
        ("atr", "average true range"),
        {
            "title": "ATR (Average True Range)",
            "definition": "ATR measures an instrument's typical daily price swing (volatility), including overnight gaps.",
            "example": "If TCS has an ATR(14) of ₹55, placing a ₹10 stop-loss is too tight and will likely get stopped out by normal noise. ARTHA's Exit Planner uses 1.2x–1.5x ATR.",
            "mistake": "Using the same fixed % stop-loss for both low-volatility blue chips and high-volatility crypto or small caps.",
        },
    ),
    (
        ("ema", "sma", "moving average", "crossover"),
        {
            "title": "Moving Averages (SMA & EMA)",
            "definition": "SMA averages closing prices equally over N bars; EMA gives more weight to recent prices so it reacts faster to trend shifts.",
            "example": "When the 20 EMA crosses above the 50 EMA, trend followers view it as an upward momentum shift ('Golden/Bullish crossover').",
            "mistake": "Using moving average crossovers in sideways, range-bound markets where they generate repeated whipsaw losses.",
        },
    ),
    (
        ("bollinger", "bb_upper", "bb_lower"),
        {
            "title": "Bollinger Bands",
            "definition": "Bollinger Bands plot a 20-period SMA with upper and lower bands at ±2 standard deviations of price volatility.",
            "example": "Bands squeeze together during quiet consolidation and expand when a breakout or volatile move begins.",
            "mistake": "Automatically shorting just because price touches the upper band—strong trends often 'walk the band'.",
        },
    ),
    (
        ("risk reward", "risk-reward", "risk to reward", "r:r", "reward ratio"),
        {
            "title": "Risk-to-Reward Ratio (R:R)",
            "definition": "R:R compares your potential loss (Entry minus Stop-Loss) against your planned gain (Target minus Entry).",
            "example": "Entering at ₹1,000 with a ₹970 stop-loss (₹30 risk) and a ₹1,090 target (₹90 reward) is a 1:3 R:R—so even a 40% win rate can be profitable.",
            "mistake": "Moving your stop-loss further away mid-trade, which silently ruins your R:R.",
        },
    ),
    (
        ("position siz", "how many shares", "lot size", "kelly"),
        {
            "title": "Position Sizing",
            "definition": "Position sizing calculates how many shares to buy so that if your stop-loss triggers, you only lose your planned % of capital (often 1%–2%).",
            "example": "With ₹1,00,000 capital and 1% max risk (₹1,000), if Entry - Stop-Loss = ₹50/share, you buy 20 shares (₹1,000 / ₹50).",
            "mistake": "Putting the same fixed rupee amount into every trade regardless of how wide the stop-loss is.",
        },
    ),
    (
        ("trailing stop", "trail stop"),
        {
            "title": "Trailing Stop-Loss",
            "definition": "A trailing stop moves up automatically as the price rises in your favor, locking in unrealized profits while never moving downward.",
            "example": "If you trail 1.5x ATR below the highest close after hitting Target 1, a sudden reversal exits with gains preserved.",
            "mistake": "Trailing too tightly right after entry before the trade has room to develop.",
        },
    ),
    (
        ("candlestick", "doji", "hammer", "engulfing", "pin bar", "shooting star"),
        {
            "title": "Candlestick Patterns",
            "definition": "Candles show Open, High, Low, and Close for a session. Long wicks show price rejection; engulfing candles show momentum reversal.",
            "example": "A Hammer near support has a long lower wick (buyers rejected lower prices). A Doji signals indecision.",
            "mistake": "Trading a single candle pattern in isolation without checking overall trend, volume, and key support/resistance.",
        },
    ),
    (
        ("support", "resistance", "breakout", "opening range", "orb", "bull flag"),
        {
            "title": "Support, Resistance & Breakouts",
            "definition": "Support is a price zone where buying demand has previously halted declines; resistance is where selling supply has capped rallies.",
            "example": "A 20-bar breakout occurs when price closes above its prior 20-session high—ideally confirmed by above-average volume (>1.5x).",
            "mistake": "Chasing breakouts with low volume or without a pre-defined invalidation stop-loss.",
        },
    ),
    (
        ("sharpe", "sortino", "profit factor", "cagr", "monte carlo", "walk forward"),
        {
            "title": "Quantitative Strategy Metrics",
            "definition": "Sharpe measures return per unit of total volatility; Sortino penalizes only downside volatility; Profit Factor = Gross Wins / Gross Losses.",
            "example": "A Sharpe > 1.0 and Profit Factor > 1.5 across out-of-sample (walk-forward) data suggests a strategy held up beyond its training window.",
            "mistake": "Optimizing parameters until in-sample Sharpe looks huge (overfitting) while out-of-sample performance collapses.",
        },
    ),
    (
        ("short sell", "shorting", "margin", "leverage", "intraday", "mis", "cnc"),
        {
            "title": "Short Selling, Margin & Product Types (CNC vs MIS)",
            "definition": "Delivery (CNC) holds shares across days with full cash; Intraday (MIS) closes positions same-day. Short selling profits when price falls by borrowing and selling first.",
            "example": "In ARTHA Phase 1, paper trading focuses on cash-secured equity simulation with mandatory stop-losses and daily loss caps.",
            "mistake": "Using heavy intraday leverage without hard stop-losses—losses compound just as fast as gains.",
        },
    ),
    (
        ("option", "call", "put", "future", "f&o", "derivatives", "iv", "vix", "pcr"),
        {
            "title": "Options, Futures & Derivatives Basics",
            "definition": "Calls give the right to buy, Puts give the right to sell at a strike before expiry. Unlike stocks, options decay over time (theta) and react to implied volatility (IV).",
            "example": "ARTHA transparently marks live NSE Option Chain / India VIX as unavailable without an authorized exchange/broker feed—never inventing F&O data.",
            "mistake": "Buying cheap out-of-the-money options right before expiry without understanding time decay and IV crush.",
        },
    ),
    (
        ("stt", "brokerage", "slippage", "charges", "taxes", "gst", "stamp"),
        {
            "title": "Transaction Costs, STT & Slippage",
            "definition": "Every real trade pays slippage (bid-ask spread) plus exchange fees, STT, SEBI charges, stamp duty, and GST.",
            "example": "A strategy with 200 tiny trades might look profitable before fees, then turn negative once realistic Indian brokerage and STT are deducted.",
            "mistake": "Running backtests with zero transaction costs and assuming live execution fills at exact closing prices.",
        },
    ),
    (
        ("p/e", "pe ratio", "eps", "earnings", "fundamental", "market cap", "valuation", "10-q", "8-k"),
        {
            "title": "Earnings & Valuation Basics (EPS, P/E, Filings)",
            "definition": "EPS is net profit per share; P/E compares share price to earnings. SEC 8-K/10-Q (US) and NSE/BSE filings report official revenue, margins, and guidance.",
            "example": "Check the AI News Intel tab for official SEC 8-K filings, RBI releases, and company news before trading around earnings.",
            "mistake": "Relying on unverified social media rumors instead of official regulatory filings and verified financial statements.",
        },
    ),
]


def _find_trading_concept(lower: str) -> dict[str, str] | None:
    for keywords, info in TRADING_CONCEPTS:
        if any(k in lower for k in keywords):
            return info
    return None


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
        "stock", "indian", "aapl", "apple", "nvda", "nvidia", "msft", "tsla", "tesla", "btc", "us ",
    ]
    return any(k in lower for k in keywords)


def _has_rule_mention(text: str) -> bool:
    lower = text.lower()
    keywords = [
        "rsi", "macd", "sma", "ema", "bollinger", "fall", "drop", "break",
        "above", "below", "cross", "trend", "pullback", "dip", "momentum", "stop-loss", "target",
    ]
    return any(k in lower for k in keywords)


def _is_strategy_intent(lower: str) -> bool:
    if any(w in lower for w in ["create a strategy", "create strategy", "build a strategy", "backtest ", "test a rule"]):
        return True
    if ("when " in lower or "if " in lower) and _has_rule_mention(lower):
        return True
    if lower.startswith("buy ") and _has_rule_mention(lower):
        return True
    return False


async def handle_chat_turn(
    message: str,
    context: dict[str, Any] | None = None,
    portfolio_summary: dict[str, Any] | None = None,
    data_service: MarketDataService | None = None,
) -> dict[str, Any]:
    """Conversational router for ARTHA AI.

    Grounds all price, technical, and portfolio answers in deterministic backend tools;
    explains trading concepts accurately; compiles White-Box StrategyDSLs; and refuses
    to predict prices or fabricate unavailable exchange data.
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
                + f"\n\n**Source:** {page_data.get('data_freshness', 'Market bars')}. "
                "Price movement alone does not tell us *why* a stock moved without reading the actual news/filings in **AI Intelligence → News Intel**, "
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

    # 1. Portfolio explanation intent (with live unrealized P&L)
    if any(p in lower for p in ["my portfolio", "explain portfolio", "what do i own", "my holdings", "portfolio status"]):
        if not portfolio_summary:
            return {
                "reply": "I don't see an active paper portfolio yet. You can start with ₹1,00,000 in simulated cash in the Paper Portfolio tab.",
                "intent": "portfolio_explain",
                "options": ["Go to Paper Portfolio", "Create a strategy"],
            }
        cash = portfolio_summary.get("cash", 0)
        holdings = portfolio_summary.get("holdings_value", 0)
        pnl = portfolio_summary.get("total_pnl", 0)
        unrealized = portfolio_summary.get("unrealized_pnl", 0)
        positions = portfolio_summary.get("positions", [])
        pos_desc = (
            ", ".join(
                f"{p['symbol']} ({p['quantity']} sh @ avg ₹{p['avg_price']}, live ₹{p['last_price']}, P&L {'+' if p.get('unrealized_pnl', 0) >= 0 else '-'}₹{abs(p.get('unrealized_pnl', 0)):,.2f})"
                for p in positions
            )
            if positions
            else "no stocks yet"
        )
        return {
            "reply": (
                f"Here is your simulated paper portfolio grounded in live market prices:\n\n"
                f"- **Virtual Cash:** ₹{cash:,.2f}\n"
                f"- **Invested Market Value:** ₹{holdings:,.2f}\n"
                f"- **Holdings:** {pos_desc}\n"
                f"- **Live Unrealized P&L:** {'+' if unrealized >= 0 else '-'}₹{abs(unrealized):,.2f} | **Overall Account P&L:** {'+' if pnl >= 0 else '-'}₹{abs(pnl):,.2f}"
            ),
            "intent": "portfolio_explain",
            "options": ["Go to Paper Portfolio", "Create a new strategy", "Learn about diversification"],
        }

    # 2. Anti-hallucination guardrail for predictions / guaranteed tips / financial advice
    is_prediction_ask = any(
        w in lower
        for w in [
            "will it go up", "go up tomorrow", "go down tomorrow", "guaranteed",
            "sure shot", "should i buy", "should i sell", "predict ", "tomorrow price",
            "give me a tip", "hot tip", "multibagger",
        ]
    )
    if is_prediction_ask:
        sym_meta = detect_symbol_in_question(msg)
        grounded_block = ""
        if sym_meta is not None and data_service is not None:
            try:
                ga = ask_global_analyst(msg, data_service)
                s = ga["sections"]
                grounded_block = (
                    f"\n\n**Verified Market Facts for {ga['instrument']} ({ga['data_freshness']}):**\n"
                    f"- {s['verified_market_data']}\n"
                    f"- {s['calculated_indicators']}\n"
                    f"- {s['ai_interpretation']}"
                )
            except Exception:
                grounded_block = ""
        return {
            "reply": (
                "**Honest Disclosure (No Prediction or Financial Advice):** No AI or indicator can predict or guarantee "
                "whether a stock will go up or down tomorrow. Beware of anyone promising 'sure-shot' tips."
                + grounded_block
                + "\n\nYou can test a rule-based strategy on historical data or calculate ATR-based stop-loss and position size first."
            ),
            "intent": "non_advisory_guardrail",
            "options": ["Explain risk-reward ratio", "Create a strategy"],
        }

    # 3. Investment budget guidance (e.g., "I have ₹10,000")
    if re.search(r"i have\s*(?:₹|\$|rs\.?|inr|usd)?\s*[\d,]+", lower) and not _has_rule_mention(lower):
        return {
            "reply": (
                "With a set trading budget, start by defining your maximum risk per trade (commonly 1%–2% of capital) "
                "and using a stop-loss before entering. You can compute exact share quantity in **AI Intelligence → Budget & Risk** "
                "or test a rule in virtual paper money first."
            ),
            "intent": "guidance",
            "options": [
                "Explain position sizing",
                "Explain risk-reward ratio",
                "Yes, build a NIFTY 50 strategy",
            ],
        }

    # 4. Educational / Trading Concept Q&A (check learn topics + expanded trading glossary)
    is_question_style = (
        any(lower.startswith(prefix) for prefix in ["explain ", "what is ", "what are ", "what does ", "how does ", "how do ", "how to ", "define ", "tell me about "])
        or "drawdown" in lower
        or (msg.endswith("?") and not _is_strategy_intent(lower))
    )
    if is_question_style:
        topic = find_learn_topic(lower)
        if topic:
            extra = ""
            if "drawdown" in lower:
                extra = "Specifically, **Maximum Drawdown** measures the biggest peak-to-bottom drop your portfolio experienced during a test—so you know how bumpy the ride was.\n\n"
            return {
                "reply": (
                    f"{extra}**{topic['title']}**\n\n"
                    f"{topic['definition']}\n\n"
                    f"**Example:** {topic['example']}\n\n"
                    f"**Common mistake to avoid:** {topic['common_mistakes']}"
                ),
                "intent": "learn",
                "options": ["Create a strategy using this", "Explain ATR", "Ask another question"],
            }
        concept = _find_trading_concept(lower)
        if concept:
            return {
                "reply": (
                    f"**{concept['title']}**\n\n"
                    f"{concept['definition']}\n\n"
                    f"**Practical example:** {concept['example']}\n\n"
                    f"**Common mistake to avoid:** {concept['mistake']}"
                ),
                "intent": "learn",
                "options": ["Explain position sizing", "Explain VWAP", "Create a strategy"],
            }

    # 5. Live Ticker / Global Instrument Analysis via tool-calling Global Analyst
    if data_service is not None and not ctx.get("step") and not _is_strategy_intent(lower):
        sym_meta = detect_symbol_in_question(msg)
        if sym_meta is not None:
            try:
                ga = ask_global_analyst(msg, data_service)
                s = ga["sections"]
                return {
                    "reply": (
                        f"**Tool-Grounded Analysis: {ga['instrument']} ({ga['exchange']} · {ga['currency']})**\n"
                        f"*Source: {ga['data_freshness']}*\n\n"
                        f"- **Market Data:** {s['verified_market_data']}\n"
                        f"- **Indicators:** {s['calculated_indicators']}\n"
                        f"- **Technical Context:** {s['ai_interpretation']}\n\n"
                        f"*{ga['disclaimer']}*"
                    ),
                    "intent": "global_analyst",
                    "options": [
                        f"Buy {ga['instrument']} when RSI(14) < 35 with 3% SL",
                        "Explain ATR",
                    ],
                }
            except Exception:
                return {
                    "reply": f"I could not retrieve verified historical bars for that symbol right now. Please verify the ticker symbol (e.g. `RELIANCE`, `TCS`, `AAPL`, `NVDA`, `BTC-USD`).",
                    "intent": "data_unavailable",
                    "options": ["What is happening in the market today?", "Create a strategy"],
                }

    # 6. Market overview question (grounded in live/cached indices)
    if "market" in lower and any(w in lower for w in ["today", "happening", "overview", "how is", "global", "us ", "crypto"]):
        if data_service is not None:
            try:
                ga = ask_global_analyst(msg, data_service)
                s = ga["sections"]
                return {
                    "reply": (
                        f"**Market Overview ({ga['exchange']} · {ga['data_freshness']})**\n\n"
                        f"- **Verified Quotes:** {s['verified_market_data']}\n"
                        f"- **Details:** {s['calculated_indicators']}\n"
                        f"- **Note:** {s['ai_interpretation']}"
                    ),
                    "intent": "market_overview",
                    "options": ["Analyze AAPL", "Analyze RELIANCE", "Create a NIFTY 50 strategy"],
                }
            except Exception:
                pass
        return {
            "reply": (
                "You can view live NIFTY 50, SENSEX, and BANK NIFTY quotes on the **Overview** and **Markets** tabs, "
                "or scan US, Crypto, FX, and NSE instruments in **AI Intelligence**."
            ),
            "intent": "market_overview",
            "options": ["Create a NIFTY 50 strategy", "Create a BANK NIFTY strategy"],
        }

    # 7. Guided Strategy Creation: check if market or rule is missing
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

    # Check direct trading concept match even without "what is" prefix (e.g., user just types "VWAP" or "position sizing")
    if not _is_strategy_intent(lower) and not _has_market_mention(lower):
        concept = _find_trading_concept(lower)
        if concept:
            return {
                "reply": (
                    f"**{concept['title']}**\n\n"
                    f"{concept['definition']}\n\n"
                    f"**Practical example:** {concept['example']}\n\n"
                    f"**Common mistake to avoid:** {concept['mistake']}"
                ),
                "intent": "learn",
                "options": ["Explain position sizing", "Create a strategy"],
            }
        topic = find_learn_topic(lower)
        if topic:
            return {
                "reply": (
                    f"**{topic['title']}**\n\n"
                    f"{topic['definition']}\n\n"
                    f"**Example:** {topic['example']}\n\n"
                    f"**Common mistake to avoid:** {topic['common_mistakes']}"
                ),
                "intent": "learn",
                "options": ["Create a strategy using this", "Ask another question"],
            }

    # Prevent compiling arbitrary non-rule questions into bogus strategies
    if is_question_style and not _is_strategy_intent(lower):
        return {
            "reply": (
                "I don't invent answers when a topic isn't backed by verified data or rules. Here is what I can accurately help with right now:\n\n"
                "- **Live Ticker & Technical Analysis:** Ask e.g. `Analyze AAPL`, `Analyze RELIANCE`, `Analyze BTC`, or `What is happening in the US market today?`\n"
                "- **Trading Concepts:** Ask about `RSI`, `MACD`, `VWAP`, `ATR`, `Bollinger Bands`, `Position Sizing`, `Risk-Reward`, `Trailing Stop`, `Short Selling`, `Options basics`, `Sharpe`, or `Brokerage/STT`\n"
                "- **Strategy Backtesting:** Describe a rule like `Buy TCS when RSI(14) < 35 with 3% stop-loss and 8% target`"
            ),
            "intent": "clarify_general",
            "options": ["Analyze AAPL", "Explain VWAP", "Explain position sizing", "Create a strategy"],
        }

    # 8. Compile strategy from natural language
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
