"""Personal Finance Learning Companion content for ARTHA."""

from __future__ import annotations

LEARN_TOPICS: list[dict[str, object]] = [
    {
        "id": "stock",
        "title": "What is a Stock?",
        "definition": "A stock (or share) represents a small piece of ownership in a company. When you buy a share of TCS or Reliance, you become a part-owner of that business.",
        "example": "If a company has 100 shares and you own 1 share, you own 1% of the company. If the company grows and earns more profit, other investors may pay more for your share.",
        "why_it_matters": "Stocks are one of the main ways everyday investors build long-term wealth, though prices can move up and down every day.",
        "common_mistakes": "Buying a stock just because its price went up recently without understanding the business or setting a loss limit.",
        "related": ["index", "portfolio", "diversification"],
    },
    {
        "id": "index",
        "title": "What is a Market Index?",
        "definition": "An index is a basket of selected stocks that acts like a thermometer for the overall stock market or a specific sector.",
        "example": "Instead of checking 50 different company prices one by one, you can look at one index number to see whether large Indian companies went up or down today.",
        "why_it_matters": "Benchmarks let you compare whether your strategy actually beat simply holding the broad market.",
        "common_mistakes": "Thinking an index is a single company you buy directly—usually you invest via index funds or trade the constituent stocks.",
        "related": ["nifty50", "stock", "portfolio"],
    },
    {
        "id": "nifty50",
        "title": "What is NIFTY 50?",
        "definition": "NIFTY 50 is India's flagship stock market index tracking 50 of the largest, most actively traded companies listed on the National Stock Exchange (NSE).",
        "example": "It includes household names across sectors—like Reliance, TCS, HDFC Bank, Infosys, and ICICI Bank.",
        "why_it_matters": "When people ask 'How did the Indian market do today?', they usually look at NIFTY 50 or SENSEX.",
        "common_mistakes": "Assuming all 50 stocks move together; different sectors (IT vs Banking) often move differently.",
        "related": ["index", "diversification", "backtest"],
    },
    {
        "id": "rsi",
        "title": "What is RSI (Relative Strength Index)?",
        "definition": "RSI is a momentum meter from 0 to 100 that measures how fast a stock's price has been rising or falling recently.",
        "example": "An RSI below 30 often suggests a stock has fallen sharply and may be 'oversold'. An RSI above 70 suggests it has risen very fast and may be 'overbought'.",
        "why_it_matters": "It helps strategies avoid buying right after a huge spike or spot potential pullbacks.",
        "common_mistakes": "Assuming RSI below 30 means a stock must immediately bounce up—in a strong downtrend, RSI can stay low for weeks.",
        "related": ["macd", "stop_loss", "backtest"],
    },
    {
        "id": "macd",
        "title": "What is MACD?",
        "definition": "MACD tracks the relationship between two moving averages of a stock's price to show whether upward or downward momentum is strengthening.",
        "example": "When the fast MACD line crosses above its signal line, traders call it a 'bullish crossover'—a sign upward momentum may be starting.",
        "why_it_matters": "It helps trend-following strategies enter when momentum shifts rather than guessing bottoms.",
        "common_mistakes": "Using MACD alone in flat, sideways markets where it can give frequent false signals.",
        "related": ["rsi", "backtest", "stop_loss"],
    },
    {
        "id": "stop_loss",
        "title": "What is a Stop-Loss?",
        "definition": "A stop-loss is a pre-decided exit price where you automatically close a losing trade to protect your remaining money.",
        "example": "If you buy a stock at ₹1,000 with a 3% stop-loss, you exit if the price drops to ₹970—limiting your loss to ₹30 per share.",
        "why_it_matters": "One big unstopped loss can wipe out months of careful gains. Stop-losses keep small mistakes from becoming disasters.",
        "common_mistakes": "Setting the stop-loss too tight (getting exited by normal daily noise) or removing it when a trade goes against you.",
        "related": ["risk_management", "portfolio", "backtest"],
    },
    {
        "id": "backtest",
        "title": "What is a Backtest?",
        "definition": "A backtest replays your trading rules on past market prices to see how the strategy would have performed historically.",
        "example": "Before risking real money on 'Buy NIFTY IT when RSI < 35', ARTHA simulates that exact rule over the last 2 years of prices, including Indian taxes and fees.",
        "why_it_matters": "It lets you test ideas with evidence instead of gut feeling.",
        "common_mistakes": "Assuming a great backtest guarantees future profits—markets change, and rules can be over-tuned to the past.",
        "related": ["rsi", "stop_loss", "risk_management"],
    },
    {
        "id": "portfolio",
        "title": "What is a Portfolio?",
        "definition": "Your portfolio is the complete collection of your investments—cash plus all the stocks or assets you currently hold.",
        "example": "If you have ₹70,000 in cash and ₹30,000 in TCS and HDFC Bank shares, your total portfolio value is ₹1,00,000.",
        "why_it_matters": "Tracking the whole portfolio shows your true risk and progress, not just one lucky or unlucky stock.",
        "common_mistakes": "Focusing on one winning stock while ignoring that the overall portfolio is losing money or overly concentrated.",
        "related": ["diversification", "risk_management", "stock"],
    },
    {
        "id": "diversification",
        "title": "What is Diversification?",
        "definition": "Diversification means spreading your money across different stocks or sectors so one bad event doesn't hurt everything you own.",
        "example": "Instead of putting 100% of your money into one IT stock, you split it across IT, Banking, and Energy companies.",
        "why_it_matters": "It smooths out your ride and reduces the chance of a single company's bad news ruining your portfolio.",
        "common_mistakes": "Thinking owning 5 IT stocks is diversified—they often fall together during an IT slowdown.",
        "related": ["portfolio", "risk_management", "nifty50"],
    },
    {
        "id": "risk_management",
        "title": "What is Risk Management?",
        "definition": "Risk management is the set of rules that controls how much money you can lose on any single trade, day, or position.",
        "example": "Limiting each trade to 20% of your portfolio, always using a stop-loss, and pausing trading if daily losses hit 3%.",
        "why_it_matters": "Surviving bad market periods is the #1 requirement for long-term investing success.",
        "common_mistakes": "Betting too much on a 'sure thing' or ignoring brokerage, STT, and taxes.",
        "related": ["stop_loss", "portfolio", "diversification"],
    },
]


def find_learn_topic(query: str) -> dict[str, object] | None:
    q = query.lower()
    keyword_map = {
        "rsi": "rsi",
        "relative strength": "rsi",
        "macd": "macd",
        "stop-loss": "stop_loss",
        "stop loss": "stop_loss",
        "backtest": "backtest",
        "drawdown": "risk_management",
        "diversif": "diversification",
        "nifty": "nifty50",
        "index": "index",
        "portfolio": "portfolio",
        "risk": "risk_management",
        "stock": "stock",
        "share": "stock",
    }
    for kw, topic_id in keyword_map.items():
        if kw in q:
            for t in LEARN_TOPICS:
                if t["id"] == topic_id:
                    return t
    return None
