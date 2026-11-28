"""Modular Multi-Agent Orchestrator implementing Think -> Research -> Build -> Test -> Challenge -> Explain."""

from __future__ import annotations

from typing import Any

from tradingai.backtester import run_backtest, run_walk_forward_validation
from tradingai.compiler import compile_strategy
from tradingai.data import MarketDataService
from tradingai.dsl import IndicatorSpec, StrategyDSL
from tradingai.indicators import compute_indicator


class TechnicalAnalysisAgent:
    """Computes deterministic technical snapshots from verified OHLCV data (never invents data)."""

    name = "TechnicalAnalysisAgent"

    def analyze(self, universe: list[str], data_service: MarketDataService) -> list[dict[str, Any]]:
        snapshots: list[dict[str, Any]] = []
        for sym in universe:
            df = data_service.get_ohlcv(sym)
            if df.empty or len(df) < 30:
                snapshots.append({"symbol": sym, "status": "unavailable"})
                continue
            rsi14 = compute_indicator(df, IndicatorSpec(name="rsi", period=14)).iloc[-1]
            ema50 = compute_indicator(df, IndicatorSpec(name="ema", period=50)).iloc[-1]
            macd = compute_indicator(df, IndicatorSpec(name="macd")).iloc[-1]
            macd_sig = compute_indicator(df, IndicatorSpec(name="macd_signal")).iloc[-1]
            atr14 = compute_indicator(df, IndicatorSpec(name="atr", period=14)).iloc[-1]
            last_close = float(df["close"].iloc[-1])
            snapshots.append(
                {
                    "symbol": sym,
                    "as_of": str(df["date"].iloc[-1]),
                    "close": round(last_close, 2),
                    "rsi_14": round(float(rsi14), 2) if rsi14 == rsi14 else None,
                    "ema_50": round(float(ema50), 2) if ema50 == ema50 else None,
                    "macd_bullish": bool(macd > macd_sig),
                    "atr_14": round(float(atr14), 2) if atr14 == atr14 else None,
                }
            )
        return snapshots


class AdversarialReviewerAgent:
    """Challenges proposed strategies for overfitting, cost drag, drawdown, and sample-size flaws."""

    name = "AdversarialReviewerAgent"

    def review(
        self,
        dsl: StrategyDSL,
        backtest_result: dict[str, Any],
        wf_result: dict[str, Any],
    ) -> dict[str, Any]:
        metrics = backtest_result["metrics"]
        challenges: list[dict[str, str]] = []
        verdict = "PASS_WITH_CAUTIONS"

        total_trades = metrics["total_trades"]
        if total_trades < 10:
            verdict = "HIGH_RISK"
            challenges.append(
                {
                    "category": "Statistical Significance",
                    "severity": "HIGH",
                    "finding": f"Only {total_trades} trades triggered. Sample size is too small to validate edge.",
                }
            )

        if metrics["max_drawdown_pct"] > 15.0:
            verdict = "HIGH_RISK"
            challenges.append(
                {
                    "category": "Drawdown Risk",
                    "severity": "HIGH",
                    "finding": f"Max drawdown reached {metrics['max_drawdown_pct']}%, indicating vulnerability in adverse regimes.",
                }
            )

        gross_profit = sum(t["gross_pnl"] for t in backtest_result["trades"] if t["gross_pnl"] > 0)
        if gross_profit > 0 and (metrics["total_charges"] / gross_profit) > 0.25:
            challenges.append(
                {
                    "category": "Transaction Cost Drag",
                    "severity": "MEDIUM",
                    "finding": f"Indian statutory charges & brokerage (₹{metrics['total_charges']:,.2f}) consume >25% of gross winning trades.",
                }
            )

        if wf_result.get("available"):
            is_ret = wf_result["in_sample_metrics"]["total_return_pct"]
            oos_ret = wf_result["out_of_sample_metrics"]["total_return_pct"]
            if is_ret > 5.0 and oos_ret < 0.0:
                verdict = "HIGH_RISK"
                challenges.append(
                    {
                        "category": "Overfitting / Regime Decay",
                        "severity": "HIGH",
                        "finding": f"Strategy returned {is_ret}% in-sample but degraded to {oos_ret}% out-of-sample.",
                    }
                )
            elif oos_ret < is_ret * 0.5 and is_ret > 0:
                challenges.append(
                    {
                        "category": "Out-of-Sample Decay",
                        "severity": "MEDIUM",
                        "finding": f"Out-of-sample return ({oos_ret}%) dropped >50% vs in-sample ({is_ret}%).",
                    }
                )

        if len(dsl.universe) == 1:
            challenges.append(
                {
                    "category": "Concentration Risk",
                    "severity": "MEDIUM",
                    "finding": f"Single-instrument universe ({dsl.universe[0]}) exposes capital to idiosyncratic gap/news risk.",
                }
            )

        if not challenges:
            verdict = "RESILIENT"
            challenges.append(
                {
                    "category": "Baseline Checks",
                    "severity": "LOW",
                    "finding": "No major overfitting, cost-drag, or drawdown flags triggered on historical data. Still subject to live regime shifts.",
                }
            )

        return {"verdict": verdict, "challenges": challenges}


class PortfolioAnalystAgent:
    """Evaluates universe concentration and capital-allocation limits."""

    name = "PortfolioAnalystAgent"

    def analyze(self, dsl: StrategyDSL) -> dict[str, Any]:
        n = len(dsl.universe)
        max_single_weight = min(dsl.risk.max_position_pct, 100.0)
        return {
            "universe_size": n,
            "equal_weight_pct": round(100.0 / max(n, 1), 1),
            "max_position_cap_pct": max_single_weight,
            "concentration_warning": n < 3,
            "max_theoretical_exposure_pct": min(100.0, dsl.risk.max_open_positions * dsl.risk.max_position_pct),
        }


class ExplanationAgent:
    """Separates observed facts, assumptions, and hypotheses into an explainable summary."""

    name = "ExplanationAgent"

    def explain(
        self,
        dsl: StrategyDSL,
        backtest: dict[str, Any],
        adversarial: dict[str, Any],
    ) -> dict[str, Any]:
        m = backtest["metrics"]
        return {
            "facts": [
                f"Simulated {m['total_trades']} trades across {', '.join(dsl.universe)} with Indian statutory charges totaling ₹{m['total_charges']:,.2f}.",
                f"Net return: {m['total_return_pct']}% vs equal-weight benchmark {m['benchmark_return_pct']}% (Sharpe: {m['sharpe_ratio']}, Sortino: {m['sortino_ratio']}, Max DD: {m['max_drawdown_pct']}%).",
            ],
            "assumptions": [
                f"Next-bar open fills with {backtest['reproducibility']['execution_assumptions']['slippage_bps']} bps slippage.",
                f"Strict {dsl.risk.stop_loss_pct}% stop-loss and {dsl.risk.take_profit_pct}% take-profit.",
            ],
            "adversarial_verdict": adversarial["verdict"],
            "recommendation": "Review White-Box rules and Adversarial findings before deploying to Paper Trading. Historical results do not guarantee future returns.",
        }


class ArthaOrchestrator:
    """Coordinates specialized ARTHA agents end-to-end."""

    def __init__(self, data_service: MarketDataService) -> None:
        self.data_service = data_service
        self.technical = TechnicalAnalysisAgent()
        self.adversarial = AdversarialReviewerAgent()
        self.portfolio = PortfolioAnalystAgent()
        self.explainer = ExplanationAgent()

    async def run_research_pipeline(self, prompt: str) -> dict[str, Any]:
        compiled = await compile_strategy(prompt)
        dsl: StrategyDSL = compiled["dsl"]

        tech_snapshots = self.technical.analyze(dsl.universe, self.data_service)
        backtest = run_backtest(dsl, self.data_service)
        walk_forward = run_walk_forward_validation(dsl, self.data_service)
        adversarial = self.adversarial.review(dsl, backtest, walk_forward)
        portfolio_analysis = self.portfolio.analyze(dsl)
        explanation = self.explainer.explain(dsl, backtest, adversarial)

        return {
            "compiler": compiled["compiler"],
            "dsl": dsl.model_dump(),
            "audit": dsl.explain(),
            "technical_snapshots": tech_snapshots,
            "backtest": backtest,
            "walk_forward": walk_forward,
            "adversarial_review": adversarial,
            "portfolio_analysis": portfolio_analysis,
            "explanation": explanation,
        }
