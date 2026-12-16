"""ARTHA AI Trading Intelligence modular services.

Workflow inspired by day-trader-skill (MIT License, Jake Schincariol):
scanner -> news -> entry_planner -> exit_planner -> time_machine -> budget_manager -> risk_manager -> alerts.
"""

from tradingai.intelligence.budget_risk import calculate_budget_plan
from tradingai.intelligence.global_analyst import ask_global_analyst
from tradingai.intelligence.indian_market import get_indian_market_pulse
from tradingai.intelligence.news_alerts import evaluate_alerts, get_news_intelligence
from tradingai.intelligence.planners import build_entry_plan, build_exit_plan
from tradingai.intelligence.scanner import GLOBAL_UNIVERSES, run_ai_scanner
from tradingai.intelligence.time_machine import run_time_machine

__all__ = [
    "GLOBAL_UNIVERSES",
    "ask_global_analyst",
    "build_entry_plan",
    "build_exit_plan",
    "calculate_budget_plan",
    "evaluate_alerts",
    "get_indian_market_pulse",
    "get_news_intelligence",
    "run_ai_scanner",
    "run_time_machine",
]
