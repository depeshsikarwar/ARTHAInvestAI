"""AI Budget Manager & Risk Manager integration."""

from __future__ import annotations

from typing import Any

from tradingai.risk_engine import PortfolioState, RiskGuardian, RiskLimits, TradeProposal


def calculate_budget_plan(
    capital: float,
    risk_per_trade_pct: float,
    max_daily_loss_pct: float,
    market: str,
    symbol: str,
    entry_price: float,
    stop_loss_price: float,
    target_price: float | None = None,
    limits: RiskLimits | None = None,
) -> dict[str, Any]:
    """Deterministically compute position quantity, capital required, max loss, R:R, and RiskGuardian check."""
    if capital <= 0 or entry_price <= 0 or stop_loss_price <= 0:
        raise ValueError("Capital, entry price, and stop-loss price must be positive.")
    if stop_loss_price >= entry_price:
        raise ValueError("For a long trade, stop-loss price must be below entry price.")

    risk_per_share = entry_price - stop_loss_price
    risk_budget = capital * (risk_per_trade_pct / 100.0)
    daily_loss_cap = capital * (max_daily_loss_pct / 100.0)

    qty_by_risk = int(risk_budget / risk_per_share)
    # Also cap by max_position_pct from RiskLimits (default 20%)
    eff_limits = limits or RiskLimits(max_daily_loss_pct=max_daily_loss_pct)
    max_notional = min(capital * (eff_limits.max_position_pct / 100.0), eff_limits.max_position_value_inr)
    qty_by_cap = int(max_notional / entry_price)
    quantity = max(0, min(qty_by_risk, qty_by_cap))

    capital_required = round(quantity * entry_price, 2)
    max_estimated_loss = round(quantity * risk_per_share, 2)
    eff_target = target_price if (target_price and target_price > entry_price) else round(entry_price + 2.0 * risk_per_share, 2)
    reward_per_share = eff_target - entry_price
    rr_ratio = round(reward_per_share / risk_per_share, 2)
    sl_pct = round((risk_per_share / entry_price) * 100.0, 2)

    guardian = RiskGuardian()
    decision = guardian.evaluate(
        proposal=TradeProposal(
            symbol=symbol.strip().upper(),
            side="BUY",
            quantity=max(quantity, 1),
            price=entry_price,
            stop_loss_pct=sl_pct,
        ),
        portfolio=PortfolioState(total_equity=capital, available_cash=capital),
        limits=eff_limits,
    )

    return {
        "market": market,
        "symbol": symbol.strip().upper(),
        "currency": "USD" if market.upper() in {"NYSE", "NASDAQ", "US"} else "INR",
        "account_capital": round(capital, 2),
        "risk_per_trade_pct": risk_per_trade_pct,
        "max_daily_loss_inr": round(daily_loss_cap, 2),
        "entry_price": round(entry_price, 2),
        "stop_loss_price": round(stop_loss_price, 2),
        "stop_loss_pct": sl_pct,
        "target_price": round(eff_target, 2),
        "quantity": quantity,
        "capital_required": capital_required,
        "exposure_pct": round((capital_required / capital) * 100.0, 2),
        "max_estimated_loss": max_estimated_loss,
        "risk_reward_ratio": rr_ratio,
        "risk_guardian_decision": decision.model_dump(),
    }
