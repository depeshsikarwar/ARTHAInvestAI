"""Independent, fail-closed deterministic Risk Guardian engine.

AI agents cannot override or bypass this module. Any missing data or validation
error results in an automatic REJECTED decision.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


class RiskLimits(BaseModel):
    """User-configured deterministic risk limits."""

    kill_switch_active: bool = False
    max_daily_loss_pct: float = Field(default=3.0, ge=0.1, le=50.0)
    max_position_pct: float = Field(default=20.0, ge=1.0, le=100.0)
    max_position_value_inr: float = Field(default=50_000.0, ge=500.0)
    max_portfolio_exposure_pct: float = Field(default=90.0, ge=5.0, le=100.0)
    require_stop_loss: bool = True
    min_stop_loss_pct: float = Field(default=0.2, ge=0.05, le=20.0)
    max_stop_loss_pct: float = Field(default=15.0, ge=0.5, le=50.0)
    max_open_positions: int = Field(default=5, ge=1, le=50)
    max_order_quantity: int = Field(default=1_000, ge=1, le=100_000)
    max_orders_per_day: int = Field(default=20, ge=1, le=500)
    allowed_symbols: list[str] = Field(default_factory=list)
    blocked_symbols: list[str] = Field(default_factory=list)


class TradeProposal(BaseModel):
    """A proposed order to be validated by the Risk Guardian."""

    symbol: str
    side: Literal["BUY", "SELL"]
    quantity: int
    price: float
    stop_loss_pct: float | None = None
    take_profit_pct: float | None = None
    source: str = "paper_manual"


class PortfolioState(BaseModel):
    """Current portfolio snapshot required for deterministic risk evaluation."""

    total_equity: float
    available_cash: float
    current_exposure_inr: float = 0.0
    daily_pnl_inr: float = 0.0
    open_positions_count: int = 0
    open_symbols: list[str] = Field(default_factory=list)
    orders_today: int = 0


class RiskDecision(BaseModel):
    """Structured audit output from the Risk Guardian."""

    approved: bool
    status: Literal["APPROVED", "REJECTED"]
    reasons: list[str]
    checked_at: str
    proposed_notional_inr: float


class RiskGuardian:
    """Stateless, fail-closed risk validator."""

    def evaluate(
        self,
        proposal: TradeProposal,
        portfolio: PortfolioState,
        limits: RiskLimits,
    ) -> RiskDecision:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            reasons: list[str] = []
            sym = proposal.symbol.strip().upper().replace(".NS", "")
            notional = float(proposal.quantity) * float(proposal.price)

            if limits.kill_switch_active:
                reasons.append("Emergency kill switch is ACTIVE. All orders are blocked.")

            if proposal.quantity <= 0 or proposal.price <= 0 or portfolio.total_equity <= 0:
                reasons.append("Invalid proposal or portfolio equity (fail-closed).")

            if not sym:
                reasons.append("Missing instrument symbol.")

            if limits.blocked_symbols and sym in {s.upper() for s in limits.blocked_symbols}:
                reasons.append(f"Instrument {sym} is on the restricted/blocked list.")

            if limits.allowed_symbols and sym not in {s.upper() for s in limits.allowed_symbols}:
                reasons.append(f"Instrument {sym} is not in the configured allowed-symbols list.")

            if proposal.quantity > limits.max_order_quantity:
                reasons.append(
                    f"Order quantity {proposal.quantity} exceeds max_order_quantity ({limits.max_order_quantity})."
                )

            if portfolio.orders_today >= limits.max_orders_per_day:
                reasons.append(
                    f"Daily order count ({portfolio.orders_today}) reached max_orders_per_day ({limits.max_orders_per_day})."
                )

            daily_loss_limit = portfolio.total_equity * (limits.max_daily_loss_pct / 100.0)
            if portfolio.daily_pnl_inr <= -daily_loss_limit and proposal.side == "BUY":
                reasons.append(
                    f"Daily loss ₹{abs(portfolio.daily_pnl_inr):,.2f} breaches max daily loss limit ₹{daily_loss_limit:,.2f}."
                )

            if proposal.side == "BUY":
                if limits.require_stop_loss:
                    if proposal.stop_loss_pct is None:
                        reasons.append("Stop-loss is required for BUY orders.")
                    elif not (limits.min_stop_loss_pct <= proposal.stop_loss_pct <= limits.max_stop_loss_pct):
                        reasons.append(
                            f"Stop-loss {proposal.stop_loss_pct}% outside allowed range "
                            f"[{limits.min_stop_loss_pct}%, {limits.max_stop_loss_pct}%]."
                        )

                if notional > limits.max_position_value_inr:
                    reasons.append(
                        f"Proposed capital ₹{notional:,.2f} exceeds max_position_value_inr ₹{limits.max_position_value_inr:,.2f}."
                    )

                max_pos_by_pct = portfolio.total_equity * (limits.max_position_pct / 100.0)
                if notional > max_pos_by_pct:
                    reasons.append(
                        f"Proposed capital ₹{notional:,.2f} exceeds {limits.max_position_pct}% of equity (₹{max_pos_by_pct:,.2f})."
                    )

                new_exposure = portfolio.current_exposure_inr + notional
                max_exposure = portfolio.total_equity * (limits.max_portfolio_exposure_pct / 100.0)
                if new_exposure > max_exposure:
                    reasons.append(
                        f"Resulting portfolio exposure ₹{new_exposure:,.2f} exceeds max {limits.max_portfolio_exposure_pct}% (₹{max_exposure:,.2f})."
                    )

                is_new_symbol = sym not in {s.upper() for s in portfolio.open_symbols}
                if is_new_symbol and portfolio.open_positions_count >= limits.max_open_positions:
                    reasons.append(
                        f"Open positions ({portfolio.open_positions_count}) already at max_open_positions ({limits.max_open_positions})."
                    )

                if notional > portfolio.available_cash:
                    reasons.append(
                        f"Insufficient available cash: need ₹{notional:,.2f}, have ₹{portfolio.available_cash:,.2f}."
                    )

            approved = len(reasons) == 0
            return RiskDecision(
                approved=approved,
                status="APPROVED" if approved else "REJECTED",
                reasons=reasons if reasons else ["All deterministic risk checks passed."],
                checked_at=now,
                proposed_notional_inr=round(notional, 2),
            )
        except Exception as exc:
            # Fail-closed guarantee
            return RiskDecision(
                approved=False,
                status="REJECTED",
                reasons=[f"Risk Guardian internal validation failure (fail-closed): {exc}"],
                checked_at=now,
                proposed_notional_inr=0.0,
            )
