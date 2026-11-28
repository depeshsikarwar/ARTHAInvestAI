"""White-Box Strategy DSL schema and human-readable audit explainer."""

from __future__ import annotations

from typing import Literal, Union
from pydantic import BaseModel, Field, field_validator


IndicatorName = Literal[
    "close",
    "open",
    "high",
    "low",
    "volume",
    "sma",
    "ema",
    "rsi",
    "macd",
    "macd_signal",
    "bb_upper",
    "bb_lower",
    "atr",
]

Operator = Literal["<", "<=", ">", ">=", "==", "crosses_above", "crosses_below", "between"]


class IndicatorSpec(BaseModel):
    """Represents a price field or technical indicator with an optional lookback period."""

    name: IndicatorName
    period: int | None = Field(default=None, ge=1, le=500)

    def label(self) -> str:
        if self.period is not None and self.name not in {"close", "open", "high", "low", "volume", "macd", "macd_signal"}:
            return f"{self.name.upper()}({self.period})"
        return self.name.upper()


class Condition(BaseModel):
    """A single deterministic comparison, crossover, or range condition."""

    left: IndicatorSpec
    operator: Operator
    right: Union[IndicatorSpec, float]
    right_upper: float | None = None

    def describe(self) -> str:
        if self.operator == "between":
            low_s = self.right.label() if isinstance(self.right, IndicatorSpec) else f"{self.right:g}"
            high_s = f"{self.right_upper:g}" if self.right_upper is not None else low_s
            return f"{self.left.label()} is between {low_s} and {high_s}"
        right_str = self.right.label() if isinstance(self.right, IndicatorSpec) else f"{self.right:g}"
        op_map = {
            "<": "is below",
            "<=": "is at or below",
            ">": "is above",
            ">=": "is at or above",
            "==": "equals",
            "crosses_above": "crosses above",
            "crosses_below": "crosses below",
        }
        return f"{self.left.label()} {op_map[self.operator]} {right_str}"

    def explain_beginner(self) -> str:
        """Beginner-friendly explanation of what this condition looks for."""
        base = f"Find companies where {self.describe()}."
        if self.left.name == "rsi" and self.operator in {"<", "<="}:
            return f"{base} This is commonly interpreted as an oversold condition, though it does not guarantee a price recovery."
        if self.left.name == "rsi" and self.operator in {">", ">="}:
            return f"{base} This often indicates strong upward momentum or an overbought reading."
        if self.operator in {"crosses_above", "crosses_below"}:
            return f"{base} Crossovers help spot shifts in trend direction."
        return base


class RiskConfig(BaseModel):
    """Position sizing and risk guardrails enforced by both backtester and paper engine."""

    initial_capital: float = Field(default=100_000.0, ge=1_000.0, le=100_000_000.0)
    risk_per_trade_pct: float = Field(default=1.0, ge=0.1, le=10.0)
    max_position_pct: float = Field(default=20.0, ge=1.0, le=100.0)
    stop_loss_pct: float = Field(default=3.0, ge=0.2, le=50.0)
    take_profit_pct: float = Field(default=8.0, ge=0.5, le=200.0)
    max_open_positions: int = Field(default=5, ge=1, le=50)
    max_daily_drawdown_pct: float = Field(default=3.0, ge=0.5, le=25.0)
    product_type: Literal["delivery", "intraday"] = "delivery"


class StrategyDSL(BaseModel):
    """Transparent, deterministic White-Box strategy definition."""

    name: str = Field(..., min_length=2, max_length=120)
    description: str = Field(default="", max_length=1000)
    universe: list[str] = Field(..., min_length=1, max_length=50)
    timeframe: Literal["1d", "1h", "15m", "5m"] = "1d"
    entry_logic: Literal["AND", "OR"] = "AND"
    entry_rules: list[Condition] = Field(..., min_length=1)
    exit_rules: list[Condition] = Field(default_factory=list)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    compliance_mode: Literal["white_box_paper_only"] = "white_box_paper_only"
    source_prompt: str = ""

    @field_validator("universe")
    @classmethod
    def normalize_symbols(cls, symbols: list[str]) -> list[str]:
        cleaned = []
        seen = set()
        for sym in symbols:
            s = sym.strip().upper().replace(".NS", "").replace(".BO", "")
            if s and s not in seen:
                seen.add(s)
                cleaned.append(s)
        if not cleaned:
            raise ValueError("Universe must contain at least one valid NSE symbol.")
        return cleaned

    def explain(self) -> dict[str, object]:
        """Return a structured White-Box audit summary for user review."""
        return {
            "compliance_mode": self.compliance_mode,
            "white_box_audit": {
                "universe": self.universe,
                "timeframe": self.timeframe,
                "entry_logic": f" {self.entry_logic} ".join(c.describe() for c in self.entry_rules),
                "exit_logic": (
                    " OR ".join(c.describe() for c in self.exit_rules)
                    if self.exit_rules
                    else "Stop-loss / Take-profit only"
                ),
                "risk_guardrails": (
                    f"Capital ₹{self.risk.initial_capital:,.0f} | "
                    f"Risk/trade {self.risk.risk_per_trade_pct}% | "
                    f"Max pos {self.risk.max_position_pct}% | "
                    f"SL {self.risk.stop_loss_pct}% / TP {self.risk.take_profit_pct}% | "
                    f"Max daily DD {self.risk.max_daily_drawdown_pct}% | "
                    f"Product: {self.risk.product_type}"
                ),
            },
        }
