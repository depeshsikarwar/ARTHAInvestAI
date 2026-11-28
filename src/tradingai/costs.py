"""Indian NSE equity transaction cost & statutory charge model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class CostBreakdown:
    """Detailed breakdown of Indian equity statutory charges and brokerage."""

    brokerage: float
    stt: float
    exchange_txn: float
    sebi_fee: float
    stamp_duty: float
    gst: float

    @property
    def total(self) -> float:
        return round(
            self.brokerage + self.stt + self.exchange_txn + self.sebi_fee + self.stamp_duty + self.gst,
            2,
        )


def compute_trade_costs(
    side: Literal["BUY", "SELL"],
    quantity: int,
    price: float,
    product_type: Literal["delivery", "intraday"] = "delivery",
) -> CostBreakdown:
    """Compute realistic NSE equity charges for a single fill.

    Uses standard discount-broker (Zerodha/Upstox) fee structure:
    - Delivery: ₹0 brokerage, 0.1% STT (buy & sell), 0.015% stamp duty (buy)
    - Intraday: min(₹20, 0.03%) brokerage, 0.025% STT (sell), 0.003% stamp duty (buy)
    - Common: 0.00297% NSE txn charge, 0.0001% SEBI fee, 18% GST on (brokerage + txn + SEBI)
    """
    turnover = float(quantity) * float(price)
    if turnover <= 0:
        return CostBreakdown(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    if product_type == "delivery":
        brokerage = 0.0
        stt = round(turnover * 0.001)  # STT is rounded to nearest rupee on exchanges
        stamp_duty = round(turnover * 0.00015) if side == "BUY" else 0.0
    else:
        brokerage = min(20.0, turnover * 0.0003)
        stt = round(turnover * 0.00025) if side == "SELL" else 0.0
        stamp_duty = round(turnover * 0.00003) if side == "BUY" else 0.0

    exchange_txn = turnover * 0.0000297
    sebi_fee = turnover * 0.000001
    gst = 0.18 * (brokerage + exchange_txn + sebi_fee)

    return CostBreakdown(
        brokerage=round(brokerage, 2),
        stt=float(stt),
        exchange_txn=round(exchange_txn, 2),
        sebi_fee=round(sebi_fee, 4),
        stamp_duty=float(stamp_duty),
        gst=round(gst, 2),
    )
