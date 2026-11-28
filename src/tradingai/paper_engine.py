"""Paper trading portfolio and virtual fill engine (zero live broker orders)."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Any, Literal

from tradingai.costs import compute_trade_costs
from tradingai.data import MarketDataService


@dataclass
class PaperOrder:
    order_id: str
    timestamp: str
    symbol: str
    side: Literal["BUY", "SELL"]
    quantity: int
    fill_price: float
    charges: float
    product_type: Literal["delivery", "intraday"]
    stop_loss: float | None = None
    take_profit: float | None = None
    status: str = "FILLED_PAPER"


class PaperTradingEngine:
    """In-memory paper trading portfolio with realistic Indian costs and SL/TP monitoring."""

    def __init__(self, initial_capital: float = 100_000.0, data_service: MarketDataService | None = None) -> None:
        self.initial_capital = float(initial_capital)
        self.cash = float(initial_capital)
        self.positions: dict[str, dict[str, Any]] = {}
        self.orders: list[PaperOrder] = []
        self.data_service = data_service or MarketDataService(allow_network=False)
        self._order_seq = 0

    def _latest_price(self, symbol: str) -> float:
        df = self.data_service.get_ohlcv(symbol)
        if df.empty:
            raise ValueError(f"No price data available for {symbol}")
        return float(df["close"].iloc[-1])

    def place_order(
        self,
        symbol: str,
        side: Literal["BUY", "SELL"],
        quantity: int,
        price: float | None = None,
        stop_loss_pct: float = 3.0,
        take_profit_pct: float = 8.0,
        product_type: Literal["delivery", "intraday"] = "delivery",
    ) -> dict[str, Any]:
        sym = symbol.strip().upper().replace(".NS", "")
        if quantity <= 0:
            raise ValueError("Quantity must be positive.")

        fill_px = float(price) if price and price > 0 else self._latest_price(sym)
        costs = compute_trade_costs(side, quantity, fill_px, product_type)

        if side == "BUY":
            required = quantity * fill_px + costs.total
            if required > self.cash:
                raise ValueError(f"Insufficient paper cash: need ₹{required:,.2f}, have ₹{self.cash:,.2f}")
            self.cash -= required

            if sym in self.positions:
                pos = self.positions[sym]
                total_qty = pos["quantity"] + quantity
                avg_px = (pos["avg_price"] * pos["quantity"] + fill_px * quantity) / total_qty
                pos["quantity"] = total_qty
                pos["avg_price"] = round(avg_px, 2)
                pos["last_price"] = fill_px
            else:
                self.positions[sym] = {
                    "symbol": sym,
                    "quantity": quantity,
                    "avg_price": round(fill_px, 2),
                    "last_price": fill_px,
                    "stop_loss": round(fill_px * (1.0 - stop_loss_pct / 100.0), 2),
                    "take_profit": round(fill_px * (1.0 + take_profit_pct / 100.0), 2),
                    "product_type": product_type,
                }
        else:
            if sym not in self.positions or self.positions[sym]["quantity"] < quantity:
                held = self.positions.get(sym, {}).get("quantity", 0)
                raise ValueError(f"Insufficient paper holdings in {sym}: held {held}, trying to sell {quantity}")

            proceeds = quantity * fill_px - costs.total
            self.cash += proceeds
            self.positions[sym]["quantity"] -= quantity
            self.positions[sym]["last_price"] = fill_px
            if self.positions[sym]["quantity"] == 0:
                del self.positions[sym]

        self._order_seq += 1
        order = PaperOrder(
            order_id=f"PAPER-{self._order_seq:04d}",
            timestamp=datetime.now().isoformat(timespec="seconds"),
            symbol=sym,
            side=side,
            quantity=quantity,
            fill_price=round(fill_px, 2),
            charges=costs.total,
            product_type=product_type,
            stop_loss=self.positions.get(sym, {}).get("stop_loss"),
            take_profit=self.positions.get(sym, {}).get("take_profit"),
        )
        self.orders.append(order)
        return asdict(order)

    def reset(self, initial_capital: float = 100_000.0) -> dict[str, Any]:
        self.initial_capital = float(initial_capital)
        self.cash = float(initial_capital)
        self.positions.clear()
        self.orders.clear()
        self._order_seq = 0
        return self.portfolio_summary()

    def portfolio_summary(self) -> dict[str, Any]:
        holdings_value = 0.0
        pos_list = []
        for sym, pos in self.positions.items():
            last_px = pos["last_price"]
            mkt_val = pos["quantity"] * last_px
            unrealized = (last_px - pos["avg_price"]) * pos["quantity"]
            holdings_value += mkt_val
            pos_list.append(
                {
                    **pos,
                    "market_value": round(mkt_val, 2),
                    "unrealized_pnl": round(unrealized, 2),
                }
            )

        total_equity = self.cash + holdings_value
        return {
            "mode": "PAPER_TRADING_ONLY",
            "initial_capital": round(self.initial_capital, 2),
            "cash": round(self.cash, 2),
            "holdings_value": round(holdings_value, 2),
            "total_equity": round(total_equity, 2),
            "total_pnl": round(total_equity - self.initial_capital, 2),
            "positions": pos_list,
            "orders": [asdict(o) for o in reversed(self.orders[-50:])],
        }
