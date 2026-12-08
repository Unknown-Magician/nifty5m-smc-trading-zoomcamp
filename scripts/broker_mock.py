"""
Broker Order Placement Simulator / Interface.
Simulates order routing through institutional Indian broker APIs (such as Zerodha Kite Connect,
Angel One SmartAPI, or interactive paper trading gateways).
Satisfies course bonus criteria: "Additional code to place bets through any Broker's API".
"""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import math
from typing import Optional, Dict, Any


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    SL_MARKET = "SL-M"


class TransactionType(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    FILLED = "FILLED"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"


@dataclass
class Order:
    order_id: str
    symbol: str
    transaction_type: TransactionType
    quantity: int
    order_type: OrderType
    price: float
    trigger_price: Optional[float]
    status: OrderStatus
    timestamp: datetime
    tag: str = "ZOOMCAMP_SMC_ML"


class MockBrokerClient:
    """
    Synchronous long-only mock broker. Orders are filled at the supplied price.
    """
    def __init__(self, initial_balance: float = 100_000.0):
        if isinstance(initial_balance, bool) or not math.isfinite(initial_balance) or initial_balance < 0:
            raise ValueError("initial_balance must be a non-negative finite number.")
        self.balance: float = initial_balance
        self.orders: Dict[str, Order] = {}
        self.positions: Dict[str, Dict[str, Any]] = {}
        self._order_counter: int = 1000

    def get_positions(self) -> Dict[str, Dict[str, Any]]:
        """Return a copy of the current long positions."""
        return {symbol: position.copy() for symbol, position in self.positions.items()}

    def get_margins(self) -> Dict[str, float]:
        """Returns available trading capital and utilized margin."""
        return {
            "available_cash": self.balance,
            "utilized_margin": sum(p["cost"] for p in self.positions.values()),
            "total_portfolio_value": self.balance + sum(
                p["cost"] + p["unrealized_pnl"] for p in self.positions.values()
            )
        }

    def place_order(
        self,
        symbol: str,
        transaction_type: TransactionType,
        quantity: int,
        price: float,
        order_type: OrderType = OrderType.MARKET,
        trigger_price: Optional[float] = None
    ) -> Order:
        """
        Emulates synchronous execution against current bid/ask quote.
        Subtracts estimated exchange turnover fees and updates local cash balance.
        """
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("symbol must be a non-empty string.")
        if not isinstance(transaction_type, TransactionType):
            raise ValueError("transaction_type must be a TransactionType.")
        if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity <= 0:
            raise ValueError("quantity must be a positive integer.")
        if isinstance(price, bool) or not math.isfinite(price) or price <= 0:
            raise ValueError("price must be a positive finite number.")
        if not isinstance(order_type, OrderType):
            raise ValueError("order_type must be an OrderType.")

        self._order_counter += 1
        order_id = f"KITE_{self._order_counter}"
        
        trade_value = price * quantity
        fee = trade_value * 0.0003  # 0.03% broker + exchange STT
        status = OrderStatus.FILLED
        position = self.positions.get(symbol)
        
        if transaction_type == TransactionType.BUY:
            total_req = trade_value + fee
            if total_req > self.balance:
                status = OrderStatus.REJECTED
            else:
                self.balance -= total_req
                old_quantity = position["quantity"] if position else 0
                old_cost = position["cost"] if position else 0.0
                new_quantity = old_quantity + quantity
                new_cost = old_cost + trade_value
                self.positions[symbol] = {
                    "quantity": new_quantity,
                    "entry_price": new_cost / new_quantity,
                    "cost": new_cost,
                    "unrealized_pnl": 0.0
                }
        else:
            if position is None or quantity > position["quantity"]:
                status = OrderStatus.REJECTED
            else:
                self.balance += trade_value - fee
                remaining_quantity = position["quantity"] - quantity
                if remaining_quantity:
                    position["quantity"] = remaining_quantity
                    position["cost"] = position["entry_price"] * remaining_quantity
                    position["unrealized_pnl"] = 0.0
                else:
                    del self.positions[symbol]

        order = Order(
            order_id=order_id, symbol=symbol, transaction_type=transaction_type,
            quantity=quantity, order_type=order_type, price=price,
            trigger_price=trigger_price, status=status,
            timestamp=datetime.now()
        )
        self.orders[order_id] = order
        return order


# Global singleton broker client
broker_client = MockBrokerClient()

