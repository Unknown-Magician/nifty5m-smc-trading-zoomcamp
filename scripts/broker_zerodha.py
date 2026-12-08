"""Optional Zerodha Kite Connect order adapter.

Orders are dry-run by default. Live submission requires both an explicit
constructor opt-in and ZERODHA_ENABLE_LIVE_ORDERS=true.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any


_EXCHANGES = {"NSE", "BSE", "NFO", "CDS", "MCX", "BFO", "BCD"}
_TRANSACTION_TYPES = {"BUY", "SELL"}
_ORDER_TYPES = {"MARKET", "LIMIT", "SL", "SL-M"}
_PRODUCTS = {"MIS", "CNC", "NRML"}
_VALIDITIES = {"DAY", "IOC"}


@dataclass(frozen=True)
class OrderSubmission:
    """Receipt for a simulated or submitted broker order."""

    order_id: str | None
    dry_run: bool
    request: dict[str, Any]


class ZerodhaKiteBroker:
    """Small Kite Connect adapter with explicit live-order safeguards."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        access_token: str | None = None,
        live_orders: bool = False,
        kite_client: Any | None = None,
    ) -> None:
        self._live_orders = live_orders
        self._kite = kite_client
        resolved_api_key = api_key or os.getenv("KITE_API_KEY")
        resolved_access_token = access_token or os.getenv("KITE_ACCESS_TOKEN")

        if live_orders and os.getenv("ZERODHA_ENABLE_LIVE_ORDERS", "").lower() not in {"1", "true", "yes"}:
            raise RuntimeError(
                "Live orders are disabled. Set ZERODHA_ENABLE_LIVE_ORDERS=true "
                "and pass live_orders=True to enable them."
            )

        if live_orders and (not resolved_api_key or not resolved_access_token):
            raise ValueError("KITE_API_KEY and KITE_ACCESS_TOKEN are required for live orders.")

        if self._kite is None and resolved_api_key and resolved_access_token:
            self._kite = self._new_kite_client(resolved_api_key)
        if self._kite is not None and resolved_access_token:
            self._kite.set_access_token(resolved_access_token)

    @staticmethod
    def _new_kite_client(api_key: str) -> Any:
        try:
            from kiteconnect import KiteConnect
        except ImportError as exc:
            raise RuntimeError(
                "Kite Connect SDK is missing. Install project requirements first."
            ) from exc
        return KiteConnect(api_key=api_key)

    @classmethod
    def login_url(cls, api_key: str | None = None) -> str:
        """Return the Kite login URL without printing or persisting credentials."""
        resolved_api_key = api_key or os.getenv("KITE_API_KEY")
        if not resolved_api_key:
            raise ValueError("Set KITE_API_KEY or pass api_key.")
        return cls._new_kite_client(resolved_api_key).login_url()

    @classmethod
    def generate_access_token(
        cls,
        request_token: str,
        *,
        api_key: str | None = None,
        api_secret: str | None = None,
    ) -> str:
        """Exchange a Kite request token for an access token; never logs it."""
        resolved_api_key = api_key or os.getenv("KITE_API_KEY")
        resolved_api_secret = api_secret or os.getenv("KITE_API_SECRET")
        if not resolved_api_key or not resolved_api_secret:
            raise ValueError("KITE_API_KEY and KITE_API_SECRET are required to exchange a request token.")
        if not request_token:
            raise ValueError("request_token must not be empty.")

        kite = cls._new_kite_client(resolved_api_key)
        session = kite.generate_session(request_token, api_secret=resolved_api_secret)
        return session["access_token"]

    def verify_connection(self) -> bool:
        """Check the authenticated Kite session using a read-only profile request."""
        if self._kite is None:
            raise RuntimeError(
                "Kite credentials are not configured. Set KITE_API_KEY and KITE_ACCESS_TOKEN."
            )
        profile = self._kite.profile()
        if not profile.get("user_id"):
            raise RuntimeError("Kite returned a profile without a user ID.")
        return True

    @staticmethod
    def _positive_number(name: str, value: float | None) -> float:
        if value is None or isinstance(value, bool):
            raise ValueError(f"{name} must be a positive number.")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a positive number.") from exc
        if not math.isfinite(number) or number <= 0:
            raise ValueError(f"{name} must be a positive finite number.")
        return number

    def place_order(
        self,
        *,
        tradingsymbol: str,
        exchange: str,
        transaction_type: str,
        quantity: int,
        product: str,
        order_type: str = "MARKET",
        price: float | None = None,
        trigger_price: float | None = None,
        validity: str = "DAY",
        tag: str = "SMC_ML",
    ) -> OrderSubmission:
        """Validate and simulate an order, or submit it when explicitly enabled.

        A returned order ID means Kite accepted the submission request; it does
        not mean the order was filled.
        """
        if not isinstance(tradingsymbol, str) or not tradingsymbol.strip():
            raise ValueError("tradingsymbol must be a non-empty string.")
        if not isinstance(quantity, int) or isinstance(quantity, bool) or quantity <= 0:
            raise ValueError("quantity must be a positive integer.")

        exchange = exchange.upper()
        transaction_type = transaction_type.upper()
        product = product.upper()
        order_type = order_type.upper()
        validity = validity.upper()

        if exchange not in _EXCHANGES:
            raise ValueError(f"Unsupported exchange: {exchange}.")
        if transaction_type not in _TRANSACTION_TYPES:
            raise ValueError(f"transaction_type must be BUY or SELL, got {transaction_type}.")
        if product not in _PRODUCTS:
            raise ValueError(f"Unsupported product: {product}.")
        if order_type not in _ORDER_TYPES:
            raise ValueError(f"Unsupported order_type: {order_type}.")
        if validity not in _VALIDITIES:
            raise ValueError(f"Unsupported validity: {validity}.")
        if not isinstance(tag, str) or len(tag) > 20:
            raise ValueError("tag must be at most 20 characters.")

        request: dict[str, Any] = {
            "variety": "regular",
            "tradingsymbol": tradingsymbol,
            "exchange": exchange,
            "transaction_type": transaction_type,
            "quantity": quantity,
            "product": product,
            "order_type": order_type,
            "validity": validity,
            "tag": tag,
        }

        if order_type in {"LIMIT", "SL"}:
            request["price"] = self._positive_number("price", price)
        elif price is not None:
            raise ValueError(f"{order_type} orders do not accept price.")

        if order_type in {"SL", "SL-M"}:
            request["trigger_price"] = self._positive_number("trigger_price", trigger_price)
        elif trigger_price is not None:
            raise ValueError(f"{order_type} orders do not accept trigger_price.")

        if not self._live_orders:
            return OrderSubmission(order_id=None, dry_run=True, request=request)

        if self._kite is None:
            raise RuntimeError("Kite client was not initialized for live orders.")
        order_id = self._kite.place_order(**request)
        return OrderSubmission(order_id=str(order_id), dry_run=False, request=request)
