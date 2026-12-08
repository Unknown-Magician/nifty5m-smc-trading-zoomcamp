import os
import unittest
from unittest.mock import Mock, patch

from scripts.broker_zerodha import ZerodhaKiteBroker


class ZerodhaKiteBrokerTests(unittest.TestCase):
    def test_dry_run_is_default_and_does_not_call_broker(self):
        kite = Mock()
        broker = ZerodhaKiteBroker(kite_client=kite)

        result = broker.place_order(
            tradingsymbol="INFY",
            exchange="NSE",
            transaction_type="buy",
            quantity=1,
            product="CNC",
        )

        self.assertTrue(result.dry_run)
        self.assertIsNone(result.order_id)
        self.assertEqual(result.request["transaction_type"], "BUY")
        kite.place_order.assert_not_called()

    def test_live_submission_requires_environment_opt_in_and_explicit_flag(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                ZerodhaKiteBroker(
                    api_key="key",
                    access_token="token",
                    live_orders=True,
                    kite_client=Mock(),
                )

    def test_live_order_uses_kite_client_after_both_opt_ins(self):
        kite = Mock()
        kite.place_order.return_value = "order-123"
        with patch.dict(os.environ, {"ZERODHA_ENABLE_LIVE_ORDERS": "true"}):
            broker = ZerodhaKiteBroker(
                api_key="key",
                access_token="token",
                live_orders=True,
                kite_client=kite,
            )

        result = broker.place_order(
            tradingsymbol="INFY",
            exchange="NSE",
            transaction_type="BUY",
            quantity=1,
            product="CNC",
        )

        self.assertFalse(result.dry_run)
        self.assertEqual(result.order_id, "order-123")
        kite.set_access_token.assert_called_once_with("token")
        kite.place_order.assert_called_once_with(**result.request)

    def test_read_only_connection_check_does_not_require_live_order_opt_in(self):
        kite = Mock()
        kite.profile.return_value = {"user_id": "test-user"}
        broker = ZerodhaKiteBroker(
            api_key="key",
            access_token="token",
            kite_client=kite,
        )

        self.assertTrue(broker.verify_connection())
        kite.set_access_token.assert_called_once_with("token")
        kite.profile.assert_called_once_with()
        kite.place_order.assert_not_called()

    def test_read_only_connection_check_requires_authenticated_client(self):
        with self.assertRaises(RuntimeError):
            ZerodhaKiteBroker().verify_connection()

    def test_invalid_quantity_and_missing_limit_price_are_rejected(self):
        broker = ZerodhaKiteBroker()
        arguments = {
            "tradingsymbol": "INFY",
            "exchange": "NSE",
            "transaction_type": "BUY",
            "quantity": 1,
            "product": "CNC",
        }

        with self.assertRaises(ValueError):
            broker.place_order(**{**arguments, "quantity": 0})
        with self.assertRaises(ValueError):
            broker.place_order(**{**arguments, "order_type": "LIMIT"})


if __name__ == "__main__":
    unittest.main()
