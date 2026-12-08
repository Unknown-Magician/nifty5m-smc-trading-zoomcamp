import unittest

from scripts.broker_mock import MockBrokerClient, OrderStatus, TransactionType


class MockBrokerClientTests(unittest.TestCase):
    def test_buys_aggregate_position_and_sell_reduces_it(self):
        broker = MockBrokerClient(initial_balance=10_000.0)
        broker.place_order("INFY", TransactionType.BUY, 1, 100.0)
        broker.place_order("INFY", TransactionType.BUY, 3, 120.0)

        position = broker.get_positions()["INFY"]
        self.assertEqual(position["quantity"], 4)
        self.assertAlmostEqual(position["entry_price"], 115.0)
        self.assertAlmostEqual(broker.get_margins()["utilized_margin"], 460.0)
        self.assertAlmostEqual(broker.get_margins()["total_portfolio_value"], 9_999.862)

        sale = broker.place_order("INFY", TransactionType.SELL, 2, 130.0)

        self.assertEqual(sale.status, OrderStatus.FILLED)
        self.assertEqual(broker.get_positions()["INFY"]["quantity"], 2)
        self.assertEqual(len(broker.orders), 3)

    def test_rejects_sell_without_position_or_above_position_size(self):
        broker = MockBrokerClient(initial_balance=1_000.0)
        missing_position_sale = broker.place_order("INFY", TransactionType.SELL, 1, 100.0)
        self.assertEqual(missing_position_sale.status, OrderStatus.REJECTED)
        self.assertEqual(broker.balance, 1_000.0)

        broker.place_order("INFY", TransactionType.BUY, 1, 100.0)
        balance_after_buy = broker.balance
        oversized_sale = broker.place_order("INFY", TransactionType.SELL, 2, 100.0)

        self.assertEqual(oversized_sale.status, OrderStatus.REJECTED)
        self.assertEqual(broker.balance, balance_after_buy)
        self.assertEqual(broker.get_positions()["INFY"]["quantity"], 1)


if __name__ == "__main__":
    unittest.main()
