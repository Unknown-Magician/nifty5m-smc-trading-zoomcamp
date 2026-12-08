import unittest

import pandas as pd

from scripts.config import config
from scripts.simulate import run_exact_compounding_simulation


class ExactSimulationTests(unittest.TestCase):
    @staticmethod
    def make_data(prices):
        return pd.DataFrame({
            "date": pd.date_range("2026-12-01 10:00", periods=len(prices), freq="5min"),
            "open": prices,
            "high": [price + 0.01 for price in prices],
            "low": [price - 0.01 for price in prices],
            "close": prices,
            "market_structure_trend": [0] * len(prices),
            "in_demand_zone": [0] * len(prices),
            "liquidity_sweep_pdl": [0] * len(prices),
            "bullish_fvg_active": [0] * len(prices),
        })

    def run_one_trade(self, prices):
        return run_exact_compounding_simulation(
            self.make_data(prices),
            [0.9] + [0.0] * (len(prices) - 1),
            threshold=0.8,
            use_smc_filter=False,
            use_conviction_sizing=False,
            stop_loss_pct=0.5,
            take_profit_pct=0.5,
            initial_capital=100_000.0,
            max_concurrent=1,
        )

    def test_round_trip_fee_is_charged_once_and_split_between_entry_and_exit(self):
        simulated, trades, metrics = self.run_one_trade([100.0] * 5)
        allocated = 25_000.0
        expected_fee = allocated * config.brokerage_fee_pct

        self.assertEqual(len(trades), 1)
        self.assertAlmostEqual(trades[0]["net_pnl"], -expected_fee)
        self.assertAlmostEqual(metrics["final_capital"], 100_000.0 - expected_fee)
        self.assertAlmostEqual(simulated.loc[1, "portfolio_equity"], 100_000.0 - expected_fee / 2)

    def test_equity_curve_marks_open_positions_to_market(self):
        simulated, _, _ = self.run_one_trade([100.0, 100.1, 100.2, 100.3, 100.3])

        self.assertGreater(simulated.loc[1, "portfolio_equity"], simulated.loc[0, "portfolio_equity"])

    def test_does_not_open_trade_without_enough_bars_to_exit(self):
        prices = [100.0] * 5
        data = self.make_data(prices)
        probabilities = [0.0, 0.0, 0.0, 0.0, 0.9]

        _, trades, metrics = run_exact_compounding_simulation(
            data,
            probabilities,
            threshold=0.8,
            use_smc_filter=False,
            use_conviction_sizing=False,
            stop_loss_pct=0.5,
            take_profit_pct=0.5,
            initial_capital=100_000.0,
            max_concurrent=1,
        )

        self.assertEqual(trades, [])
        self.assertEqual(metrics["final_capital"], 100_000.0)

    def test_does_not_open_trade_when_holding_horizon_crosses_sessions(self):
        data = self.make_data([100.0] * 5)
        data["date"] = pd.to_datetime([
            "2026-12-08 15:00",
            "2026-12-08 15:05",
            "2026-12-09 09:15",
            "2026-12-09 09:20",
            "2026-12-09 09:25",
        ])

        _, trades, metrics = run_exact_compounding_simulation(
            data,
            [0.9, 0.0, 0.0, 0.0, 0.0],
            threshold=0.8,
            use_smc_filter=False,
            use_conviction_sizing=False,
            stop_loss_pct=0.5,
            take_profit_pct=0.5,
            initial_capital=100_000.0,
            max_concurrent=1,
        )

        self.assertEqual(trades, [])
        self.assertEqual(metrics["final_capital"], 100_000.0)

    def test_active_bullish_fvg_qualifies_as_smc_confluence(self):
        data = self.make_data([100.0] * 5)
        data["bullish_fvg_active"] = [1, 0, 0, 0, 0]

        _, trades, _ = run_exact_compounding_simulation(
            data,
            [0.9, 0.0, 0.0, 0.0, 0.0],
            threshold=0.8,
            use_smc_filter=True,
            use_conviction_sizing=False,
            stop_loss_pct=0.5,
            take_profit_pct=0.5,
            initial_capital=100_000.0,
            max_concurrent=1,
        )

        self.assertEqual(len(trades), 1)


if __name__ == "__main__":
    unittest.main()
