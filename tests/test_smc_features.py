import unittest

import pandas as pd

from scripts.smc_features import (
    compute_liquidity_and_session_levels,
    compute_market_structure,
)


class SMCFeatureTests(unittest.TestCase):
    def test_opening_range_features_do_not_use_later_bars(self):
        times = pd.date_range("2026-12-01 09:15", periods=6, freq="5min")
        data = pd.DataFrame({
            "date": times,
            "Date": times.date,
            "open": [100.0] * 6,
            "high": [101.0, 102.0, 103.0, 104.0, 105.0, 106.0],
            "low": [99.0, 98.0, 97.0, 96.0, 95.0, 94.0],
            "close": [100.0] * 6,
        })

        original = compute_liquidity_and_session_levels(data)
        changed = data.copy()
        changed.loc[5, ["high", "low"]] = [1000.0, 1.0]
        after_future_change = compute_liquidity_and_session_levels(changed)

        pd.testing.assert_frame_equal(
            original.loc[:4, ["or_high_dist", "or_low_dist", "in_opening_range"]],
            after_future_change.loc[:4, ["or_high_dist", "or_low_dist", "in_opening_range"]],
        )
        self.assertAlmostEqual(original.loc[0, "or_high_dist"], 0.01)

    def test_confirmed_swing_uses_original_pivot_price(self):
        data = pd.DataFrame({
            "high": [1.0, 3.0, 2.0, 2.6, 2.7],
            "low": [0.5, 0.6, 0.7, 0.8, 0.9],
            "close": [0.8, 1.5, 1.8, 2.5, 2.6],
        })

        structure = compute_market_structure(data, swing_window=1)

        self.assertEqual(structure.loc[3, "market_structure_trend"], 0)

    def test_confirmed_swing_low_uses_original_pivot_price(self):
        data = pd.DataFrame({
            "high": [6.0, 5.0, 5.0, 4.0, 4.0],
            "low": [5.0, 2.0, 4.0, 3.5, 3.0],
            "close": [5.5, 3.0, 4.5, 3.5, 3.2],
        })

        structure = compute_market_structure(data, swing_window=1)

        self.assertEqual(structure.loc[3, "market_structure_trend"], 0)


if __name__ == "__main__":
    unittest.main()
