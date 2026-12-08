import unittest

import pandas as pd

from scripts.config import config
from scripts.smc_features import has_bullish_smc_confluence
from scripts.transform import add_forward_targets, split_train_val_test


class TemporalSplitTests(unittest.TestCase):
    def test_bullish_fvg_counts_as_smc_confluence(self):
        self.assertTrue(has_bullish_smc_confluence(pd.Series({
            "market_structure_trend": 0,
            "in_demand_zone": 0,
            "liquidity_sweep_pdl": 0,
            "bullish_fvg_active": 1,
        })))
        self.assertFalse(has_bullish_smc_confluence(pd.Series({
            "market_structure_trend": 0,
            "in_demand_zone": 0,
            "liquidity_sweep_pdl": 0,
            "bullish_fvg_active": 0,
        })))

    def test_forward_targets_stop_at_session_boundary(self):
        first_session = pd.date_range("2026-12-01 15:00", periods=5, freq="5min")
        second_session = pd.date_range("2026-12-02 09:15", periods=5, freq="5min")
        dates = first_session.append(second_session)
        closes = [100, 101, 102, 103, 104, 200, 201, 202, 203, 204]
        data = pd.DataFrame({
            "date": dates,
            "close": closes,
            "high": [price + 1 for price in closes],
            "low": [price - 1 for price in closes],
        })

        targets = add_forward_targets(data)

        self.assertAlmostEqual(targets.loc[0, "forward_return"], 0.03)
        self.assertAlmostEqual(targets.loc[0, "future_max_high"], 104)
        self.assertTrue(targets.loc[2:4, "forward_return"].isna().all())
        self.assertTrue(targets.loc[7:9, "future_min_low"].isna().all())

    def assert_boundaries_are_purged(self, data):
        train, validation, test = split_train_val_test(data)
        horizon = config.forward_prediction_bars

        self.assertLess(train.index[-1] + horizon, validation.index[0])
        self.assertLess(validation.index[-1] + horizon, test.index[0])

    def test_purges_percentage_split_boundaries(self):
        data = pd.DataFrame({
            "date": pd.date_range("2026-12-01 09:15", periods=50, freq="5min")
        })

        self.assert_boundaries_are_purged(data)

    def test_purges_date_based_split_boundaries(self):
        data = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=220, freq="D")
        })

        self.assert_boundaries_are_purged(data)


if __name__ == "__main__":
    unittest.main()
