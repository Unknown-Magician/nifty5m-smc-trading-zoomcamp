import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scripts.config import ProjectConfig, config
from scripts.data_repo import get_nifty_5m_data
from scripts.transform import build_unified_dataset


class DataRefreshTests(unittest.TestCase):
    def test_project_config_default_raw_path_is_inside_project_data_directory(self):
        with patch.dict(os.environ, {"RAW_DATA_PATH": ""}):
            project_config = ProjectConfig()

        self.assertEqual(
            project_config.raw_parquet_path,
            project_config.data_dir / "1masterdfORG.parquet",
        )

    def test_project_config_reads_raw_data_path_environment(self):
        with patch.dict(os.environ, {"RAW_DATA_PATH": "/mounted/data/source.parquet"}):
            self.assertEqual(ProjectConfig().raw_parquet_path, Path("/mounted/data/source.parquet"))

    def test_use_live_api_environment_bypasses_cached_bars(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            cache_path = data_dir / "nifty_5m_resampled.parquet"
            pd.DataFrame({"old_cache": [1]}).to_parquet(cache_path)
            fresh_data = pd.DataFrame({
                "date": [pd.Timestamp("2026-12-09 09:15")],
                "symbol": ["NSE:NIFTY50-INDEX"],
                "open": [100.0],
                "high": [101.0],
                "low": [99.0],
                "close": [100.5],
                "volume": [10],
                "Date": [pd.Timestamp("2026-12-09").date()],
                "Time": [pd.Timestamp("2026-12-09 09:15").time()],
            })
            with (
                patch.object(config, "data_dir", data_dir),
                patch.object(config, "processed_5m_path", cache_path),
                patch.dict(os.environ, {"USE_LIVE_API": "true"}),
                patch("scripts.data_repo.download_nifty_from_yfinance", return_value=fresh_data) as download,
            ):
                result = get_nifty_5m_data()

            download.assert_called_once_with()
            self.assertEqual(result.iloc[0]["close"], 100.5)
            self.assertEqual(pd.read_parquet(cache_path).iloc[0]["close"], 100.5)

    def test_force_recompute_reaches_five_minute_loader(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            rows = 50
            index = pd.RangeIndex(rows)
            raw_data = pd.DataFrame({
                "date": pd.date_range("2026-12-01 09:15", periods=rows, freq="5min"),
                "open": [100.0] * rows,
                "high": [101.0] * rows,
                "low": [99.0] * rows,
                "close": [100.5] * rows,
                "volume": [10] * rows,
            }, index=index)
            smc = pd.DataFrame({"smc_feature": [0] * rows}, index=index)
            technical = pd.DataFrame({"technical_feature": [0] * rows}, index=index)
            targets = pd.DataFrame({
                "target_positive": [0] * rows,
                "forward_return": [0.0] * rows,
            }, index=index)
            feature_path = Path(temp_dir) / "features.parquet"
            with (
                patch.object(config, "features_data_path", feature_path),
                patch("scripts.transform.get_nifty_5m_data", return_value=raw_data) as get_source,
                patch("scripts.transform.generate_all_smc_features", return_value=smc),
                patch("scripts.transform.compute_technical_indicators", return_value=technical),
                patch("scripts.transform.add_forward_targets", return_value=targets),
            ):
                result = build_unified_dataset(force_recompute=True)

            get_source.assert_called_once_with(force_recompute=True)
            self.assertFalse(result.empty)
            self.assertTrue(feature_path.exists())

    def test_local_parquet_read_errors_are_not_hidden_by_yahoo_fallback(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            cache_path = data_dir / "nifty_5m_resampled.parquet"
            with (
                patch.object(config, "data_dir", data_dir),
                patch.object(config, "processed_5m_path", cache_path),
                patch("scripts.data_repo.load_nifty_raw_parquet", side_effect=ValueError("invalid schema")),
                patch("scripts.data_repo.download_nifty_from_yfinance") as download,
            ):
                with self.assertRaisesRegex(ValueError, "invalid schema"):
                    get_nifty_5m_data(force_recompute=True)

            download.assert_not_called()

    def test_missing_local_parquet_falls_back_to_yahoo(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            cache_path = data_dir / "nifty_5m_resampled.parquet"
            fallback_data = pd.DataFrame({"close": [100.0]})
            with (
                patch.object(config, "data_dir", data_dir),
                patch.object(config, "processed_5m_path", cache_path),
                patch(
                    "scripts.data_repo.load_nifty_raw_parquet",
                    side_effect=FileNotFoundError("missing raw parquet"),
                ),
                patch(
                    "scripts.data_repo.download_nifty_from_yfinance",
                    return_value=fallback_data,
                ) as download,
            ):
                result = get_nifty_5m_data(force_recompute=True)

            download.assert_called_once_with()
            self.assertEqual(result["close"].tolist(), [100.0])


if __name__ == "__main__":
    unittest.main()
