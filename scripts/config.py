"""
Configuration and settings for the NIFTY 5-minute SMC trading pipeline.
Contains data paths, feature sets, train/val/test split thresholds,
and backtest risk parameters.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class ProjectConfig:
    # Project paths
    project_root: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = project_root / "data"
    models_dir: Path = project_root / "models"
    
    # Primary raw parquet source (user's institutional dataset)
    # NOTE: Update this path to your local data file location
    # If file doesn't exist, system automatically falls back to Yahoo Finance
    raw_parquet_path: Path = field(default_factory=lambda: Path(
        os.getenv("RAW_DATA_PATH")
        or Path(__file__).resolve().parent.parent / "data" / "1masterdfORG.parquet"
    ))
    
    # Processed data cache
    processed_5m_path: Path = data_dir / "nifty_5m_resampled.parquet"
    features_data_path: Path = data_dir / "nifty_5m_features.parquet"
    
    # Target symbol and timeframe
    target_symbol: str = "NSE:NIFTY50-INDEX"
    resample_rule: str = "5min"
    
    # Prediction target setup (forward returns over N bars)
    # 3 bars on a 5-min chart = 15-minute forward horizon
    forward_prediction_bars: int = 3
    positive_return_threshold: float = 0.0015  # +0.15% to clear intraday spread & slippage
    
    # Temporal splitting (Jan - Aug 2024 dataset)
    train_end_date: str = "2024-05-31"
    val_end_date: str = "2024-06-30"
    test_start_date: str = "2024-07-01"
    
    # Backtest simulation parameters
    initial_capital: float = 100_000.0  # INR 100,000 starting cash
    capital_per_trade_pct: float = 0.25  # Risk 25% of cash per trade (max 4 trades concurrent)
    max_concurrent_trades: int = 3
    
    # Risk controls
    stop_loss_pct: float = 0.004   # 0.4% stop loss on NIFTY index
    take_profit_pct: float = 0.008  # 0.8% take profit (1:2 Risk/Reward)
    brokerage_fee_pct: float = 0.0003  # 0.03% round-trip friction (STT + broker brokerage)
    
    # Machine learning decision rule threshold
    probability_threshold: float = 0.58  # Only trade if model confidence >= 58%
    
    # Feature group definitions for modeling and transparency
    smc_features: List[str] = field(default_factory=lambda: [
        "dist_to_demand_zone",
        "dist_to_supply_zone",
        "in_demand_zone",
        "in_supply_zone",
        "bullish_fvg_active",
        "bearish_fvg_active",
        "fvg_size_pct",
        "market_structure_trend",
        "bars_since_bos",
        "dist_to_pdh",
        "dist_to_pdl",
        "liquidity_sweep_pdh",
        "liquidity_sweep_pdl",
        "or_high_dist",
        "or_low_dist",
        "in_opening_range"
    ])
    
    technical_features: List[str] = field(default_factory=lambda: [
        "rsi_14",
        "rsi_7",
        "macd_hist",
        "atr_14",
        "atr_pct",
        "bb_bandwidth",
        "bb_pct_b",
        "ema_9_21_diff",
        "return_1bar",
        "return_3bars",
        "return_6bars",
        "volatility_12bars",
        "session_minute",
        "hour_of_day",
        "day_of_week"
    ])


# Default singleton instance
config = ProjectConfig()

