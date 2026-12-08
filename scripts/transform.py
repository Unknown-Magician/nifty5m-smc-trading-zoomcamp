"""
Feature transformation and unified dataset pipeline.
Combines:
1. Resampled NIFTY 5-minute price series
2. Smart Money Concepts (SMC) features
3. Classical Technical Indicators (RSI, MACD, ATR, Bollinger, EMAs)
4. Intraday Session & Calendar Dummies
5. Forward return target labeling with zero lookahead leakage
6. Strict temporal Train/Validation/Test splitting
"""

from typing import Tuple, Dict, List
import pandas as pd
import numpy as np

from scripts.config import config
from scripts.data_repo import get_nifty_5m_data
from scripts.smc_features import generate_all_smc_features


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes classical quantitative technical indicators natively in pandas/numpy.
    Avoids brittle C-library dependencies while providing standard definitions.
    """
    tech_df = pd.DataFrame(index=df.index)
    close = df["close"]
    high = df["high"]
    low = df["low"]
    
    # 1. Relative Strength Index (RSI 14 and RSI 7)
    delta = close.diff()
    for period in [14, 7]:
        gain = (delta.where(delta > 0, 0.0)).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(period).mean()
        rs = gain / (loss + 1e-9)
        tech_df[f"rsi_{period}"] = 100 - (100 / (1 + rs))

    # 2. Moving Average Convergence Divergence (MACD 12, 26, 9)
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    tech_df["macd_hist"] = (macd_line - signal_line) / close

    # 3. Average True Range (ATR 14) and Volatility
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    tech_df["atr_14"] = true_range.rolling(14).mean()
    tech_df["atr_pct"] = tech_df["atr_14"] / close

    # 4. Bollinger Bands (20-period, 2 std deviations)
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    bb_upper = bb_mid + (2 * bb_std)
    bb_lower = bb_mid - (2 * bb_std)
    tech_df["bb_bandwidth"] = (bb_upper - bb_lower) / bb_mid
    tech_df["bb_pct_b"] = (close - bb_lower) / (bb_upper - bb_lower + 1e-9)

    # 5. Trend Alignment: Exponential Moving Average Divergence
    ema_9 = close.ewm(span=9, adjust=False).mean()
    ema_21 = close.ewm(span=21, adjust=False).mean()
    tech_df["ema_9_21_diff"] = (ema_9 - ema_21) / close

    # 6. Returns Momentum (1-bar, 3-bars/15min, 6-bars/30min)
    tech_df["return_1bar"] = close.pct_change(1)
    tech_df["return_3bars"] = close.pct_change(3)
    tech_df["return_6bars"] = close.pct_change(6)
    
    # 7. Realized Volatility over the last hour (12 bars)
    tech_df["volatility_12bars"] = tech_df["return_1bar"].rolling(12).std()

    # 8. Calendar & Session Dummies
    date_series = pd.to_datetime(df["date"])
    open_time = pd.to_datetime("09:15").time()
    
    minutes_from_open = (
        (date_series.dt.hour * 60 + date_series.dt.minute) - (9 * 60 + 15)
    ).clip(lower=0)
    
    tech_df["session_minute"] = minutes_from_open
    tech_df["hour_of_day"] = date_series.dt.hour
    tech_df["day_of_week"] = date_series.dt.dayofweek
    tech_df["is_morning_session"] = (date_series.dt.hour <= 10).astype(int)
    tech_df["is_closing_session"] = (
        (date_series.dt.hour == 14) & (date_series.dt.minute >= 30) | (date_series.dt.hour == 15)
    ).astype(int)

    return tech_df


def add_forward_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs forward prediction targets:
    - forward_return: Return across next N bars (e.g. 3 bars = 15 minutes)
    - target_positive: Binary indicator of significant upward price jump
    - future_high_ratio: Maximum high in future window (for take-profit simulation)
    - future_low_ratio: Minimum low in future window (for stop-loss simulation)
    """
    target_df = pd.DataFrame(index=df.index)
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n_bars = config.forward_prediction_bars
    threshold = config.positive_return_threshold
    session_dates = pd.to_datetime(df["date"]).dt.date
    
    # Forward targets are restricted to the current session.
    future_close = close.groupby(session_dates).shift(-n_bars)
    target_df["forward_return"] = (future_close - close) / close
    target_df["target_positive"] = (target_df["forward_return"] > threshold).astype(int)
    
    future_highs = pd.concat(
        [high.groupby(session_dates).shift(-offset) for offset in range(1, n_bars + 1)],
        axis=1,
    )
    future_lows = pd.concat(
        [low.groupby(session_dates).shift(-offset) for offset in range(1, n_bars + 1)],
        axis=1,
    )
    complete_horizon = future_highs.notna().all(axis=1) & future_lows.notna().all(axis=1)
    target_df["future_max_high"] = future_highs.max(axis=1).where(complete_horizon)
    target_df["future_min_low"] = future_lows.min(axis=1).where(complete_horizon)
    
    target_df["future_max_high_ratio"] = target_df["future_max_high"] / close
    target_df["future_min_low_ratio"] = target_df["future_min_low"] / close
    
    return target_df


def build_unified_dataset(force_recompute: bool = False) -> pd.DataFrame:
    """
    Constructs the end-to-end unified dataset combining:
    Base OHLC + SMC Features + Technical Features + Targets.
    Caches the unified dataset to disk.
    """
    cache_path = config.features_data_path
    if not force_recompute and cache_path.exists():
        print(f"Loading cached features dataset from {cache_path}...")
        return pd.read_parquet(cache_path)

    # Refresh the source bars when rebuilding features; otherwise prefer the cache.
    raw_5m = get_nifty_5m_data(force_recompute=force_recompute)
    
    # 1. Compute SMC signals
    smc_df = generate_all_smc_features(raw_5m)
    
    # 2. Compute technical & session indicators
    print("Computing technical indicators and session features...")
    tech_df = compute_technical_indicators(raw_5m)
    
    # 3. Compute forward targets
    print("Computing forward return targets and risk ratios...")
    targets_df = add_forward_targets(raw_5m)
    
    # Combine everything into one unified master table
    unified = pd.concat([raw_5m, smc_df, tech_df, targets_df], axis=1)
    
    # Remove warm-up rows and rows without a complete same-session target horizon.
    unified = unified.loc[targets_df["forward_return"].notna()].iloc[35:].copy()
    
    # Forward-fill any minor remaining NaNs and drop
    unified = unified.ffill().bfill()
    
    # Save processed features
    unified.to_parquet(cache_path, index=False)
    print(f"Unified dataset successfully built with shape: {unified.shape}")
    print(f"Saved to {cache_path}")
    return unified


def get_feature_sets() -> Dict[str, List[str]]:
    """
    Returns explicit feature groupings satisfying the course rubric:
    TO_PREDICT, NUMERIC, SMC, DUMMIES, and DROP_METADATA.
    """
    return {
        "TO_PREDICT": ["target_positive", "forward_return"],
        "SMC_FEATURES": config.smc_features,
        "NUMERIC_FEATURES": [
            "rsi_14", "rsi_7", "macd_hist", "atr_14", "atr_pct",
            "bb_bandwidth", "bb_pct_b", "ema_9_21_diff",
            "return_1bar", "return_3bars", "return_6bars", "volatility_12bars",
            "session_minute"
        ],
        "DUMMIES": [
            "in_demand_zone", "in_supply_zone", "bullish_fvg_active",
            "bearish_fvg_active", "liquidity_sweep_pdh", "liquidity_sweep_pdl",
            "in_opening_range", "is_morning_session", "is_closing_session",
            "hour_of_day", "day_of_week"
        ],
        "DROP_METADATA": [
            "date", "symbol", "Date", "Time", "open", "high", "low", "close", "volume",
            "future_max_high", "future_min_low", "future_max_high_ratio", "future_min_low_ratio"
        ]
    }


def split_train_val_test(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Performs strict temporal splitting:
    - If dataset spans full historical range (Jan-Aug 2024): Use original splits
    - If dataset is recent/limited (Yahoo Finance 60 days): Use percentage-based splits
    - Purges the target horizon at train/validation boundaries to prevent label leakage.
    
    Train: ~60% of data
    Validation: ~20% of data  
    Test (Out of Sample): ~20% of data
    """
    date_series = pd.to_datetime(df["date"])
    
    # Check if we have the full historical dataset
    min_date = date_series.min()
    max_date = date_series.max()
    data_span_days = (max_date - min_date).days
    
    # If we have less than 180 days of data (Yahoo Finance fallback), use percentage split
    if data_span_days < 180:
        print(f"Using percentage-based split (data span: {data_span_days} days)")
        total_rows = len(df)
        
        train_end_idx = int(total_rows * 0.60)
        val_end_idx = int(total_rows * 0.80)
        purge = config.forward_prediction_bars
        
        train_df = df.iloc[:max(train_end_idx - purge, 0)].copy()
        val_df = df.iloc[train_end_idx:max(val_end_idx - purge, train_end_idx)].copy()
        test_df = df.iloc[val_end_idx:].copy()
    else:
        # Original date-based split for full historical data
        print(f"Using date-based split (data span: {data_span_days} days)")
        train_mask = date_series <= pd.to_datetime(config.train_end_date)
        val_mask = (date_series > pd.to_datetime(config.train_end_date)) & (date_series <= pd.to_datetime(config.val_end_date))
        test_mask = date_series >= pd.to_datetime(config.test_start_date)
        
        purge = config.forward_prediction_bars
        train_df = df[train_mask].copy()
        val_df = df[val_mask].copy()
        test_df = df[test_mask].copy()
        train_df = train_df.iloc[:max(len(train_df) - purge, 0)].copy()
        val_df = val_df.iloc[:max(len(val_df) - purge, 0)].copy()
    
    print(f"Data Split Summary:")
    print(f" - Train: {len(train_df):,} bars ({train_df['date'].min()} to {train_df['date'].max()})")
    print(f" - Validation: {len(val_df):,} bars ({val_df['date'].min()} to {val_df['date'].max()})")
    print(f" - Test (Out-of-sample): {len(test_df):,} bars ({test_df['date'].min()} to {test_df['date'].max()})")
    
    return train_df, val_df, test_df


if __name__ == "__main__":
    df = build_unified_dataset(force_recompute=False)
    f_sets = get_feature_sets()
    print("\nFeature Sets Defined:")
    for k, v in f_sets.items():
        print(f"  {k} ({len(v)}): {v[:5]}...")
    train, val, test = split_train_val_test(df)
