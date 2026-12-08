"""
Smart Money Concepts (SMC) & Price Action Feature Engineering.
Implements:
1. Supply & Demand Zones (Order Blocks with mitigation tracking)
2. Fair Value Gaps (FVG imbalances)
3. Market Structure (Swing High/Low Fractals, BOS & CHoCH)
4. Liquidity Sweeps (PDH/PDL Stop Runs & Opening Range Breakouts)
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict


def identify_fractal_swings(df: pd.DataFrame, window: int = 5) -> Tuple[pd.Series, pd.Series]:
    """
    Identifies fractal swing highs and swing lows using a symmetric rolling window.
    A bar is a swing high if high[t] is the maximum of [t-window, t+window].
    To prevent lookahead in real-time execution, swing points are confirmed
    with a lag of `window` bars.
    """
    highs = df["high"]
    lows = df["low"]
    
    # Forward-lagged to ensure no future leakage
    swing_high = (highs == highs.rolling(2 * window + 1, center=True).max()).shift(window).fillna(False)
    swing_low = (lows == lows.rolling(2 * window + 1, center=True).min()).shift(window).fillna(False)
    
    return swing_high.astype(bool), swing_low.astype(bool)


def compute_fair_value_gaps(df: pd.DataFrame, min_gap_pct: float = 0.0005) -> pd.DataFrame:
    """
    Detects Fair Value Gaps (3-candle imbalance patterns):
    - Bullish FVG: Low of bar[t] > High of bar[t-2]
    - Bearish FVG: High of bar[t] < Low of bar[t-2]
    Tracks whether current price is inside or near an unfilled imbalance.
    """
    fvg_df = pd.DataFrame(index=df.index)
    
    low_t0 = df["low"]
    high_t2 = df["high"].shift(2)
    high_t0 = df["high"]
    low_t2 = df["low"].shift(2)
    close = df["close"]
    
    # 3-bar imbalance condition
    bullish_gap = (low_t0 - high_t2) / close
    bearish_gap = (low_t2 - high_t0) / close
    
    fvg_df["bullish_fvg_active"] = (bullish_gap > min_gap_pct).astype(int)
    fvg_df["bearish_fvg_active"] = (bearish_gap > min_gap_pct).astype(int)
    
    # Normalized gap magnitude
    fvg_df["fvg_size_pct"] = np.where(
        fvg_df["bullish_fvg_active"] == 1,
        bullish_gap,
        np.where(fvg_df["bearish_fvg_active"] == 1, -bearish_gap, 0.0)
    )
    
    # Rolling persistence of active FVG over recent 12 bars (1 hour)
    fvg_df["bullish_fvg_active"] = fvg_df["bullish_fvg_active"].rolling(12, min_periods=1).max().astype(int)
    fvg_df["bearish_fvg_active"] = fvg_df["bearish_fvg_active"].rolling(12, min_periods=1).max().astype(int)
    
    return fvg_df


def compute_supply_demand_order_blocks(df: pd.DataFrame, displacement_mult: float = 1.5) -> pd.DataFrame:
    """
    Identifies Order Blocks / Supply-Demand zones:
    - Demand Zone (Bullish OB): The last bearish candle prior to a strong bullish displacement.
    - Supply Zone (Bearish OB): The last bullish candle prior to a strong bearish displacement.
    Calculates normalized distance from current price to the active zones.
    """
    ob_df = pd.DataFrame(index=df.index)
    
    close = df["close"]
    open_p = df["open"]
    high = df["high"]
    low = df["low"]
    
    body = (close - open_p).abs()
    avg_body = body.rolling(20, min_periods=5).mean()
    
    is_bullish_candle = close > open_p
    is_bearish_candle = close < open_p
    is_displacement = body > (displacement_mult * avg_body)
    
    # Bullish OB trigger: Bearish candle followed immediately by a strong bullish displacement
    bullish_ob_trigger = is_bearish_candle.shift(1) & is_bullish_candle & is_displacement
    
    # Bearish OB trigger: Bullish candle followed immediately by a strong bearish displacement
    bearish_ob_trigger = is_bullish_candle.shift(1) & is_bearish_candle & is_displacement
    
    # Track the zone price bounds
    demand_high = np.where(bullish_ob_trigger, high.shift(1), np.nan)
    demand_low = np.where(bullish_ob_trigger, low.shift(1), np.nan)
    
    supply_high = np.where(bearish_ob_trigger, high.shift(1), np.nan)
    supply_low = np.where(bearish_ob_trigger, low.shift(1), np.nan)
    
    # Forward fill the active order block levels
    active_demand_high = pd.Series(demand_high, index=df.index).ffill()
    active_demand_low = pd.Series(demand_low, index=df.index).ffill()
    active_supply_high = pd.Series(supply_high, index=df.index).ffill()
    active_supply_low = pd.Series(supply_low, index=df.index).ffill()
    
    # Relative distances (normalized by current price)
    ob_df["dist_to_demand_zone"] = ((close - active_demand_high) / close).fillna(0.0)
    ob_df["dist_to_supply_zone"] = ((active_supply_low - close) / close).fillna(0.0)
    
    # Inside zone flags (mitigation touch)
    ob_df["in_demand_zone"] = (
        (low <= active_demand_high) & (high >= active_demand_low)
    ).astype(int)
    ob_df["in_supply_zone"] = (
        (high >= active_supply_low) & (low <= active_supply_high)
    ).astype(int)
    
    return ob_df


def compute_market_structure(df: pd.DataFrame, swing_window: int = 5) -> pd.DataFrame:
    """
    Computes Market Structure: Break of Structure (BOS) and trend alignment.
    Tracks whether price is printing higher highs / higher lows (bullish structure)
    or lower highs / lower lows (bearish structure).
    """
    ms_df = pd.DataFrame(index=df.index)
    close = df["close"]
    high = df["high"]
    low = df["low"]
    
    swing_high, swing_low = identify_fractal_swings(df, window=swing_window)
    
    recent_swing_high = np.where(swing_high, high.shift(swing_window), np.nan)
    recent_swing_low = np.where(swing_low, low.shift(swing_window), np.nan)
    
    last_sh = pd.Series(recent_swing_high, index=df.index).ffill()
    last_sl = pd.Series(recent_swing_low, index=df.index).ffill()
    
    # Break of Structure signals
    bullish_bos = (close > last_sh) & (close.shift(1) <= last_sh.shift(1))
    bearish_bos = (close < last_sl) & (close.shift(1) >= last_sl.shift(1))
    
    # Structural trend state (+1 Bullish, -1 Bearish)
    trend_state = np.where(bullish_bos, 1, np.where(bearish_bos, -1, np.nan))
    ms_df["market_structure_trend"] = pd.Series(trend_state, index=df.index).ffill().fillna(0).astype(int)
    
    # Bars elapsed since the last structural break
    is_any_bos = (bullish_bos | bearish_bos).astype(int)
    bos_groups = is_any_bos.cumsum()
    ms_df["bars_since_bos"] = is_any_bos.groupby(bos_groups).cumcount().clip(upper=100)
    
    return ms_df


def compute_liquidity_and_session_levels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extracts key psychological and institutional liquidity levels:
    - Previous Day High (PDH), Previous Day Low (PDL)
    - Liquidity Sweeps: Wick penetration beyond PDH/PDL with a close back inside
    - Opening Range (first 30 minutes of session: 09:15 - 09:45)
    """
    liq_df = pd.DataFrame(index=df.index)
    df_temp = df.copy()
    
    # Ensure Date column exists
    if "Date" not in df_temp.columns:
        df_temp["Date"] = pd.to_datetime(df_temp["date"]).dt.date
    
    # Daily High / Low aggregation
    daily_stats = df_temp.groupby("Date").agg(
        pdh=("high", "max"),
        pdl=("low", "min"),
        pdc=("close", "last")
    ).shift(1)  # Shifted by 1 day to strictly use PREVIOUS day stats
    
    df_temp = df_temp.merge(daily_stats, on="Date", how="left")
    
    close = df_temp["close"]
    high = df_temp["high"]
    low = df_temp["low"]
    pdh = df_temp["pdh"]
    pdl = df_temp["pdl"]
    
    # Normalized distances to PDH & PDL
    liq_df["dist_to_pdh"] = ((pdh - close) / close).fillna(0.0)
    liq_df["dist_to_pdl"] = ((close - pdl) / close).fillna(0.0)
    
    # Liquidity Sweeps (false breakouts / stop runs)
    # Bearish sweep of PDH: high pierced PDH, but close ended back below PDH
    liq_df["liquidity_sweep_pdh"] = ((high > pdh) & (close <= pdh)).astype(int).fillna(0)
    
    # Bullish sweep of PDL: low pierced PDL, but close recovered back above PDL
    liq_df["liquidity_sweep_pdl"] = ((low < pdl) & (close >= pdl)).astype(int).fillna(0)
    
    # Track the opening range causally while it forms, then retain it for the day.
    time_series = pd.to_datetime(df_temp["date"]).dt.time
    t_open = pd.to_datetime("09:15").time()
    t_or_end = pd.to_datetime("09:45").time()
    
    is_or_window = (time_series >= t_open) & (time_series < t_or_end)
    date_groups = df_temp["Date"]
    or_high = df_temp["high"].where(is_or_window).groupby(date_groups).cummax()
    or_low = df_temp["low"].where(is_or_window).groupby(date_groups).cummin()
    or_high = or_high.groupby(date_groups).ffill()
    or_low = or_low.groupby(date_groups).ffill()

    liq_df["or_high_dist"] = ((or_high - close) / close).fillna(0.0)
    liq_df["or_low_dist"] = ((close - or_low) / close).fillna(0.0)
    liq_df["in_opening_range"] = (
        (close <= or_high) & (close >= or_low)
    ).astype(int).fillna(0)
    
    return liq_df


def generate_all_smc_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Master pipeline generating the full suite of Smart Money Concepts (SMC) features.
    Concatenates Order Blocks, FVGs, Market Structure, and Liquidity Sweeps.
    """
    print("Computing Smart Money Concepts (SMC) features...")
    fvg = compute_fair_value_gaps(df)
    ob = compute_supply_demand_order_blocks(df)
    ms = compute_market_structure(df)
    liq = compute_liquidity_and_session_levels(df)
    
    smc_combined = pd.concat([fvg, ob, ms, liq], axis=1)
    print(f"Generated {smc_combined.shape[1]} SMC features across {len(smc_combined):,} bars.")
    return smc_combined


def has_bullish_smc_confluence(features: pd.Series) -> bool:
    """Return whether any supported bullish SMC confirmation is present."""
    return any(
        features.get(name, 0) == 1
        for name in (
            "market_structure_trend",
            "in_demand_zone",
            "liquidity_sweep_pdl",
            "bullish_fvg_active",
        )
    )


if __name__ == "__main__":
    from scripts.data_repo import get_nifty_5m_data
    raw_df = get_nifty_5m_data()
    smc = generate_all_smc_features(raw_df)
    print(smc.head())
    print("\nSMC Feature Summary Statistics:")
    print(smc.describe().T[["mean", "std", "min", "max"]])

