"""
Data repository module for the NIFTY 5-minute trading strategy.
Handles ingestion from the institutional parquet file (39M rows),
selective extraction of NSE:NIFTY50-INDEX, resampling from 1-min to 5-min OHLC bars,
caching to local parquet, and live incremental fallback via Yahoo Finance.
"""

import os
from pathlib import Path
from typing import Optional
import pandas as pd
import numpy as np

from scripts.config import config


def load_nifty_raw_parquet(parquet_path: Optional[Path] = None, symbol: Optional[str] = None) -> pd.DataFrame:
    """
    Selectively reads the target symbol from the master parquet file using PyArrow
    filter predicates. This avoids loading the entire 39.3 million rows into RAM.
    """
    path = Path(parquet_path) if parquet_path else config.raw_parquet_path
    target_sym = symbol or config.target_symbol

    if not path.exists():
        raise FileNotFoundError(
            f"Master dataset not found at {path}. "
            "Please verify the file path or use download_nifty_from_yfinance() as a fallback."
        )

    print(f"Reading {target_sym} from {path} using pushdown filters...")
    import pyarrow.parquet as pq

    # Apply pushdown filter directly in parquet reader
    table = pq.read_table(
        str(path),
        filters=[("symbol", "==", target_sym)],
        columns=["symbol", "date", "open", "high", "low", "close", "volume"]
    )
    df = table.to_pandas()
    print(f"Loaded {len(df):,} raw 1-minute bars for {target_sym}")
    return df


def resample_1m_to_5m(df_1m: pd.DataFrame) -> pd.DataFrame:
    """
    Resamples 1-minute intraday bars into pristine 5-minute OHLC bars.
    Aligns to Indian market trading session (09:15 - 15:30 IST).
    """
    df = df_1m.copy()
    
    # Ensure datetime parsing and indexing
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df["date"] = pd.to_datetime(df["date"])
    
    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    df = df.set_index("date")

    # Resample rules for OHLC
    resample_dict = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    }
    
    # Resample with 5-min closed left / label left, aligned to market open 09:15
    df_5m = df.resample("5min", closed="left", label="left").agg(resample_dict)
    
    # Drop empty bars outside trading sessions or holidays
    df_5m = df_5m.dropna(subset=["open", "close"]).copy()
    
    # Filter strictly to regular market hours (09:15 to 15:30)
    market_times = (df_5m.index.time >= pd.to_datetime("09:15").time()) & \
                   (df_5m.index.time < pd.to_datetime("15:30").time())
    df_5m = df_5m[market_times].copy()
    
    # Add calendar and session metadata
    df_5m["symbol"] = config.target_symbol
    df_5m["Date"] = df_5m.index.date
    df_5m["Time"] = df_5m.index.time
    df_5m = df_5m.reset_index()

    print(f"Resampled into {len(df_5m):,} clean 5-minute bars "
          f"({df_5m['date'].min()} to {df_5m['date'].max()})")
    return df_5m


def download_nifty_from_yfinance(period: str = "60d", interval: str = "5m") -> pd.DataFrame:
    """
    Live/Fallback ingestion: Fetches NIFTY 50 (^NSEI) intraday data directly
    from Yahoo Finance. Used when running without the local offline master parquet.
    """
    print(f"Downloading {interval} NIFTY 50 data from Yahoo Finance (^NSEI, period={period})...")
    import yfinance as yf

    ticker = yf.Ticker("^NSEI")
    raw = ticker.history(period=period, interval=interval)
    if raw.empty:
        raise ValueError("No data returned from Yahoo Finance for ^NSEI")

    raw = raw.reset_index()
    # Normalize column names
    col_map = {
        "Datetime": "date", "Date": "date",
        "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"
    }
    raw = raw.rename(columns=col_map)
    raw["symbol"] = config.target_symbol
    raw["Date"] = pd.to_datetime(raw["date"]).dt.date
    raw["Time"] = pd.to_datetime(raw["date"]).dt.time

    # Clean timezone if present
    if pd.api.types.is_datetime64tz_dtype(raw["date"]):
        raw["date"] = raw["date"].dt.tz_localize(None)

    # Filter market hours
    market_times = (pd.to_datetime(raw["date"]).dt.time >= pd.to_datetime("09:15").time()) & \
                   (pd.to_datetime(raw["date"]).dt.time < pd.to_datetime("15:30").time())
    clean_df = raw[market_times][["date", "symbol", "open", "high", "low", "close", "volume", "Date", "Time"]].copy()
    print(f"Downloaded {len(clean_df):,} bars from Yahoo Finance.")
    return clean_df


def get_nifty_5m_data(force_recompute: bool = False, use_live_api: bool = False) -> pd.DataFrame:
    """
    High-level repository interface:
    1. Returns cached 5m dataset if available.
    2. Otherwise, resamples from local 39M-row parquet (Regime A).
    3. Falls back to Yahoo Finance API if raw parquet is unavailable or use_live_api=True (Regime B).
    """
    cache_path = config.processed_5m_path
    use_live_api = use_live_api or os.getenv("USE_LIVE_API", "").lower() in {"1", "true", "yes"}
    
    if not force_recompute and cache_path.exists() and not use_live_api:
        print(f"Loading cached 5m data from {cache_path}...")
        df = pd.read_parquet(cache_path)
        print(f"Loaded {len(df):,} bars from cache.")
        return df

    config.data_dir.mkdir(parents=True, exist_ok=True)

    if use_live_api:
        df_5m = download_nifty_from_yfinance()
    else:
        try:
            df_1m = load_nifty_raw_parquet()
            df_5m = resample_1m_to_5m(df_1m)
        except FileNotFoundError as err:
            print(f"Could not load from local raw parquet ({err}). Falling back to live Yahoo Finance fetch...")
            df_5m = download_nifty_from_yfinance()

    # Save to cache
    df_5m.to_parquet(cache_path, index=False)
    print(f"Saved processed 5-minute dataset to {cache_path}")
    return df_5m


if __name__ == "__main__":
    df = get_nifty_5m_data()
    print("\nDataset Preview:")
    print(df.head())
    print("\nDataset Info:")
    print(df.info())

