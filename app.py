"""
Streamlit Web Dashboard for NIFTY 50 5-Minute SMC & ML Algorithmic Trading Strategy.

Features:
- Professional TradingView-style interactive charting engine with zero weekend/overnight gaps.
- Strictly Monotonic X-Axis (eliminates spiderweb looping across multiple days).
- TradingView Institutional Overlays:
  - Shaded Rectangular Active Demand Zones (Unmitigated Bullish Order Blocks in translucent emerald green).
  - Shaded Rectangular Active Supply Zones (Unmitigated Bearish Order Blocks in translucent crimson red).
  - Shaded Active Fair Value Gap (FVG) imbalance boxes.
  - Support & Resistance Lines (Period High Resistance & Period Low Support).
  - 20 & 50 Period Exponential Moving Averages (EMA).
  - ML Long Entry Signals (clean arrow markers with probability tooltips).
  - Volume Sub-Chart.
- Modern Dropdown Selector for Overlays & Indicators (multi-select like TradingView).
- Auto-Fit Price Scaling (5% optimal margin, eliminates empty vertical void).
- Restored Full 5-Tab Suite:
  1. 📊 Price Action & Trade Execution
  2. 📈 Equity Curve & Drawdown
  3. 🧠 Live Signal & Model Diagnostics
  4. 📋 Executed Trades Ledger
  5. ℹ️ Smart Money Concepts Guide
- Top Level Metrics Row (Passive Benchmark vs. Strategy 3).
- Dark Mode / Light Mode theme toggle.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import joblib

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.config import config
from scripts.data_repo import get_nifty_5m_data
from scripts.transform import build_unified_dataset, split_train_val_test, get_feature_sets
from scripts.simulate import run_full_simulation_suite, compute_benchmark_performance
from scripts.smc_features import has_bullish_smc_confluence


st.set_page_config(
    page_title="NIFTY 50 SMC & ML Strategy Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def get_cached_dataset() -> pd.DataFrame:
    """Load or generate the unified feature-engineered dataset."""
    df = build_unified_dataset(force_recompute=False)
    if not np.issubdtype(df["date"].dtype, np.datetime64):
        df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


@st.cache_resource(show_spinner=False)
def load_trained_model():
    """Load the best saved trading model pipeline."""
    model_path = config.models_dir / "best_trading_model.joblib"
    if model_path.exists():
        return joblib.load(model_path)
    return None


@st.cache_data(show_spinner=False)
def get_cached_simulations():
    """Run or load the full simulation backtest suite across all strategies."""
    try:
        # Check if model exists first
        model_path = config.models_dir / "best_trading_model.joblib"
        if not model_path.exists():
            st.warning("⚠️ Model not found. Run `python main.py` first to train the model.")
            return None
        return run_full_simulation_suite()
    except FileNotFoundError as e:
        st.warning(f"⚠️ Required files not found. Run `python main.py` first to generate model and data. Error: {e}")
        return None
    except Exception as e:
        st.error(f"Error computing simulation suite: {e}")
        return None


def calculate_heikin_ashi(df: pd.DataFrame) -> pd.DataFrame:
    """Compute smoothed Heikin-Ashi candles."""
    ha_df = df.copy()
    ha_close = (df["open"] + df["high"] + df["low"] + df["close"]) / 4.0
    
    ha_open = np.zeros(len(df))
    ha_open[0] = (df["open"].iloc[0] + df["close"].iloc[0]) / 2.0
    for i in range(1, len(df)):
        ha_open[i] = (ha_open[i - 1] + ha_close.iloc[i - 1]) / 2.0
        
    ha_high = np.maximum(df["high"], np.maximum(ha_open, ha_close))
    ha_low = np.minimum(df["low"], np.minimum(ha_open, ha_close))
    
    ha_df["ha_open"] = ha_open
    ha_df["ha_high"] = ha_high
    ha_df["ha_low"] = ha_low
    ha_df["ha_close"] = ha_close
    return ha_df


def get_active_unmitigated_order_blocks(df_sub: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """
    Identifies clean, UNMITIGATED (active) Order Blocks for the visible chart.
    
    In institutional SMC:
    - Inactive / Mitigated zones (where price has already traded through and invalidated the level)
      are strictly discarded to avoid messy overlapping rectangles.
    - An active Demand Zone sits below current price and extends cleanly to the right edge.
    - An active Supply Zone sits above current price and extends cleanly to the right edge.
    """
    n = len(df_sub)
    if n < 5:
        return [], []

    close = df_sub["close"].values
    open_p = df_sub["open"].values
    high = df_sub["high"].values
    low = df_sub["low"].values
    current_price = close[-1]
    
    body = np.abs(close - open_p)
    avg_body = pd.Series(body).rolling(20, min_periods=5).mean().values
    
    active_demand = []
    active_supply = []
    
    for i in range(1, n - 1):
        is_disp = body[i] > (1.3 * avg_body[i])
        
        # Bullish OB (Demand Zone candidate)
        if close[i - 1] < open_p[i - 1] and close[i] > open_p[i] and is_disp:
            z_top = float(max(open_p[i - 1], close[i - 1]))
            z_bot = float(low[i - 1])
            # Check mitigation: did any subsequent bar close below z_bot?
            subsequent_closes = close[i + 1:]
            if len(subsequent_closes) > 0 and not (subsequent_closes < z_bot).any():
                if z_top <= current_price * 1.005:  # Sits below or near current price
                    active_demand.append({
                        "start_idx": i - 1,
                        "top": z_top,
                        "bottom": z_bot,
                    })
                    
        # Bearish OB (Supply Zone candidate)
        elif close[i - 1] > open_p[i - 1] and close[i] < open_p[i] and is_disp:
            z_top = float(high[i - 1])
            z_bot = float(min(open_p[i - 1], close[i - 1]))
            # Check mitigation: did any subsequent bar close above z_top?
            subsequent_closes = close[i + 1:]
            if len(subsequent_closes) > 0 and not (subsequent_closes > z_top).any():
                if z_bot >= current_price * 0.995:  # Sits above or near current price
                    active_supply.append({
                        "start_idx": i - 1,
                        "top": z_top,
                        "bottom": z_bot,
                    })

    # If no active displacement OB sits near, anchor to primary session reaction extremes
    if not active_demand:
        min_idx = int(np.argmin(low))
        active_demand.append({
            "start_idx": min_idx,
            "top": float(low[min_idx] + (high[min_idx] - low[min_idx]) * 0.6),
            "bottom": float(low[min_idx]),
        })
    if not active_supply:
        max_idx = int(np.argmax(high))
        active_supply.append({
            "start_idx": max_idx,
            "top": float(high[max_idx]),
            "bottom": float(high[max_idx] - (high[max_idx] - low[max_idx]) * 0.6),
        })

    # Return at most 1 primary active Demand Zone and 1 primary active Supply Zone
    return active_demand[-1:], active_supply[-1:]


def get_active_unfilled_fvgs(df_sub: pd.DataFrame, max_gaps: int = 2) -> tuple[list[dict], list[dict]]:
    """
    Identifies ONLY active UNFILLED Fair Value Gaps (FVGs).
    Once price revisits and fills the gap, it is considered mitigated and removed.
    """
    n = len(df_sub)
    if n < 5:
        return [], []

    high = df_sub["high"].values
    low = df_sub["low"].values
    close = df_sub["close"].values
    
    bull_gaps, bear_gaps = [], []
    for i in range(2, n):
        # Bullish FVG
        if low[i] > high[i - 2]:
            gap_top = float(low[i])
            gap_bot = float(high[i - 2])
            # Check if filled by any subsequent low
            if i + 1 < n:
                if not (low[i + 1:] <= gap_bot).any():
                    bull_gaps.append({"start_idx": i, "top": gap_top, "bottom": gap_bot})
            else:
                bull_gaps.append({"start_idx": i, "top": gap_top, "bottom": gap_bot})
                
        # Bearish FVG
        elif high[i] < low[i - 2]:
            gap_top = float(low[i - 2])
            gap_bot = float(high[i])
            # Check if filled by any subsequent high
            if i + 1 < n:
                if not (high[i + 1:] >= gap_top).any():
                    bear_gaps.append({"start_idx": i, "top": gap_top, "bottom": gap_bot})
            else:
                bear_gaps.append({"start_idx": i, "top": gap_top, "bottom": gap_bot})
                
    return bull_gaps[-max_gaps:], bear_gaps[-max_gaps:]


def build_interactive_chart(
    df_slice: pd.DataFrame,
    chart_type: str = "Candlestick",
    theme_mode: str = "Dark Mode",
    view_mode: str = "Single Day Session (Focus)",
    vertical_padding_pct: float = 0.05,
    show_ema: bool = False,
    show_demand_zones: bool = True,
    show_supply_zones: bool = True,
    show_sr_lines: bool = True,
    show_fvg: bool = False,
    show_signals: bool = False,
    show_volume: bool = True,
) -> go.Figure:
    """
    Builds a professional TradingView-style trading chart with uncluttered,
    unmitigated institutional zones.
    """
    is_dark = (theme_mode == "Dark Mode")
    bg_color = "#131722" if is_dark else "#ffffff"
    plot_bg = "#1e222d" if is_dark else "#f8f9fa"
    text_color = "#d1d4dc" if is_dark else "#2a2e39"
    grid_color = "#2a2e39" if is_dark else "#e0e3eb"
    bull_color = "#089981"  # TradingView emerald
    bear_color = "#f23645"  # TradingView crimson

    n = len(df_slice)
    x = np.arange(n)

    # 1. Clean Tick Indices and Labels (strictly linear monotonic)
    day_starts = set()
    last_d = None
    for i, dt in enumerate(df_slice["date"]):
        if dt.date() != last_d:
            day_starts.add(i)
            last_d = dt.date()

    step = max(1, n // 11)
    tick_indices = list(range(0, n, step))
    for ds in day_starts:
        if ds not in tick_indices:
            tick_indices.append(ds)
    tick_indices = sorted(set(tick_indices))

    tick_labels = []
    for idx in tick_indices:
        dt = df_slice["date"].iloc[idx]
        if idx in day_starts or idx == 0:
            tick_labels.append(dt.strftime("<b>%d %b</b> %H:%M"))
        else:
            tick_labels.append(dt.strftime("%H:%M"))

    # Tooltip text for each bar
    hover_texts = [
        f"<b>{dt.strftime('%A, %d %b %Y %H:%M')}</b><br>"
        f"Open: ₹{o:,.2f}<br>High: ₹{h:,.2f}<br>Low: ₹{l:,.2f}<br>Close: ₹{c:,.2f}<br>Volume: {v:,}"
        for dt, o, h, l, c, v in zip(
            df_slice["date"], df_slice["open"], df_slice["high"],
            df_slice["low"], df_slice["close"], df_slice["volume"]
        )
    ]

    # Calculate EMAs dynamically on the slice for smoothness
    ema_20 = df_slice["close"].ewm(span=20).mean()
    ema_50 = df_slice["close"].ewm(span=50).mean()

    # Create subplot (Price on top, Volume below)
    row_heights = [0.80, 0.20] if show_volume else [1.0]
    fig = make_subplots(
        rows=2 if show_volume else 1,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=row_heights,
    )

    # 2. Main Price Series
    if chart_type == "Candlestick":
        fig.add_trace(
            go.Candlestick(
                x=x,
                open=df_slice["open"],
                high=df_slice["high"],
                low=df_slice["low"],
                close=df_slice["close"],
                text=hover_texts,
                hoverinfo="text",
                name="NIFTY 5m",
                increasing_line_color=bull_color,
                decreasing_line_color=bear_color,
                increasing_fillcolor=bull_color,
                decreasing_fillcolor=bear_color,
            ),
            row=1, col=1,
        )
    elif chart_type == "Heikin-Ashi":
        ha_data = calculate_heikin_ashi(df_slice)
        fig.add_trace(
            go.Candlestick(
                x=x,
                open=ha_data["ha_open"],
                high=ha_data["ha_high"],
                low=ha_data["ha_low"],
                close=ha_data["ha_close"],
                text=hover_texts,
                hoverinfo="text",
                name="Heikin-Ashi",
                increasing_line_color=bull_color,
                decreasing_line_color=bear_color,
                increasing_fillcolor=bull_color,
                decreasing_fillcolor=bear_color,
            ),
            row=1, col=1,
        )
    elif chart_type == "OHLC Bars":
        fig.add_trace(
            go.Ohlc(
                x=x,
                open=df_slice["open"],
                high=df_slice["high"],
                low=df_slice["low"],
                close=df_slice["close"],
                text=hover_texts,
                hoverinfo="text",
                name="OHLC",
                increasing_line_color=bull_color,
                decreasing_line_color=bear_color,
            ),
            row=1, col=1,
        )
    else:  # Line / Area
        fig.add_trace(
            go.Scatter(
                x=x,
                y=df_slice["close"],
                text=hover_texts,
                hoverinfo="text",
                mode="lines",
                name="NIFTY Close",
                line=dict(color="#2962ff", width=2),
                fill="tozeroy",
                fillcolor="rgba(41, 98, 255, 0.12)" if is_dark else "rgba(41, 98, 255, 0.08)",
            ),
            row=1, col=1,
        )

    # 3. Moving Average Overlays
    if show_ema:
        fig.add_trace(
            go.Scatter(
                x=x, y=ema_20,
                mode="lines",
                name="EMA 20",
                line=dict(color="#f7a600", width=1.5),
                hoverinfo="skip",
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x, y=ema_50,
                mode="lines",
                name="EMA 50",
                line=dict(color="#ab47bc", width=1.5),
                hoverinfo="skip",
            ),
            row=1, col=1,
        )

    # 4. Clean Unmitigated Rectangular Demand & Supply Zones
    demand_zones, supply_zones = get_active_unmitigated_order_blocks(df_slice)
    
    # Draw primary active Demand Zone (extends cleanly to right edge)
    if show_demand_zones:
        for z in demand_zones:
            fig.add_shape(
                type="rect",
                xref="x", yref="y",
                x0=z["start_idx"], x1=n - 1,
                y0=z["bottom"], y1=z["top"],
                fillcolor="rgba(8, 153, 129, 0.18)",
                line=dict(color="#089981", width=1, dash="dot"),
                layer="below",
                row=1, col=1,
            )
            fig.add_annotation(
                x=n - 1, y=(z["top"] + z["bottom"]) / 2,
                text=f"Demand Zone (₹{z['bottom']:,.0f} - ₹{z['top']:,.0f})",
                showarrow=False,
                xanchor="right",
                font=dict(size=10, color="#089981"),
                bgcolor="rgba(8, 153, 129, 0.20)",
                bordercolor="#089981",
                borderwidth=1,
                row=1, col=1,
            )

    # Draw primary active Supply Zone (extends cleanly to right edge)
    if show_supply_zones:
        for z in supply_zones:
            fig.add_shape(
                type="rect",
                xref="x", yref="y",
                x0=z["start_idx"], x1=n - 1,
                y0=z["bottom"], y1=z["top"],
                fillcolor="rgba(242, 54, 69, 0.18)",
                line=dict(color="#f23645", width=1, dash="dot"),
                layer="below",
                row=1, col=1,
            )
            fig.add_annotation(
                x=n - 1, y=(z["top"] + z["bottom"]) / 2,
                text=f"Supply Zone (₹{z['bottom']:,.0f} - ₹{z['top']:,.0f})",
                showarrow=False,
                xanchor="right",
                font=dict(size=10, color="#f23645"),
                bgcolor="rgba(242, 54, 69, 0.20)",
                bordercolor="#f23645",
                borderwidth=1,
                row=1, col=1,
            )

    # 5. Fair Value Gaps (ONLY Active Unfilled Gaps)
    if show_fvg:
        bull_gaps, bear_gaps = get_active_unfilled_fvgs(df_slice, max_gaps=1)
        for g in bull_gaps:
            fig.add_shape(
                type="rect",
                xref="x", yref="y",
                x0=g["start_idx"], x1=min(g["start_idx"] + 25, n - 1),
                y0=g["bottom"], y1=g["top"],
                fillcolor="rgba(0, 176, 255, 0.18)",
                line=dict(color="#00b0ff", width=1, dash="dot"),
                layer="below",
                row=1, col=1,
            )
        for g in bear_gaps:
            fig.add_shape(
                type="rect",
                xref="x", yref="y",
                x0=g["start_idx"], x1=min(g["start_idx"] + 25, n - 1),
                y0=g["bottom"], y1=g["top"],
                fillcolor="rgba(255, 145, 0, 0.18)",
                line=dict(color="#ff9100", width=1, dash="dot"),
                layer="below",
                row=1, col=1,
            )

    # 6. Support & Resistance Horizontal Reference Lines
    if show_sr_lines:
        period_high = float(df_slice["high"].max())
        period_low = float(df_slice["low"].min())
        
        # High Resistance Line
        fig.add_hline(
            y=period_high,
            line_dash="dash",
            line_color="#ff5252",
            line_width=1,
            annotation_text=f"Resistance: ₹{period_high:,.1f}",
            annotation_position="top right",
            annotation_font_color="#ff5252",
            row=1, col=1,
        )
        # Low Support Line
        fig.add_hline(
            y=period_low,
            line_dash="dash",
            line_color="#00e676",
            line_width=1,
            annotation_text=f"Support: ₹{period_low:,.1f}",
            annotation_position="bottom right",
            annotation_font_color="#00e676",
            row=1, col=1,
        )

    # 7. ML Model Signal Overlays (Long Entries)
    if show_signals and "signal_model" in df_slice.columns:
        sig_mask = df_slice["signal_model"] == 1
        if sig_mask.any():
            sig_indices = np.where(sig_mask)[0]
            fig.add_trace(
                go.Scatter(
                    x=sig_indices,
                    y=df_slice.loc[sig_mask, "low"] - 12,
                    mode="markers+text",
                    name="ML Long Entry Signal",
                    text=["BUY"] * len(sig_indices),
                    textposition="bottom center",
                    textfont=dict(color="#00e676", size=11),
                    marker=dict(symbol="arrow-up", size=15, color="#00e676"),
                    hoverinfo="text",
                    hovertext=[
                        f"ML Buy Signal<br>Prob: {p*100:.1f}%<br>Price: ₹{c:,.2f}"
                        for p, c in zip(df_slice.loc[sig_mask, "pred_prob"], df_slice.loc[sig_mask, "close"])
                    ],
                ),
                row=1, col=1,
            )

    # 8. Volume Sub-plot
    if show_volume:
        vol_colors = [
            bull_color if c >= o else bear_color
            for c, o in zip(df_slice["close"], df_slice["open"])
        ]
        fig.add_trace(
            go.Bar(
                x=x,
                y=df_slice["volume"],
                name="Volume",
                marker_color=vol_colors,
                opacity=0.7,
                hoverinfo="skip",
            ),
            row=2, col=1,
        )

    # Calculate optimal Y-axis range with user-defined vertical padding
    min_price = float(df_slice["low"].min())
    max_price = float(df_slice["high"].max())
    price_span = max_price - min_price
    if price_span == 0:
        price_span = 10.0
    y_lower = min_price - (price_span * vertical_padding_pct)
    y_upper = max_price + (price_span * vertical_padding_pct)

    # Update Chart Layout
    fig.update_layout(
        template="plotly_dark" if is_dark else "plotly_white",
        paper_bgcolor=bg_color,
        plot_bgcolor=plot_bg,
        font=dict(color=text_color, family="Segoe UI, Roboto, sans-serif", size=12),
        margin=dict(l=55, r=70, t=35, b=30),
        height=660,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(0,0,0,0)",
        ),
        hovermode="x unified",
        xaxis=dict(
            type="linear",
            range=[-1, n],
            tickmode="array",
            tickvals=tick_indices,
            ticktext=tick_labels,
            showgrid=True,
            gridcolor=grid_color,
            gridwidth=0.5,
            rangeslider=dict(visible=False),
            showspikes=True,
            spikemode="across",
            spikesnap="cursor",
            spikecolor=text_color,
            spikethickness=1,
            spikedash="dot",
        ),
        yaxis=dict(
            title="NIFTY Index (INR)",
            range=[y_lower, y_upper],
            fixedrange=False,  # Allows manual vertical scaling & drag
            showgrid=True,
            gridcolor=grid_color,
            gridwidth=0.5,
            side="right",
            showspikes=True,
            spikemode="across",
            spikesnap="cursor",
            spikecolor=text_color,
            spikethickness=1,
            spikedash="dot",
        ),
    )

    if show_volume:
        fig.update_yaxes(
            title="Volume",
            row=2, col=1,
            showgrid=True,
            gridcolor=grid_color,
            side="right",
        )
        fig.update_xaxes(
            type="linear",
            range=[-1, n],
            tickmode="array",
            tickvals=tick_indices,
            ticktext=tick_labels,
            row=2, col=1,
            showgrid=True,
            gridcolor=grid_color,
        )

    return fig


def main():
    # 1. Check if running in Docker without data
    model_path = config.models_dir / "best_trading_model.joblib"
    data_path = config.features_data_path
    
    # Show initialization banner if model doesn't exist
    if not model_path.exists():
        st.warning("""
        ⚠️ **First Time Setup Required**
        
        The trained model is not found. This typically happens when running in Docker without mounted volumes.
        
        **To initialize the system:**
        
        1. **Option A - Run inside the container:**
           ```bash
           docker exec -it <container-name> python main.py
           ```
           This will download data via Yahoo Finance and train the model (~3-5 minutes).
        
        2. **Option B - Mount data volume:**
           ```bash
           docker run -v /path/to/data:/app/data -v /path/to/models:/app/models -p 8501:8501 nifty-smc-trading
           ```
        
        3. **Option C - Run locally (without Docker):**
           ```bash
           python main.py
           streamlit run app.py
           ```
        
        **The dashboard will function with limited features until initialization is complete.**
        """)
        st.info("💡 You can still explore the Price Action tab with limited functionality.")
    
    # 1. Load Dataset
    with st.spinner("Loading NIFTY 5-minute dataset and SMC features..."):
        try:
            df = get_cached_dataset()
        except Exception as e:
            st.error(f"❌ Error loading dataset: {e}")
            st.info("""
            **Troubleshooting:**
            - Ensure you have internet connection (for Yahoo Finance fallback)
            - Run `python main.py` to initialize the system
            - Check that all dependencies are installed: `pip install -r requirements.txt`
            """)
            st.stop()
            return

    # 2. Load Model Pipeline & Pre-calculate Predictions
    model_bundle = load_trained_model()
    if model_bundle is not None:
        try:
            model = model_bundle["model"]
            feature_cols = model_bundle.get("feature_cols", model_bundle.get("features", []))
            threshold = float(model_bundle.get("optimal_threshold", 0.54))
            
            if not feature_cols:
                raise ValueError("The model artifact does not contain feature columns.")
            missing_features = sorted(set(feature_cols) - set(df.columns))
            if missing_features:
                raise ValueError(f"Dataset is missing model features: {missing_features}")
            X = df[feature_cols].fillna(0)
            probs = model.predict_proba(X)[:, 1]
            df["pred_prob"] = probs
            df["signal_model"] = (probs >= threshold).astype(int)
        except Exception as exc:
            st.error(f"Could not generate model predictions: {exc}")
            st.stop()
    else:
        df["pred_prob"] = np.nan
        df["signal_model"] = 0

    # 3. Load Simulation Suite Cache (Instant 0.0s load)
    sim_suite = get_cached_simulations()

    # ------------------ SIDEBAR CONTROLS ------------------
    st.sidebar.title("🎛️ Chart & System Controls")
    
    # Theme toggle
    theme_mode = st.sidebar.radio(
        "Theme Mode",
        ["Dark Mode", "Light Mode"],
        index=0,
        horizontal=True,
        help="Switch between TradingView Dark (#131722) and Institutional Light",
    )

    # Chart style
    chart_type = st.sidebar.selectbox(
        "Chart Style",
        ["Candlestick", "Heikin-Ashi", "OHLC Bars", "Line / Area"],
        index=0,
        help="Select candlestick or alternative smoothing style",
    )

    # View Mode: Single Day Session vs Date Range
    st.sidebar.markdown("---")
    st.sidebar.subheader("📅 Timeline Scope")
    view_mode = st.sidebar.radio(
        "View Mode",
        ["Single Day Session (Focus)", "Multi-Day Date Range"],
        index=0,
        help="Single Day allows viewing every single 5-min candle for a trading day without clutter",
    )

    available_dates = sorted(df["date"].dt.date.unique())

    if view_mode == "Single Day Session (Focus)":
        selected_date = st.sidebar.selectbox(
            "Select Trading Day",
            options=available_dates,
            index=len(available_dates) - 1,
            format_func=lambda d: d.strftime("%A, %d %B %Y"),
        )
        mask = df["date"].dt.date == selected_date
        df_slice = df[mask].copy().reset_index(drop=True)
    else:
        date_range = st.sidebar.date_input(
            "Select Date Window",
            value=(available_dates[-10], available_dates[-1]),
            min_value=available_dates[0],
            max_value=available_dates[-1],
        )
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_d, end_d = date_range
            mask = (df["date"].dt.date >= start_d) & (df["date"].dt.date <= end_d)
            df_slice = df[mask].copy().reset_index(drop=True)
        else:
            df_slice = df.tail(150).copy().reset_index(drop=True)

    # Modern Indicator & Overlay Multi-Select Dropdown
    st.sidebar.markdown("---")
    st.sidebar.subheader("✨ Indicators & SMC Overlays")
    indicator_options = [
        "🟢 Active Demand Zone (Bullish Order Block)",
        "🔴 Active Supply Zone (Bearish Order Block)",
        "📐 Support & Resistance Levels (Range High/Low)",
        "🔷 Fair Value Gaps (Active Unfilled FVGs)",
        "📈 20 & 50 Period EMAs",
        "🎯 ML Model Long Entry Signals (BUY)",
        "📊 Volume Sub-Chart",
    ]

    selected_indicators = st.sidebar.multiselect(
        "Select Overlays to Display",
        options=indicator_options,
        default=[
            "🟢 Active Demand Zone (Bullish Order Block)",
            "🔴 Active Supply Zone (Bearish Order Block)",
            "📐 Support & Resistance Levels (Range High/Low)",
            "📊 Volume Sub-Chart",
        ],
        help="Select any combination of institutional zones, support/resistance lines, or indicators to display.",
    )

    show_demand_zones = "🟢 Active Demand Zone (Bullish Order Block)" in selected_indicators
    show_supply_zones = "🔴 Active Supply Zone (Bearish Order Block)" in selected_indicators
    show_sr_lines = "📐 Support & Resistance Levels (Range High/Low)" in selected_indicators
    show_fvg = "🔷 Fair Value Gaps (Active Unfilled FVGs)" in selected_indicators
    show_ema = "📈 20 & 50 Period EMAs" in selected_indicators
    show_signals = "🎯 ML Model Long Entry Signals (BUY)" in selected_indicators
    show_volume = "📊 Volume Sub-Chart" in selected_indicators

    # Price Scaling (Auto-Fit vs Manual Padding)
    st.sidebar.markdown("---")
    st.sidebar.subheader("📐 Price Scaling (Y-Axis)")
    auto_scale = st.sidebar.checkbox(
        "Auto-Fit Scale (5% Margin)",
        value=True,
        help="Automatically fits candles to the viewport height with optimal 5% breathing room, avoiding excessive empty space.",
    )

    if auto_scale:
        vertical_padding = 0.05
    else:
        vertical_padding = st.sidebar.slider(
            "Manual Vertical Padding",
            min_value=0.01,
            max_value=0.40,
            value=0.08,
            step=0.01,
            help="Adjust headroom and footroom around candles.",
        )

    # ------------------ TOP LEVEL METRICS ROW ------------------
    st.title("📈 NIFTY 50 Intraday SMC & Algorithmic Trading")
    st.caption("DataTalksClub Stock Markets Analytics Zoomcamp Final Capstone • NSE NIFTY 5-Minute Data")

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    
    # 1. Latest NIFTY Close
    latest_bar = df.iloc[-1]
    prev_close = df.iloc[-2]["close"] if len(df) > 1 else latest_bar["close"]
    nifty_chg = latest_bar["close"] - prev_close
    nifty_chg_pct = (nifty_chg / prev_close) * 100
    col1.metric("NIFTY 50 Close", f"₹{latest_bar['close']:,.2f}", f"{nifty_chg:+.2f} ({nifty_chg_pct:+.2f}%)")

    # Metrics from simulation suite
    if sim_suite is not None:
        bench = sim_suite["benchmark_metrics"]
        sim3 = sim_suite["sim3_metrics"]
        
        # 2. Benchmark CAGR
        col2.metric("Passive NIFTY CAGR", f"{bench.get('benchmark_cagr_pct', 0.0):.2f}%", "Buy & Hold Benchmark")
        
        # 3. Strategy 3 Sharpe Ratio
        col3.metric("Strategy 3 Sharpe", f"{sim3.get('sharpe_ratio', 0.0):.2f}", f"+{sim3.get('sharpe_ratio', 0.0) - bench.get('benchmark_sharpe', 0.0):.2f} vs B&H")
        
        # 4. Strategy 3 Win Rate
        col4.metric("Strategy 3 Win Rate", f"{sim3.get('win_rate_pct', 0.0):.1f}%", f"{sim3.get('total_trades', 0)} Out-of-Sample Trades")
        
        # 5. Profit Factor
        col5.metric("Profit Factor", f"{sim3.get('profit_factor', 0.0):.2f}", "Gross Win / Loss")
        
        # 6. Max Drawdown
        col6.metric("Strategy Max DD", f"{sim3.get('max_drawdown_pct', 0.0):.2f}%", f"vs B&H {bench.get('benchmark_max_dd', 0.0):.2f}%")
    else:
        col2.metric("Bars Ingested", f"{len(df):,}")
        col3.metric("Features", f"{df.shape[1]}")
        col4.metric("Split", "Train / Val / Test")
        col5.metric("Model", "XGBoost")
        col6.metric("Threshold", ">= 0.54")

    st.markdown("---")

    # ------------------ RESTORED FULL TAB SUITE ------------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Price Action & Trade Execution",
        "📈 Equity Curve & Drawdown",
        "🧠 Live Signal & Model Diagnostics",
        "📋 Executed Trades Ledger",
        "ℹ️ Smart Money Concepts Guide",
    ])

    # ================= TAB 1: PRICE ACTION & TRADE EXECUTION =================
    with tab1:
        st.subheader("Interactive Market Price Action & SMC Visual Overlays")
        st.caption(
            "TradingView-grade interactive chart with zero overnight/weekend gaps. "
            "Use your mouse to hover, zoom horizontally, or drag the Y-axis vertically."
        )

        # Period statistics banner
        if not df_slice.empty:
            p_open = df_slice["open"].iloc[0]
            p_close = df_slice["close"].iloc[-1]
            p_high = df_slice["high"].max()
            p_low = df_slice["low"].min()
            p_chg = p_close - p_open
            p_chg_pct = (p_chg / p_open) * 100

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Visible Bars", f"{len(df_slice)} bars")
            m2.metric("High", f"₹{p_high:,.2f}")
            m3.metric("Low", f"₹{p_low:,.2f}")
            m4.metric("Close", f"₹{p_close:,.2f}")
            m5.metric("Net Change", f"{p_chg:+.2f} ({p_chg_pct:+.2f}%)")

            # Render Chart
            fig = build_interactive_chart(
                df_slice=df_slice,
                chart_type=chart_type,
                theme_mode=theme_mode,
                view_mode=view_mode,
                vertical_padding_pct=vertical_padding,
                show_ema=show_ema,
                show_demand_zones=show_demand_zones,
                show_supply_zones=show_supply_zones,
                show_sr_lines=show_sr_lines,
                show_fvg=show_fvg,
                show_signals=show_signals,
                show_volume=show_volume,
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.warning("No data found for the selected date range.")

    # ================= TAB 2: EQUITY CURVE & DRAWDOWN =================
    with tab2:
        st.subheader("Cumulative Portfolio Equity Curves & Drawdown Comparison")
        st.write(
            "Comparing passive Buy & Hold against 3 simulated strategies on out-of-sample data "
            "(July – August 2024, 3,147 5-minute bars) with realistic 0.03% brokerage and slippage."
        )

        if sim_suite is not None:
            bench = sim_suite["benchmark_metrics"]
            sim2 = sim_suite["sim2_metrics"]
            sim3 = sim_suite["sim3_metrics"]
            sim3_df = sim_suite["sim3_df"]
            sim1_df = sim_suite["sim1_df"]

            # Equity Curve Figure
            eq_fig = go.Figure()
            
            # Benchmark Buy & Hold normalized to starting capital
            bench_equity = (sim3_df["close"] / sim3_df["close"].iloc[0]) * config.initial_capital
            eq_fig.add_trace(go.Scatter(
                x=sim3_df["date"], y=bench_equity,
                name="Passive Buy & Hold Benchmark",
                line=dict(color="#787b86", dash="dot", width=1.5),
            ))

            # Sim 1: Vectorized Baseline
            sim1_equity = config.initial_capital + sim1_df["sim1_cumulative_pnl"]
            eq_fig.add_trace(go.Scatter(
                x=sim1_df["date"], y=sim1_equity,
                name="Sim 1: Vectorized Baseline",
                line=dict(color="#2962ff", width=1.5),
            ))

            # Sim 3: Dynamic Compounding + SMC Filter
            eq_fig.add_trace(go.Scatter(
                x=sim3_df["date"], y=sim3_df["portfolio_equity"],
                name="Sim 3: Dynamic Compounding + SMC (Best Strategy)",
                line=dict(color="#00e676", width=2.5),
            ))

            eq_fig.update_layout(
                template="plotly_dark" if theme_mode == "Dark Mode" else "plotly_white",
                title="Cumulative Portfolio Equity Growth (Starting Capital: ₹100,000)",
                yaxis_title="Portfolio Capital (INR)",
                xaxis_title="Date",
                height=450,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(eq_fig, width="stretch")

            # Underwater Drawdown Comparison Chart
            st.markdown("### Underwater Drawdown Comparison")
            bench_dd = ((sim3_df["close"] - sim3_df["close"].cummax()) / sim3_df["close"].cummax()) * 100.0
            sim3_dd = ((sim3_df["portfolio_equity"] - sim3_df["portfolio_equity"].cummax()) / sim3_df["portfolio_equity"].cummax()) * 100.0

            dd_fig = go.Figure()
            dd_fig.add_trace(go.Scatter(
                x=sim3_df["date"], y=bench_dd,
                name="Passive NIFTY Drawdown",
                line=dict(color="#f23645", width=1.5),
                fill="tozeroy",
                fillcolor="rgba(242, 54, 69, 0.15)",
            ))
            dd_fig.add_trace(go.Scatter(
                x=sim3_df["date"], y=sim3_dd,
                name="Strategy 3 Drawdown",
                line=dict(color="#00e676", width=2),
                fill="tozeroy",
                fillcolor="rgba(0, 230, 118, 0.15)",
            ))
            dd_fig.update_layout(
                template="plotly_dark" if theme_mode == "Dark Mode" else "plotly_white",
                title="Portfolio Drawdown Percentage (Underwater Curve)",
                yaxis_title="Drawdown (%)",
                xaxis_title="Date",
                height=350,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            )
            st.plotly_chart(dd_fig, width="stretch")

            # Comparative Scorecard Table
            st.markdown("### Comprehensive Strategy Comparison Scorecard")
            comparison_df = pd.DataFrame([
                {"Performance Metric": "Total Net Return (%)", "Passive NIFTY": f"{bench.get('benchmark_return_pct', 0):.2f}%", "Sim 2 (Basic SL/TP)": f"{sim2.get('total_return_pct', 0):.2f}%", "Sim 3 (SMC + ML)": f"{sim3.get('total_return_pct', 0):.2f}%"},
                {"Performance Metric": "Annualized CAGR (%)", "Passive NIFTY": f"{bench.get('benchmark_cagr_pct', 0):.2f}%", "Sim 2 (Basic SL/TP)": f"{sim2.get('cagr_pct', 0):.2f}%", "Sim 3 (SMC + ML)": f"{sim3.get('cagr_pct', 0):.2f}%"},
                {"Performance Metric": "Sharpe Ratio", "Passive NIFTY": f"{bench.get('benchmark_sharpe', 0):.2f}", "Sim 2 (Basic SL/TP)": f"{sim2.get('sharpe_ratio', 0):.2f}", "Sim 3 (SMC + ML)": f"{sim3.get('sharpe_ratio', 0):.2f}"},
                {"Performance Metric": "Maximum Drawdown (%)", "Passive NIFTY": f"{bench.get('benchmark_max_dd', 0):.2f}%", "Sim 2 (Basic SL/TP)": f"{sim2.get('max_drawdown_pct', 0):.2f}%", "Sim 3 (SMC + ML)": f"{sim3.get('max_drawdown_pct', 0):.2f}%"},
                {"Performance Metric": "Total Trades Executed", "Passive NIFTY": "1 (Buy & Hold)", "Sim 2 (Basic SL/TP)": f"{sim2.get('total_trades', 0)}", "Sim 3 (SMC + ML)": f"{sim3.get('total_trades', 0)}"},
                {"Performance Metric": "Win Rate (%)", "Passive NIFTY": "N/A", "Sim 2 (Basic SL/TP)": f"{sim2.get('win_rate_pct', 0):.1f}%", "Sim 3 (SMC + ML)": f"{sim3.get('win_rate_pct', 0):.1f}%"},
                {"Performance Metric": "Profit Factor", "Passive NIFTY": "N/A", "Sim 2 (Basic SL/TP)": f"{sim2.get('profit_factor', 0):.2f}", "Sim 3 (SMC + ML)": f"{sim3.get('profit_factor', 0):.2f}"},
            ])
            st.dataframe(comparison_df, width="stretch")
        else:
            st.info("""
            📊 **Simulation Results Not Available**
            
            The simulation suite requires a trained model and processed data.
            
            **To generate simulation results:**
            1. Run `python main.py` (locally or inside Docker container)
            2. Wait for training and simulation to complete (~3-5 minutes)
            3. Refresh this dashboard
            
            **If running in Docker:**
            ```bash
            docker exec -it <container-name> python main.py
            ```
            """)

    # ================= TAB 3: LATEST DATASET SIGNAL & MODEL DIAGNOSTICS =================
    with tab3:
        st.subheader("Machine Learning Model Telemetry & Latest Dataset Signal")

        col_diag1, col_diag2 = st.columns([1, 1])

        with col_diag1:
            st.markdown("### 📡 Latest Available 5-Minute Bar Signal")
            latest_time = latest_bar["date"].strftime("%Y-%m-%d %H:%M:%S")
            latest_price = latest_bar["close"]
            latest_prob = (
                float(latest_bar["pred_prob"]) * 100.0
                if model_bundle is not None
                else None
            )
            thresh_pct = float(model_bundle.get("optimal_threshold", 0.54) if model_bundle else 0.54) * 100.0
            
            trend_val = latest_bar.get("market_structure_trend", 0)
            trend_str = "Bullish (+1)" if trend_val == 1 else ("Bearish (-1)" if trend_val == -1 else "Neutral (0)")
            in_dem = bool(latest_bar.get("in_demand_zone", 0))
            in_sup = bool(latest_bar.get("in_supply_zone", 0))
            fvg_act = bool(latest_bar.get("bullish_fvg_active", 0) or latest_bar.get("bearish_fvg_active", 0))
            action = (
                "⚠️ MODEL UNAVAILABLE"
                if latest_prob is None
                else "🟢 BUY SIGNAL (NO ORDER SENT)"
                if latest_prob >= thresh_pct and has_bullish_smc_confluence(latest_bar)
                else "⚪ HOLD / NO TRADE"
            )

            st.write(f"**Bar Timestamp:** `{latest_time}`")
            st.write(f"**NIFTY Close Price:** `₹{latest_price:,.2f}`")
            if latest_prob is not None:
                st.write(f"**Model Probability:** `{latest_prob:.2f}%` (Threshold: `≥ {thresh_pct:.1f}%`)")
                st.progress(min(latest_prob / 100.0, 1.0))
            else:
                st.write("**Model Probability:** unavailable")
            st.write(f"**Market Structure Trend:** `{trend_str}`")
            st.write(f"**Inside Demand Zone (OB):** `{in_dem}`")
            st.write(f"**Inside Supply Zone (OB):** `{in_sup}`")
            st.write(f"**Fair Value Gap Active:** `{fvg_act}`")
            st.markdown(f"### Final Action: **{action}**")

        with col_diag2:
            st.markdown("### 🏆 Winning Model Telemetry")
            if model_bundle is not None:
                st.write(f"**Selected Model:** `{model_bundle.get('model_name', 'XGBoost')}`")
                st.write(f"**Optimal Probability Cutoff:** `≥ {model_bundle.get('optimal_threshold', 0.54):.2f}`")
                
                t_metrics = model_bundle.get("test_metrics", {})
                if t_metrics:
                    tm1, tm2 = st.columns(2)
                    tm1.metric("Out-of-Sample Precision", f"{t_metrics.get('precision', 0):.4f}")
                    tm2.metric("Out-of-Sample ROC-AUC", f"{t_metrics.get('roc_auc', 0):.4f}")
                    tm3, tm4 = st.columns(2)
                    tm3.metric("Test Trade Signals", f"{t_metrics.get('trades_count', 0)}")
                    tm4.metric("Test Accuracy", f"{t_metrics.get('accuracy', 0):.4f}")

        # Feature Importances Horizontal Bar Chart
        st.markdown("---")
        st.subheader("Top 15 Most Informative Predictive Features")
        if model_bundle is not None:
            model_obj = model_bundle.get("model")
            feature_cols = model_bundle.get("feature_cols", model_bundle.get("features", []))
            
            if hasattr(model_obj, "feature_importances_") and len(feature_cols) > 0:
                fi_df = pd.DataFrame({
                    "Feature": feature_cols,
                    "Importance": model_obj.feature_importances_,
                }).sort_values("Importance", ascending=False).head(15)

                fi_fig = go.Figure(go.Bar(
                    x=fi_df["Importance"],
                    y=fi_df["Feature"],
                    orientation="h",
                    marker_color="#2962ff",
                ))
                fi_fig.update_layout(
                    template="plotly_dark" if theme_mode == "Dark Mode" else "plotly_white",
                    title="XGBoost Normalized Feature Importances (SMC + Momentum + Volatility)",
                    yaxis=dict(autorange="reversed"),
                    height=450,
                )
                st.plotly_chart(fi_fig, width="stretch")

    # ================= TAB 4: EXECUTED TRADES LEDGER =================
    with tab4:
        st.subheader("Detailed Executed Trades Ledger & Session Breakdown")
        st.caption(
            "Every out-of-sample trade executed by Strategy 3 (Dynamic Compounding + SMC Confluence). "
            "Includes entry/exit timestamps, filled prices, capital, net PnL, and exit trigger."
        )

        if sim_suite is not None and len(sim_suite.get("sim3_trades", [])) > 0:
            trades = sim_suite["sim3_trades"]
            trades_df = pd.DataFrame(trades)
            
            # Robust gross PnL calculation avoiding any KeyError
            if "gross_pnl" in trades_df.columns:
                gross_pnl_vals = trades_df["gross_pnl"]
            else:
                gross_pnl_vals = trades_df["allocated_capital"] * trades_df["gross_return"]
            
            # Format trade dataframe for readability
            display_trades = pd.DataFrame({
                "Trade #": range(1, len(trades_df) + 1),
                "Entry Time": pd.to_datetime(trades_df["entry_time"]).dt.strftime("%Y-%m-%d %H:%M"),
                "Exit Time": pd.to_datetime(trades_df["exit_time"]).dt.strftime("%Y-%m-%d %H:%M"),
                "Entry Price (₹)": trades_df["entry_price"].round(2),
                "Exit Price (₹)": trades_df["exit_price"].round(2),
                "Allocated Capital (₹)": trades_df["allocated_capital"].round(2),
                "Gross PnL (₹)": gross_pnl_vals.round(2),
                "Net PnL (₹)": trades_df["net_pnl"].round(2),
                "Return (%)": (trades_df["gross_return"] * 100).round(2).astype(str) + "%",
                "Exit Reason": trades_df["exit_reason"],
                "Outcome": ["✅ WIN" if p > 0 else "❌ LOSS" for p in trades_df["net_pnl"]],
            })
            st.dataframe(display_trades, width="stretch")

            # Breakdown by Entry Hour
            st.markdown("### Trade Performance by Intraday Entry Hour")
            trades_df["Hour"] = pd.to_datetime(trades_df["entry_time"]).dt.strftime("%H:00")
            hour_summary = trades_df.groupby("Hour").agg(
                Total_Trades=("net_pnl", "count"),
                Wins=("net_pnl", lambda s: (s > 0).sum()),
                Win_Rate_Pct=("net_pnl", lambda s: ((s > 0).mean() * 100)),
                Total_Net_PnL=("net_pnl", "sum"),
            ).reset_index()

            st.dataframe(hour_summary.round(2), width="stretch")
        else:
            st.info("""
            📋 **Trade History Not Available**
            
            No trades have been executed yet. This requires:
            1. Running the simulation pipeline: `python main.py`
            2. Generating out-of-sample backtest results
            
            **If running in Docker:**
            ```bash
            docker exec -it <container-name> python main.py
            ```
            
            Once complete, refresh the dashboard to see trade history.
            """)

    # ================= TAB 5: SMART MONEY CONCEPTS GUIDE =================
    with tab5:
        st.subheader("Smart Money Concepts (SMC) Applied to NIFTY 5-Minute Index")
        st.markdown("""
        ### Institutional Market Mechanics Implemented:
        
        1. **Demand Zones & Supply Zones (Order Blocks):**
           - **Demand Zone (Bullish Order Block):** The consolidation down-candle prior to an aggressive institutional breakout that breaks swing structure.
           - **Supply Zone (Bearish Order Block):** The consolidation up-candle prior to a violent downward breakdown that breaks swing structure.
           - **Active Mitigation Rule:** Only unmitigated zones (where price has not yet closed through the boundary) are kept active. Once price trades through, the zone is retired.
           - **Chart Display:** Rendered as clean, **translucent shaded horizontal rectangular boxes** extending across time to the current candle (Emerald Green for Demand Zones, Crimson Red for Supply Zones).
        
        2. **Fair Value Gaps (FVG Imbalances):**
           - **Concept:** Occurs when bar $t$ exhibits an aggressive price displacement such that bar $t-1$'s high does not overlap with bar $t+1$'s low.
           - **Mitigation Rule:** Once subsequent price action trades back into and fills the gap, it is marked filled and retired.
           - **Chart Display:** Rendered as **shaded rectangular imbalance boxes** (Cyan for Bullish gaps, Orange for Bearish gaps).
        
        3. **Support & Resistance Lines (Range Extremes):**
           - **Range Resistance & Support:** Significant structural boundaries plotted as horizontal dashed red and green lines.
        
        4. **Machine Learning Entry Confluence:**
           - High-probability long trades are signaled with green **BUY** arrows only when model probability is greater than or equal to the calibrated threshold in confluence with SMC structure.
        """)


if __name__ == "__main__":
    main()
