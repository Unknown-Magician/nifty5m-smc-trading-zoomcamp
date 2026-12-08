"""
Realistic Algorithmic Trading Simulator Module.
Implements:
1. Vectorized simulation baseline (sim1_)
2. Exact row-by-row simulation with Stop-Loss & Take-Profit (sim2_)
3. Advanced dynamic compounding simulation with SMC confluence & conviction sizing (sim3_)
4. Institutional analytics: CAGR, Sharpe Ratio, Sortino Ratio, Max Drawdown vs Benchmark
5. Diagnostic error analysis across intraday hours and market sessions
"""

import math
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
import joblib

from scripts.config import config
from scripts.transform import build_unified_dataset, split_train_val_test, get_feature_sets
from scripts.smc_features import has_bullish_smc_confluence


def run_vectorized_simulation(
    df: pd.DataFrame, probs: np.ndarray, threshold: float = 0.54, trade_size: float = 10_000.0
) -> pd.DataFrame:
    """
    Simulation 1 (Vectorized Baseline):
    Fast vector calculation: invests fixed trade_size on every bar where prob >= threshold.
    Holds for forward_prediction_bars (15 minutes). Deducts round-trip brokerage friction.
    """
    sim = df.copy()
    sim["model_prob"] = probs
    sim["sim1_signal"] = (sim["model_prob"] >= threshold).astype(int)
    
    # Forward return over holding period
    sim["sim1_gross_pnl"] = sim["sim1_signal"] * trade_size * sim["forward_return"]
    sim["sim1_fees"] = sim["sim1_signal"] * trade_size * config.brokerage_fee_pct
    sim["sim1_net_pnl"] = sim["sim1_gross_pnl"] - sim["sim1_fees"]
    sim["sim1_cumulative_pnl"] = sim["sim1_net_pnl"].cumsum()
    
    return sim


def run_exact_compounding_simulation(
    df: pd.DataFrame,
    probs: np.ndarray,
    threshold: float = 0.54,
    use_smc_filter: bool = True,
    use_conviction_sizing: bool = True,
    stop_loss_pct: float = None,
    take_profit_pct: float = None,
    initial_capital: float = None,
    max_concurrent: int = None
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], Dict[str, float]]:
    """
    Simulation 2 & 3 (Exact Row-by-Row Simulation with Capital Reinvestment):
    - Reinvests capital gains continuously to compound returns.
    - Limits exposure to max_concurrent positions.
    - Evaluates Stop-Loss and Take-Profit intra-holding window using forward bar extremes.
    - Incorporates SMC confluence filter (Order Block / Liquidity Sweep / Market Structure).
    - Scales bet size according to model prediction confidence.
    """
    sl_pct = stop_loss_pct if stop_loss_pct is not None else config.stop_loss_pct
    tp_pct = take_profit_pct if take_profit_pct is not None else config.take_profit_pct
    capital = initial_capital if initial_capital is not None else config.initial_capital
    max_trades = max_concurrent if max_concurrent is not None else config.max_concurrent_trades
    fee_rate = config.brokerage_fee_pct
    
    df_sim = df.copy().reset_index(drop=True)
    df_sim["model_prob"] = probs
    session_dates = pd.to_datetime(df_sim["date"]).dt.date
    
    # State tracking
    cash_balance = capital
    active_trades = []  # list of open trade dicts
    closed_trades = []
    
    equity_curve = []
    signals_series = []
    
    for i, row in df_sim.iterrows():
        current_time = row["date"]
        current_close = row["close"]
        prob = row["model_prob"]
        
        # 1. Check and exit existing active trades
        retained_trades = []
        for trade in active_trades:
            bars_held = i - trade["entry_index"]
            entry_price = trade["entry_price"]
            allocated_capital = trade["allocated_capital"]
            
            # Check price extremes during this bar
            bar_high = row["high"]
            bar_low = row["low"]
            
            exit_triggered = False
            exit_reason = ""
            exit_price = current_close
            
            # Check Stop-Loss
            if (bar_low - entry_price) / entry_price <= -sl_pct:
                exit_triggered = True
                exit_reason = "STOP_LOSS"
                exit_price = entry_price * (1.0 - sl_pct)
            # Check Take-Profit
            elif (bar_high - entry_price) / entry_price >= tp_pct:
                exit_triggered = True
                exit_reason = "TAKE_PROFIT"
                exit_price = entry_price * (1.0 + tp_pct)
            # Check Holding Time Expiration (3 bars = 15 mins)
            elif bars_held >= config.forward_prediction_bars:
                exit_triggered = True
                exit_reason = "TIME_EXPIRY"
                exit_price = current_close
            elif i == len(df_sim) - 1 or session_dates.iloc[i + 1] != session_dates.iloc[i]:
                exit_triggered = True
                exit_reason = "SESSION_CLOSE"
                exit_price = current_close
                
            if exit_triggered:
                gross_return = (exit_price - entry_price) / entry_price
                gross_pnl = allocated_capital * gross_return
                exit_fee = allocated_capital * (fee_rate / 2.0)
                entry_fee = trade["entry_fee"]
                net_pnl = gross_pnl - entry_fee - exit_fee
                
                cash_balance += allocated_capital + gross_pnl - exit_fee
                
                closed_trades.append({
                    "entry_time": trade["entry_time"],
                    "exit_time": current_time,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "allocated_capital": allocated_capital,
                    "gross_pnl": gross_pnl,
                    "gross_return": gross_return,
                    "net_pnl": net_pnl,
                    "exit_reason": exit_reason,
                    "prob": trade["prob"]
                })
            else:
                retained_trades.append(trade)
                
        active_trades = retained_trades
        
        # 2. Check entry criteria for new trade
        # Raw model trigger
        model_signal = prob >= threshold
        
        # SMC Confluence condition:
        # Bullish Market Structure OR Inside Demand Zone OR Liquidity Sweep of PDL
        if use_smc_filter:
            smc_confluence = has_bullish_smc_confluence(row)
            trade_trigger = model_signal and smc_confluence
        else:
            trade_trigger = model_signal
            
        # Avoid new entries in final 15 minutes of the day (no intraday overnight risk)
        time_of_day = pd.to_datetime(current_time).time()
        is_closing_window = time_of_day >= pd.to_datetime("15:15").time()
        if is_closing_window:
            trade_trigger = False
        horizon_end = i + config.forward_prediction_bars
        if (
            horizon_end >= len(df_sim)
            or session_dates.iloc[horizon_end] != session_dates.iloc[i]
        ):
            trade_trigger = False
            
        signals_series.append(1 if trade_trigger else 0)
        
        # 3. Size and execute new trade if capital and slots are available
        if trade_trigger and (len(active_trades) < max_trades) and (cash_balance > 1_000):
            # Conviction sizing: Scale position with model confidence
            if use_conviction_sizing:
                confidence_weight = (prob - threshold) / (1.0 - threshold + 1e-6)
                # Sizing between 15% and 35% of current cash
                size_pct = 0.15 + (0.20 * min(max(confidence_weight, 0.0), 1.0))
            else:
                size_pct = config.capital_per_trade_pct
                
            available_cash_slot = cash_balance / (max_trades - len(active_trades))
            trade_capital = min(cash_balance * size_pct, available_cash_slot)
            
            # Deduct entry fee
            entry_fee = trade_capital * (fee_rate / 2.0)
            cash_balance -= (trade_capital + entry_fee)
            
            active_trades.append({
                "entry_index": i,
                "entry_time": current_time,
                "entry_price": current_close,
                "allocated_capital": trade_capital,
                "entry_fee": entry_fee,
                "prob": prob
            })
            
        unrealized_pnl = sum(
            trade["allocated_capital"] *
            (current_close - trade["entry_price"]) / trade["entry_price"]
            for trade in active_trades
        )
        current_equity = (
            cash_balance
            + sum(t["allocated_capital"] for t in active_trades)
            + unrealized_pnl
        )
        equity_curve.append(current_equity)

    df_sim["sim_signal"] = signals_series
    df_sim["portfolio_equity"] = equity_curve
    
    # Performance summary metrics
    initial_val = capital
    final_val = equity_curve[-1]
    total_return_pct = ((final_val - initial_val) / initial_val) * 100.0
    
    # Calculate CAGR
    total_bars = len(df_sim)
    trading_days = total_bars / 75.0  # 75 5-minute bars per 6.25-hour Indian trading session
    years = max(trading_days / 252.0, 0.05)
    cagr_pct = ((final_val / initial_val) ** (1.0 / years) - 1.0) * 100.0 if final_val > 0 else -100.0
    
    # Daily returns for Sharpe Ratio
    daily_equity = df_sim.groupby(pd.to_datetime(df_sim["date"]).dt.date)["portfolio_equity"].last()
    daily_returns = daily_equity.pct_change().dropna()
    
    mean_ret = daily_returns.mean()
    std_ret = daily_returns.std()
    sharpe_ratio = (mean_ret / (std_ret + 1e-9)) * math.sqrt(252) if std_ret > 0 else 0.0
    
    # Downside deviation for Sortino Ratio
    downside_ret = daily_returns[daily_returns < 0]
    downside_std = downside_ret.std()
    sortino_ratio = (mean_ret / (downside_std + 1e-9)) * math.sqrt(252) if downside_std > 0 else 0.0
    
    # Maximum Drawdown
    equity_series = pd.Series(equity_curve)
    peak = equity_series.cummax()
    drawdown = (equity_series - peak) / peak
    max_drawdown_pct = float(drawdown.min() * 100.0)
    
    # Trade statistics
    n_trades = len(closed_trades)
    if n_trades > 0:
        trades_df = pd.DataFrame(closed_trades)
        win_trades = trades_df[trades_df["net_pnl"] > 0]
        loss_trades = trades_df[trades_df["net_pnl"] < 0]
        win_rate = (len(win_trades) / n_trades) * 100.0
        gross_profit = win_trades["net_pnl"].sum()
        gross_loss = abs(loss_trades["net_pnl"].sum())
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else 999.0
        avg_trade_pnl = trades_df["net_pnl"].mean()
    else:
        win_rate = 0.0
        profit_factor = 0.0
        avg_trade_pnl = 0.0

    metrics = {
        "initial_capital": initial_val,
        "final_capital": final_val,
        "total_return_pct": total_return_pct,
        "cagr_pct": cagr_pct,
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "max_drawdown_pct": max_drawdown_pct,
        "total_trades": n_trades,
        "win_rate_pct": win_rate,
        "profit_factor": profit_factor,
        "avg_trade_pnl": avg_trade_pnl
    }
    
    return df_sim, closed_trades, metrics


def compute_benchmark_performance(df: pd.DataFrame, initial_capital: float = 100_000.0) -> Dict[str, float]:
    """
    Computes passive Buy-and-Hold benchmark metrics for NIFTY 50 over identical window.
    """
    prices = df["close"].values
    ret_pct = ((prices[-1] - prices[0]) / prices[0]) * 100.0
    
    total_bars = len(df)
    trading_days = total_bars / 75.0
    years = max(trading_days / 252.0, 0.05)
    cagr_pct = ((prices[-1] / prices[0]) ** (1.0 / years) - 1.0) * 100.0
    
    # Daily returns
    daily_close = df.groupby(pd.to_datetime(df["date"]).dt.date)["close"].last()
    daily_ret = daily_close.pct_change().dropna()
    sharpe = (daily_ret.mean() / (daily_ret.std() + 1e-9)) * math.sqrt(252)
    
    # Max Drawdown
    cum_max = np.maximum.accumulate(prices)
    dd = (prices - cum_max) / cum_max
    max_dd = float(dd.min() * 100.0)
    
    return {
        "benchmark_return_pct": ret_pct,
        "benchmark_cagr_pct": cagr_pct,
        "benchmark_sharpe": sharpe,
        "benchmark_max_dd": max_dd
    }


def run_full_simulation_suite() -> Dict[str, Any]:
    """
    Runs all 3 strategies and prints the comparative scorecard vs Benchmark.
    """
    # Load model and dataset
    artifact = joblib.load(config.models_dir / "best_trading_model.joblib")
    model = artifact["model"]
    feature_cols = artifact["feature_cols"]
    threshold = artifact["optimal_threshold"]
    
    df = build_unified_dataset()
    _, _, test_df = split_train_val_test(df)
    
    test_probs = model.predict_proba(test_df[feature_cols])[:, 1]
    
    # Strategy 1: Vectorized Baseline
    sim1_df = run_vectorized_simulation(test_df, test_probs, threshold=threshold)
    sim1_total_pnl = sim1_df["sim1_net_pnl"].sum()
    
    # Strategy 2: Exact row-by-row with Stop-Loss & Take-Profit (No SMC filter)
    sim2_df, sim2_trades, sim2_metrics = run_exact_compounding_simulation(
        test_df, test_probs, threshold=threshold, use_smc_filter=False, use_conviction_sizing=False
    )
    
    # Strategy 3: Dynamic Compounding with SMC Confluence & Conviction Sizing (Best Strategy)
    sim3_df, sim3_trades, sim3_metrics = run_exact_compounding_simulation(
        test_df, test_probs, threshold=threshold, use_smc_filter=True, use_conviction_sizing=True
    )
    
    # Benchmark
    benchmark_metrics = compute_benchmark_performance(test_df)
    
    print("\n" + "=" * 68)
    print("        COMPREHENSIVE TRADING STRATEGY COMPARISON SCORECARD")
    print("=" * 68)
    print(f"{'Performance Metric':<28} | {'Passive NIFTY':<14} | {'Sim 2 (Basic)':<14} | {'Sim 3 (SMC+ML)':<14}")
    print("-" * 68)
    print(f"{'Total Return (%)':<28} | {benchmark_metrics['benchmark_return_pct']:>13.2f}% | {sim2_metrics['total_return_pct']:>13.2f}% | {sim3_metrics['total_return_pct']:>13.2f}%")
    print(f"{'Annualized CAGR (%)':<28} | {benchmark_metrics['benchmark_cagr_pct']:>13.2f}% | {sim2_metrics['cagr_pct']:>13.2f}% | {sim3_metrics['cagr_pct']:>13.2f}%")
    print(f"{'Sharpe Ratio':<28} | {benchmark_metrics['benchmark_sharpe']:>14.2f} | {sim2_metrics['sharpe_ratio']:>14.2f} | {sim3_metrics['sharpe_ratio']:>14.2f}")
    print(f"{'Sortino Ratio':<28} | {'N/A':>14} | {sim2_metrics['sortino_ratio']:>14.2f} | {sim3_metrics['sortino_ratio']:>14.2f}")
    print(f"{'Maximum Drawdown (%)':<28} | {benchmark_metrics['benchmark_max_dd']:>13.2f}% | {sim2_metrics['max_drawdown_pct']:>13.2f}% | {sim3_metrics['max_drawdown_pct']:>13.2f}%")
    print(f"{'Total Trades Executed':<28} | {'1 (Buy&Hold)':>14} | {sim2_metrics['total_trades']:>14d} | {sim3_metrics['total_trades']:>14d}")
    print(f"{'Win Rate (%)':<28} | {'N/A':>14} | {sim2_metrics['win_rate_pct']:>13.1f}% | {sim3_metrics['win_rate_pct']:>13.1f}%")
    print(f"{'Profit Factor':<28} | {'N/A':>14} | {sim2_metrics['profit_factor']:>14.2f} | {sim3_metrics['profit_factor']:>14.2f}")
    print("=" * 68)
    
    # Exploratory diagnostics on trades
    if len(sim3_trades) > 0:
        trades_df = pd.DataFrame(sim3_trades)
        trades_df["hour"] = pd.to_datetime(trades_df["entry_time"]).dt.hour
        print("\n--- Strategy 3 Win Rate by Entry Hour ---")
        for hr, grp in trades_df.groupby("hour"):
            hr_win_rate = (grp["net_pnl"] > 0).mean() * 100.0
            print(f" Hour {hr:02d}:00 - {len(grp):2d} trades | Win Rate: {hr_win_rate:5.1f}% | Net PnL: INR {grp['net_pnl'].sum():8.2f}")

    return {
        "sim1_df": sim1_df,
        "sim2_metrics": sim2_metrics,
        "sim3_metrics": sim3_metrics,
        "benchmark_metrics": benchmark_metrics,
        "sim3_df": sim3_df,
        "sim3_trades": sim3_trades
    }


if __name__ == "__main__":
    run_full_simulation_suite()

