"""
Master Command-Line Pipeline Runner.
Orchestrates the complete end-to-end algorithmic trading system:
1. Ingestion: Reads/resamples raw NIFTY 5-minute data (or live fallback)
2. Transformation: Generates Smart Money Concepts (SMC) + technical indicators
3. Training: Trains and tunes DecisionTree, RandomForest, and XGBoost models
4. Simulation: Executes exact row-by-row capital reinvestment backtest vs benchmark
5. Inference: Generates signals and trade recommendations on the latest available market data
"""

import argparse
import sys
from datetime import datetime
import pandas as pd
import joblib

from scripts.config import config
from scripts.data_repo import get_nifty_5m_data
from scripts.transform import build_unified_dataset, split_train_val_test
from scripts.train import train_and_save_pipeline
from scripts.simulate import run_full_simulation_suite
from scripts.smc_features import has_bullish_smc_confluence


def run_pipeline(force_recompute: bool = False, force_retrain: bool = False) -> None:
    print("\n" + "=" * 70)
    print("   NIFTY 5-MINUTE SMC + ML END-TO-END TRADING SYSTEM")
    print(f"   Execution Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    # Step 1: Ingestion & Feature Engineering
    print("\n[Step 1/4] Data Ingestion & Smart Money Concepts Transformation...")
    df = build_unified_dataset(force_recompute=force_recompute)
    print(f"  -> Unified dataset ready with {len(df):,} bars and {df.shape[1]} columns.")
    
    # Step 2: Model Training & Decision Rule Optimization
    print("\n[Step 2/4] Machine Learning Training & Decision Rule Tuning...")
    artifact = train_and_save_pipeline(force_retrain=force_retrain)
    winning_model_name = artifact["model_name"]
    best_threshold = artifact["optimal_threshold"]
    test_metrics = artifact["test_metrics"]
    print(f"  -> Winning Model: {winning_model_name} with Cutoff >= {best_threshold:.2f}")
    print(f"  -> Out-of-sample Test Precision: {test_metrics['precision']:.4f} "
          f"| ROC-AUC: {test_metrics['roc_auc']:.4f}")

    # Step 3: Realistic Trading Simulation vs Benchmark
    print("\n[Step 3/4] Multi-Strategy Backtesting & Benchmark Comparison...")
    sim_results = run_full_simulation_suite()
    sim3 = sim_results["sim3_metrics"]
    bench = sim_results["benchmark_metrics"]
    
    # Step 4: Signal inference on the latest bar in the available dataset
    print("\n[Step 4/4] Latest Dataset Bar Signal Analysis...")
    latest_bar = df.iloc[-1]
    feature_cols = artifact["feature_cols"]
    model = artifact["model"]
    
    latest_features = pd.DataFrame([latest_bar[feature_cols]])
    latest_prob = float(model.predict_proba(latest_features)[0, 1])
    
    smc_confluence = has_bullish_smc_confluence(latest_bar)
    
    trade_signal = (latest_prob >= best_threshold) and smc_confluence
    
    print("\n" + "-" * 55)
    print("             LATEST BAR SIGNAL DIAGNOSTIC")
    print("-" * 55)
    print(f" Bar Timestamp:       {latest_bar['date']}")
    print(f" NIFTY Index Close:   {latest_bar['close']:.2f}")
    print(f" Model Probability:   {latest_prob * 100:.2f}% (Threshold: >= {best_threshold * 100:.1f}%)")
    structure = latest_bar.get("market_structure_trend", 0)
    structure_label = "Bullish (+1)" if structure == 1 else "Bearish (-1)" if structure == -1 else "Neutral (0)"
    print(f" Market Structure:    {structure_label}")
    print(f" In Demand Zone:      {bool(latest_bar.get('in_demand_zone', 0))}")
    print(f" In Supply Zone:      {bool(latest_bar.get('in_supply_zone', 0))}")
    print(f" FVG Active:          {bool(latest_bar.get('bullish_fvg_active', 0))}")
    print(f" SIGNAL:              {'BUY SIGNAL (NO ORDER SENT)' if trade_signal else 'HOLD / NO TRADE'}")
    print("-" * 55)
    print(f"\nPipeline execution successfully completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NIFTY 5m SMC Trading System CLI")
    parser.add_argument("--recompute-data", action="store_true", help="Force recomputing feature dataset")
    parser.add_argument("--retrain", action="store_true", help="Force retraining machine learning models")
    args = parser.parse_args()
    
    run_pipeline(force_recompute=args.recompute_data, force_retrain=args.retrain)

