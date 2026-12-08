"""
Machine Learning Training & Decision Rule Optimization Module.
Implements:
1. DecisionTreeClassifier (Lecture baseline with max_depth search)
2. RandomForestClassifier (Lecture model with ensemble tuning)
3. XGBoostClassifier (Advanced model beyond lecture)
4. Custom probability decision rule threshold optimization for higher precision
5. Feature importance analysis & artifact serialization
"""

import os
from pathlib import Path
from typing import Dict, Tuple, Any
import joblib
import pandas as pd
import numpy as np

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, accuracy_score,
    roc_auc_score, classification_report, confusion_matrix
)
from xgboost import XGBClassifier

from scripts.config import config
from scripts.transform import build_unified_dataset, split_train_val_test, get_feature_sets


def prepare_features_and_labels(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, list]:
    """
    Isolates feature matrices (X) and target labels (y) based on defined feature sets.
    Drops forward metadata to strictly prevent lookahead bias.
    """
    f_sets = get_feature_sets()
    all_features = [f for f in (f_sets["SMC_FEATURES"] + f_sets["NUMERIC_FEATURES"] + f_sets["DUMMIES"])
                    if f in train_df.columns]
    # Remove duplicates preserving order
    feature_cols = list(dict.fromkeys(all_features))
    
    target_col = "target_positive"
    
    X_train = train_df[feature_cols].copy()
    y_train = train_df[target_col].astype(int)
    
    X_val = val_df[feature_cols].copy()
    y_val = val_df[target_col].astype(int)
    
    X_test = test_df[feature_cols].copy()
    y_test = test_df[target_col].astype(int)
    
    return X_train, y_train, X_val, y_val, X_test, y_test, feature_cols


def tune_decision_tree(X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series) -> DecisionTreeClassifier:
    """
    Hyperparameter grid search for Decision Tree depth optimization (depth 4 to 12).
    Selects the depth delivering highest validation precision.
    """
    best_dt = None
    best_precision = -1.0
    best_depth = 4
    
    print("\n--- Tuning Decision Tree Depth ---")
    for depth in [4, 6, 8, 10, 12]:
        dt = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=30, random_state=42)
        dt.fit(X_train, y_train)
        val_preds = dt.predict(X_val)
        prec = precision_score(y_val, val_preds, zero_division=0)
        acc = accuracy_score(y_val, val_preds)
        print(f" Depth {depth:2d} -> Validation Precision: {prec:.4f}, Accuracy: {acc:.4f}")
        if prec > best_precision:
            best_precision = prec
            best_depth = depth
            best_dt = dt
            
    print(f"Selected Best Decision Tree: Depth = {best_depth} (Val Precision: {best_precision:.4f})")
    return best_dt


def tune_random_forest(X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series) -> RandomForestClassifier:
    """
    Hyperparameter grid search for Random Forest (estimators & depth).
    """
    best_rf = None
    best_precision = -1.0
    best_params = {}
    
    print("\n--- Tuning Random Forest Ensemble ---")
    for n_est in [50, 100]:
        for depth in [6, 10]:
            rf = RandomForestClassifier(
                n_estimators=n_est,
                max_depth=depth,
                min_samples_split=20,
                min_samples_leaf=15,
                random_state=42,
                n_jobs=-1
            )
            rf.fit(X_train, y_train)
            val_preds = rf.predict(X_val)
            prec = precision_score(y_val, val_preds, zero_division=0)
            acc = accuracy_score(y_val, val_preds)
            print(f" Estimators: {n_est:3d}, Depth: {depth:2d} -> Val Precision: {prec:.4f}, Accuracy: {acc:.4f}")
            if prec > best_precision:
                best_precision = prec
                best_rf = rf
                best_params = {"n_estimators": n_est, "max_depth": depth}
                
    print(f"Selected Best Random Forest: {best_params} (Val Precision: {best_precision:.4f})")
    return best_rf


def tune_xgboost(X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series) -> XGBClassifier:
    """
    Hyperparameter grid search for XGBoost gradient boosted trees.
    """
    best_xgb = None
    best_precision = -1.0
    best_params = {}
    
    print("\n--- Tuning XGBoost Classifier ---")
    for lr in [0.03, 0.08]:
        for depth in [4, 6]:
            xgb = XGBClassifier(
                n_estimators=100,
                learning_rate=lr,
                max_depth=depth,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1
            )
            xgb.fit(X_train, y_train)
            val_preds = xgb.predict(X_val)
            prec = precision_score(y_val, val_preds, zero_division=0)
            acc = accuracy_score(y_val, val_preds)
            print(f" LR: {lr:.2f}, Depth: {depth:2d} -> Val Precision: {prec:.4f}, Accuracy: {acc:.4f}")
            if prec > best_precision:
                best_precision = prec
                best_xgb = xgb
                best_params = {"learning_rate": lr, "max_depth": depth}
                
    print(f"Selected Best XGBoost: {best_params} (Val Precision: {best_precision:.4f})")
    return best_xgb


def optimize_probability_threshold(
    model: Any, X_val: pd.DataFrame, y_val: pd.Series
) -> Tuple[float, float, int]:
    """
    Searches probability cutoff thresholds (0.20 to 0.65) to construct
    custom decision rules on target higher probability events.
    Balances precision against a viable minimum number of trades.
    """
    val_probs = model.predict_proba(X_val)[:, 1]
    
    best_threshold = 0.30
    best_precision = -1.0
    best_trade_count = 0
    
    print("\n--- Optimizing Probability Decision Rule ---")
    for threshold in np.arange(0.20, 0.65, 0.02):
        preds = (val_probs >= threshold).astype(int)
        trade_count = int(preds.sum())
        # Ensure at least 15 trades in validation month to prevent statistical starvation
        if trade_count < 15:
            continue
        prec = precision_score(y_val, preds, zero_division=0)
        print(f" Threshold >= {threshold:.2f} -> Trades: {trade_count:4d}, Precision: {prec:.4f}")
        if prec > best_precision:
            best_precision = prec
            best_threshold = float(threshold)
            best_trade_count = trade_count
            
    print(f"Optimal Decision Rule Threshold: >= {best_threshold:.2f} (Precision: {best_precision:.4f}, Trades: {best_trade_count})")
    return best_threshold, best_precision, best_trade_count


def evaluate_model_comprehensive(
    model: Any, X_test: pd.DataFrame, y_test: pd.Series, threshold: float = 0.50
) -> Dict[str, float]:
    """
    Computes full out-of-sample performance metrics on unseen test set:
    Precision, Recall, Accuracy, ROC-AUC, and trade frequency.
    """
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= threshold).astype(int)
    
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    acc = accuracy_score(y_test, preds)
    roc = roc_auc_score(y_test, probs)
    
    return {
        "precision": prec,
        "recall": rec,
        "accuracy": acc,
        "roc_auc": roc,
        "trades_count": int(preds.sum()),
        "trade_rate_pct": float(preds.mean() * 100)
    }


def select_winning_model(validation_metrics: Dict[str, Dict[str, float]]) -> str:
    """Select the model using validation ROC-AUC, breaking ties by precision."""
    return max(
        validation_metrics,
        key=lambda name: (
            validation_metrics[name]["roc_auc"],
            validation_metrics[name]["precision"],
        ),
    )


def train_and_save_pipeline(force_retrain: bool = False) -> Dict[str, Any]:
    """
    End-to-end training pipeline:
    1. Loads unified dataset & splits into train/val/test.
    2. Tunes DecisionTree, RandomForest, and XGBoost.
    3. Optimizes decision rule probability threshold on validation set.
    4. Evaluates all models on out-of-sample test set.
    5. Saves winning model and metadata to models/ directory.
    """
    model_dir = config.models_dir
    model_dir.mkdir(parents=True, exist_ok=True)
    model_save_path = model_dir / "best_trading_model.joblib"
    
    if not force_retrain and model_save_path.exists():
        print(f"Loading existing model pipeline from {model_save_path}...")
        return joblib.load(model_save_path)

    df = build_unified_dataset()
    train_df, val_df, test_df = split_train_val_test(df)
    
    X_train, y_train, X_val, y_val, X_test, y_test, feature_cols = prepare_features_and_labels(
        train_df, val_df, test_df
    )
    
    # Train and tune the 3 model families
    dt_model = tune_decision_tree(X_train, y_train, X_val, y_val)
    rf_model = tune_random_forest(X_train, y_train, X_val, y_val)
    xgb_model = tune_xgboost(X_train, y_train, X_val, y_val)
    
    models = {
        "DecisionTree": dt_model,
        "RandomForest": rf_model,
        "XGBoost": xgb_model
    }
    
    validation_metrics = {
        name: evaluate_model_comprehensive(model, X_val, y_val, threshold=0.50)
        for name, model in models.items()
    }
    winning_model_name = select_winning_model(validation_metrics)
    winning_model = models[winning_model_name]

    results = {}
    print("\n=== Out-of-Sample Test Evaluation (Default 0.50 Threshold) ===")
    for name, m in models.items():
        metrics = evaluate_model_comprehensive(m, X_test, y_test, threshold=0.50)
        results[name] = metrics
        print(f" {name:12s} | Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f} | "
              f"ROC-AUC: {metrics['roc_auc']:.4f} | Trades: {metrics['trades_count']}")

    # Custom decision rule threshold optimization
    best_thresh, best_prec, _ = optimize_probability_threshold(winning_model, X_val, y_val)
    
    # Evaluate winning model with the custom threshold on out-of-sample test
    test_metrics_optimized = evaluate_model_comprehensive(winning_model, X_test, y_test, threshold=best_thresh)
    print(f"\n=== Winning Model ({winning_model_name}) with Custom Threshold >= {best_thresh:.2f} ===")
    print(f" Test Precision: {test_metrics_optimized['precision']:.4f} "
          f"(vs Baseline {results[winning_model_name]['precision']:.4f})")
    print(f" Test Trades:    {test_metrics_optimized['trades_count']} "
          f"({test_metrics_optimized['trade_rate_pct']:.1f}% of total test bars)")
    print(f" Test ROC-AUC:   {test_metrics_optimized['roc_auc']:.4f}")

    # Feature importances
    if hasattr(winning_model, "feature_importances_"):
        fi_series = pd.Series(winning_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
        print("\nTop 10 Feature Importances:")
        for feat, imp in fi_series.head(10).items():
            print(f"  {feat:25s}: {imp:.4f}")
    else:
        fi_series = pd.Series(dtype=float)

    pipeline_artifact = {
        "model": winning_model,
        "model_name": winning_model_name,
        "all_models": models,
        "feature_cols": feature_cols,
        "optimal_threshold": best_thresh,
        "test_metrics": test_metrics_optimized,
        "feature_importances": fi_series
    }
    
    joblib.dump(pipeline_artifact, model_save_path)
    print(f"\nModel artifact saved to {model_save_path}")
    return pipeline_artifact


if __name__ == "__main__":
    train_and_save_pipeline(force_retrain=True)
