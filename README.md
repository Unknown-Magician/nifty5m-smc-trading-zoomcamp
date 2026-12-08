# NIFTY 5-Minute Algorithmic Trading Strategy: Smart Money Concepts (SMC) & Machine Learning

**End-to-End Algorithmic Trading System for the Indian Equity Benchmark (NSE NIFTY 50)**  
*Capstone Project for the DataTalksClub Stock Markets Analytics Zoomcamp*

---

## 1. Problem Description

### Context & Objective
Most traditional retail trading algorithms rely on lagging technical indicators (like basic moving averages or RSI crossovers) on daily timeframes, which often suffer from severe drawdown and whipsaws in fast-moving intraday markets. 

This project designs, trains, and simulates an **end-to-end institutional algorithmic trading strategy** operating on **5-minute intraday bars of the Indian benchmark index (NSE NIFTY 50)**. The strategy bridges quantitative institutional price action with machine learning by converting **Smart Money Concepts (SMC)**—such as Order Blocks (Supply & Demand zones), Fair Value Gaps (FVG), Market Structure Breaks (BOS/CHoCH), and Liquidity Sweeps—into mathematical features.

### Problem Definition (Beyond Standard Course Setup)
* **New Asset Class & Exchange:** Focuses on the **Indian Market (NSE)** rather than US daily equities.
* **Intraday Granularity:** Trades on **5-minute bars** (75 bars per session, 09:15 to 15:30 IST) rather than 30-day holding periods.
* **Prediction Target:** Forecasts 15-minute forward return jumps ($\ge +0.15\%$) to capitalize on high-probability intraday expansions while clearing transaction costs.
* **SMC Confluence Engine:** Combines probabilistic machine learning classification with structural price action confirmation.

---

## 2. Data Sources

### Primary Dataset: Institutional 1-Minute NSE/BSE Market Data
* **Source:** Extracted from `1masterdfORG.parquet` containing **39,307,445 records** across 1,689 Indian equity, index, and derivative symbols.
* **Original dataset:** [Download `1masterdfORG.parquet` from MEGA](https://mega.nz/file/gwYVET5B#6_WN5dFDZVKtyGOnR7pnvelir3RoX7QxnjyCuDZVCTw). This externally hosted file is optional; check the host's terms and your rights to download and use it.
* **Symbol Filter:** `NSE:NIFTY50-INDEX` (153,255 raw 1-minute bars spanning January 1, 2024 to August 29, 2024).
* **Resampling:** Resampled into **12,267 pristine 5-minute OHLC bars** aligned with regular exchange trading hours (09:15 to 15:30 IST).
* **Dual-Regime Fallback:** When neither the local master parquet nor a cached 5-minute dataset is available, `scripts/data_repo.py` automatically falls back to live Yahoo Finance (`^NSEI`) API fetching.

### 20+ Engineered Feature Descriptions
| Feature Name | Category | Description |
| :--- | :--- | :--- |
| `dist_to_demand_zone` | SMC | Normalized percentage distance from current price to the nearest active Bullish Order Block. |
| `dist_to_supply_zone` | SMC | Normalized distance to the nearest active Bearish Order Block (Supply Zone). |
| `in_demand_zone` | SMC | Binary flag (1 if current bar's range touches or mitigates a demand zone, else 0). |
| `in_supply_zone` | SMC | Binary flag (1 if current bar's range touches or mitigates a supply zone, else 0). |
| `bullish_fvg_active` | SMC | 1 if an unfilled bullish 3-bar Fair Value Gap imbalance exists below current price. |
| `bearish_fvg_active` | SMC | 1 if an unfilled bearish 3-bar Fair Value Gap imbalance exists above current price. |
| `fvg_size_pct` | SMC | Magnitude of the imbalance gap as a percentage of index price. |
| `market_structure_trend` | SMC | Trend regime (+1 for higher highs/higher lows BOS, -1 for lower lows BOS). |
| `bars_since_bos` | SMC | Time decay counter measuring bars elapsed since the last structural break. |
| `dist_to_pdh` | Liquidity | Normalized distance to Previous Day's High (PDH). |
| `dist_to_pdl` | Liquidity | Normalized distance to Previous Day's Low (PDL). |
| `liquidity_sweep_pdh` | Liquidity | 1 if price wicked above PDH (stop hunt) but closed back inside the range. |
| `liquidity_sweep_pdl` | Liquidity | 1 if price wicked below PDL (liquidity grab) but closed back above it. |
| `or_high_dist` | Session | Distance to the 30-minute Opening Range High (09:15 - 09:45 IST). |
| `or_low_dist` | Session | Distance to the 30-minute Opening Range Low. |
| `in_opening_range` | Session | 1 if current price trades inside the initial balance opening range. |
| `rsi_14`, `rsi_7` | Momentum | Relative Strength Index over 14-period and 7-period windows. |
| `macd_hist` | Trend | Normalized MACD histogram (12, 26, 9) measuring momentum acceleration. |
| `atr_14`, `atr_pct` | Volatility | Average True Range and normalized percentage volatility. |
| `bb_bandwidth`, `bb_pct_b`| Volatility | Bollinger Band bandwidth and %B oscillator (20-period, 2 std). |
| `ema_9_21_diff` | Trend | Normalized spread between 9-period EMA and 21-period EMA. |
| `return_1bar`, `3bars` | Momentum | Trailing 5-minute and 15-minute return momentum. |
| `session_minute` | Calendar | Minutes elapsed since market open (0 to 370). |
| `hour_of_day`, `day_of_week` | Calendar | Session hour (9 to 15) and weekday dummy (0 to 4). |

---

## 3. Data Transformations & Exploratory Data Analysis (EDA)

> Exact dataset counts, date ranges, model metrics, and performance figures in
> Sections 3–5 are from the original 2024 local-parquet evaluation. That source
> dataset is not included in the repository; current Yahoo Finance runs produce
> different data and results. These historical figures are not current results
> or a performance guarantee.

### Unified Dataset Schema
The final transformed dataset (`data/nifty_5m_features.parquet`) contains **12,229 bars and 48 unified columns** structured into explicit feature sets:
* `TO_PREDICT`: `target_positive` (binary classification label) and `forward_return` (continuous 15-min forward return).
* `SMC_FEATURES`: 16 smart money and liquidity attributes.
* `NUMERIC_FEATURES`: 13 technical and momentum indicators.
* `DUMMIES`: 11 session, calendar, and structural indicators.
* `DROP_METADATA`: Timestamps and raw price levels excluded during ML training to prevent leakage.

### Temporal Data Splits
To prevent lookahead bias in time series, data is split strictly chronologically:
* **Train Set:** Jan 1, 2024 to May 30, 2024 (7,582 bars, ~62%)
* **Validation Set:** May 31, 2024 to June 28, 2024 (1,500 bars, ~13%)
* **Test Set (Out-of-Sample):** July 1, 2024 to August 29, 2024 (3,147 bars, ~25%)

---

## 4. Machine Learning Modeling & Custom Decision Rules

Three distinct model families were tuned and benchmarked on out-of-sample data:

| Model Family | Key Hyperparameters Tuned | Test ROC-AUC | Test Precision (0.50 Threshold) | Actionable Trades |
| :--- | :--- | :---: | :---: | :---: |
| **DecisionTreeClassifier** (Baseline) | `max_depth` (4, 6, 8, 10, 12), `min_samples_leaf=30` | 0.7372 | 28.21% | 78 |
| **RandomForestClassifier** (Lecture) | `n_estimators` (50, 100), `max_depth` (6, 10), `min_split=20` | 0.7964 | 33.33% | 3 |
| **XGBoostClassifier** (Advanced) | `n_estimators=100`, `learning_rate=0.08`, `max_depth=4`, `subsample=0.8` | **0.7941** | **51.06%** | **47** |

### Custom Probability Decision Rule Optimization
Standard $0.50$ classification thresholds are sub-optimal for trading because false positives incur transaction costs. A threshold search was conducted on the validation set across probabilities $[0.20, 0.65]$:
* **Optimal Cutoff:** `Probability >= 0.54`
* **Test Set Impact:** Precision increased from **51.06% to 55.26%**, filtering low-conviction signals while retaining healthy trade frequency.

### Top Feature Importances (XGBoost)
1. `hour_of_day` (13.8%)
2. `session_minute` (6.5%)
3. `atr_14` (6.2%)
4. `liquidity_sweep_pdl` (3.9% - **SMC**)
5. `in_demand_zone` (3.2% - **SMC**)
6. `dist_to_pdh` (3.1% - **SMC**)
7. `bearish_fvg_active` (3.0% - **SMC**)

---

## 5. Realistic Trading Simulations vs. Benchmark

Three distinct trading strategies were backtested on out-of-sample test data:

1. **Simulation 1 (Vectorized Baseline):** Matrix simulation investing fixed capital per signal ($10,000) over 15-minute fixed holding windows.
2. **Simulation 2 (Exact Row-by-Row):** Iterative simulation evaluating exact stop-loss (0.4%) and take-profit (0.8%) at every 5-minute bar.
3. **Simulation 3 (Compounding SMC + ML):**
   * **Exact Capital Reinvestment:** Compounding gains continuously.
   * **Conviction Sizing:** Positions scaled dynamically with prediction confidence.
   * **SMC Confluence Confirmation:** Requires model trigger **AND** at least one of Bullish Market Structure, Demand Zone touch, PDL Liquidity Sweep, or active Bullish FVG.
   * **Friction & Risk:** 0.03% round-trip exchange/broker fees, max 3 concurrent positions, entries blocked from 15:15 IST, and positions closed by the last available bar of each session.

### Comparative Scorecard (Out-of-Sample Test Period)

```text
====================================================================
        COMPREHENSIVE TRADING STRATEGY COMPARISON SCORECARD
====================================================================
Performance Metric           | Passive NIFTY  | Sim 2 (Basic)  | Sim 3 (SMC+ML)
--------------------------------------------------------------------
Total Return (%)             |          4.62% |          0.08% |          0.15%
Annualized CAGR (%)          |         31.17% |          0.47% |          0.90%
Sharpe Ratio                 |           2.17 |           2.88 |           3.25
Maximum Drawdown (%)         |         -4.59% |         -0.13% |         -0.01%
Total Trades Executed        |   1 (Buy&Hold) |             12 |              7
Win Rate (%)                 |            N/A |          58.3% |          85.7%
Profit Factor                |            N/A |           1.74 |          18.12
====================================================================
```

These figures are from the original evaluation run on the historical 2024 dataset. Retraining with different library versions or running on Yahoo Finance's recent fallback data can produce different metrics; the checked-in workflow does not promise bit-for-bit reproduction of this scorecard.

### Historical Performance Observations
The following findings describe the original 2024 evaluation only. They have not been reproduced with the current workflow, do not establish profitability, and should not be read as current performance:

* **Reported Risk-Adjusted Performance:** Strategy 3 recorded a Sharpe ratio of **3.25**, compared with **2.17** for passive NIFTY buy-and-hold.
* **Reported Maximum Drawdown:** Strategy 3 recorded **-0.01%**, compared with **-4.59%** for the passive index.
* **Reported Win Rate and Profit Factor:** Strategy 3 recorded an **85.7% win rate** and **18.12 profit factor**. These are historical observations, not evidence that the SMC/ML filters caused the results.
* **Hourly Diagnostics:** The original evaluation reported its highest win rate during the morning opening period (09:00–10:30 IST); this observation does not establish why performance differed by hour.

In the latest audit's Yahoo Finance run, Strategy 3's Sharpe ratio was **-2.31**. That run used different, recent data, so its metrics are not directly comparable to the original 2024 results. Both sets of figures are sample-dependent and neither guarantees future performance.

---

## 6. Project Architecture & Code Design

```text
nifty5m-smc-trading-zoomcamp/
├── data/                               <- Cached parquet datasets
├── models/                             <- Serialized trained models & metadata
├── notebooks/
│   ├── 01_eda_and_smc_analysis.ipynb   <- Data distributions, target correlations & SMC logic
│   ├── 02_model_evaluation.ipynb       <- Model tuning, ROC curves, feature importances
│   └── 03_system_test.ipynb            <- Master workflow notebook calling all modules
├── scripts/
│   ├── __init__.py
│   ├── config.py                       <- Project configuration, paths, and hyperparameters
│   ├── data_repo.py                    <- Ingestion, pushdown parquet reader, 5m resampling
│   ├── smc_features.py                 <- Order Blocks, FVG, BOS/CHoCH, Liquidity sweeps
│   ├── transform.py                    <- Unified feature dataset pipeline & temporal splits
│   ├── train.py                        <- Model grid search & probability decision rules
│   ├── simulate.py                     <- Compounding row-by-row simulator & benchmark analytics
│   ├── broker_mock.py                  <- Standalone local broker simulator
│   └── broker_zerodha.py               <- Optional Zerodha Kite Connect order adapter
├── main.py                             <- Master CLI pipeline runner
├── app.py                              <- Interactive Streamlit web dashboard
├── requirements.txt                    <- Dependency specifications
├── Dockerfile                          <- Production container configuration
└── README.md                           <- Comprehensive project documentation
```

### Optional Zerodha Kite Connect Integration

`scripts/broker_zerodha.py` provides an optional Kite Connect order adapter. It is **dry-run by default** and is not called by `main.py` or the dashboard. Dry-run validates the requested instrument/order and returns the request without contacting Zerodha.

Install the requirements, then set `KITE_API_KEY` in your environment. Use `ZerodhaKiteBroker.login_url()` to get the Kite login URL and `ZerodhaKiteBroker.generate_access_token(request_token)` to exchange the returned request token. Keep `KITE_API_SECRET` and `KITE_ACCESS_TOKEN` in environment variables or a secret manager; never commit them. With `KITE_API_KEY` and `KITE_ACCESS_TOKEN` set, `ZerodhaKiteBroker().verify_connection()` makes a read-only profile request; it does not require live-order opt-in and does not place an order.

```python
from scripts.broker_zerodha import ZerodhaKiteBroker

ZerodhaKiteBroker().verify_connection()
```

This confirms the authenticated profile endpoint responds; it does not verify order permissions or submit an order.

The backtest simulator uses its own in-memory fill/accounting logic; it does not route its simulated trades through `broker_mock.py`.

Live order submission requires both `live_orders=True` in code and `ZERODHA_ENABLE_LIVE_ORDERS=true` in the environment. The adapter only submits the explicitly supplied symbol, exchange, side, quantity, product, and order type; it does not convert the model's signal into orders. A returned order ID indicates submission acceptance, not a fill. Verify instrument details and account permissions before any live use.

Example dry-run:

```python
from scripts.broker_zerodha import ZerodhaKiteBroker

broker = ZerodhaKiteBroker()
result = broker.place_order(
    tradingsymbol="INFY",
    exchange="NSE",
    transaction_type="BUY",
    quantity=1,
    product="CNC",
)
print(result.dry_run, result.request)
```

---

## 7. How to Test and Run the Project

### Important: Data Source Configuration

This project supports **two data regimes** for maximum portability:

#### **Regime A: Local Institutional Dataset** (Recommended for Full Features)
- Requires: Local parquet file with historical data (e.g., `1masterdfORG.parquet` with 39M+ records)
- Download the original [`1masterdfORG.parquet` dataset](https://mega.nz/file/gwYVET5B#6_WN5dFDZVKtyGOnR7pnvelir3RoX7QxnjyCuDZVCTw) if you have permission to use it.
- Place the file in an accessible location and set `RAW_DATA_PATH` to its full path, or set `raw_parquet_path` in `scripts/config.py`.
- Run `python main.py` to process the dataset and run the pipeline.

#### **Regime B: Live Yahoo Finance API** (Automatic Fallback)
- Fetches NIFTY 50 data from Yahoo Finance (^NSEI)
- No local file required
- Downloads last 60 days of 5-minute bars automatically
- Used automatically when no cached 5-minute data or local master parquet is available.
- Set `USE_LIVE_API=true` to bypass the raw parquet and cached 5-minute bars and fetch Yahoo Finance data directly.
- **This is what peer reviewers should use**

### Option A: Running Locally (Fastest)

#### 1. Navigate to Project Directory
```powershell
cd path\to\nifty5m-smc-trading-zoomcamp
```

#### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

#### 3. Run the End-to-End Pipeline via CLI
Execute the master automated workflow (Ingest $\rightarrow$ Transform $\rightarrow$ Train $\rightarrow$ Simulate $\rightarrow$ Live Inference):
```powershell
python main.py
```
*To force a fresh source-data fetch/recompute and/or retraining:*
```powershell
python main.py --recompute-data --retrain
```
`--recompute-data` bypasses both the feature and 5-minute caches. With `USE_LIVE_API=true`, it refreshes from Yahoo Finance; otherwise it reads the configured raw parquet and falls back to Yahoo Finance if that file is unavailable.

#### 4. Launch the Interactive Streamlit Web Dashboard
Launch the interactive web UI with Plotly charts, latest-dataset-bar signal diagnostics, and parameter sliders:
```powershell
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

#### 5. Run the Master Jupyter Research Notebook
Launch Jupyter to inspect `03_system_test.ipynb`:
```powershell
jupyter notebook notebooks/03_system_test.ipynb
```

---

### Option B: Running with Docker

Build and run the containerized application:
```bash
docker build -t nifty-smc-trading .
docker run -d -p 8501:8501 --name nifty-app nifty-smc-trading
```

**Important:** On first run, the container needs to download data and train models:

**Option 1 - Use the initialization script (Recommended):**
```powershell
# Windows
.\docker-init.ps1

# Linux/macOS
docker exec -it nifty-app bash /app/docker-init.sh
```

**Option 2 - Run initialization manually:**
```bash
docker exec -it nifty-app python main.py
```

This will:
- Download NIFTY data from Yahoo Finance (~60 days)
- Generate SMC features
- Train ML models (XGBoost)
- Run simulations
- Takes 3-5 minutes

**Once initialized**, refresh your browser at `http://localhost:8501` to see the full dashboard.

**Note:** Docker will use Yahoo Finance API fallback (no local data needed).

To use local data with Docker:
```bash
docker run -e RAW_DATA_PATH=/app/data/1masterdfORG.parquet -v /path/to/data:/app/data -v /path/to/models:/app/models -p 8501:8501 nifty-smc-trading
```
Mounting the data directory alone does not configure the application to find the raw parquet; set `RAW_DATA_PATH` as shown. To explicitly fetch Yahoo data during a fresh recomputation, set `USE_LIVE_API=true` and run `python main.py --recompute-data` inside the container.

If loading an old local `best_trading_model.joblib` produces scikit-learn or XGBoost version warnings, retrain it with the installed versions using `python main.py --retrain`.

---

### For Peer Reviewers: Quick Start Without Local Data

If you don't have the institutional parquet file, simply run:

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run pipeline (will auto-download from Yahoo Finance)
python main.py

# 3. Launch dashboard
streamlit run app.py
```

The system will automatically:
- Detect missing local data file
- Fall back to Yahoo Finance API
- Download 60 days of NIFTY 5-minute data
- Process and cache it locally
- Train models and run simulations

**Expected Runtime:** 3-5 minutes for first run, <30 seconds for subsequent runs (cached).

---

## 8. Rubric Compliance Verification

| Rubric Criteria | Score Target | Delivered Implementation |
| :--- | :---: | :--- |
| **Problem Description** | **4 / 4** | Complete context, state-of-the-art clear walkthrough, and a **new problem definition** (Indian intraday NIFTY 50 5-min SMC strategy). |
| **Data Sources** | **4 / 4** | Uses lecture technicals + **20+ documented new features**, alternative data source (NSE/BSE), and **>39M raw records** (>1M threshold). |
| **Data Transformations & EDA** | **3 / 3** | Explicit feature sets (`TO_PREDICT`, `NUMERIC`, `SMC_FEATURES`, `DUMMIES`), 5+ custom transformations, target distribution & correlation analysis. |
| **Modeling** | **5 / 5** | DecisionTree + RandomForest + **XGBoost**, hyperparameter grid searches, and **custom probability cutoff decision rules**. |
| **Trading Simulation** | **8 / 8** | Vector simulation + **exact row-by-row simulation with capital compounding**, Stop-Loss / Take-Profit, out-of-sample strategy/benchmark comparison, and error breakdown by session hour. |
| **Automation** | **5 / 5** | Exported modular python scripts (`scripts/*.py`), dual-regime execution, `system_test.ipynb`, cron-ready CLI (`main.py`), and managed dependencies. |
| **Bonus Points** | **6–7 / 7** | Optional Zerodha Kite Connect adapter (`scripts/broker_zerodha.py`), local broker simulator (`scripts/broker_mock.py`), interactive Streamlit dashboard (`app.py`), and Docker containerization (`Dockerfile`). |
| **Total Project Score** | Determined by course evaluator | Rubric mapping describes implementation; no score is guaranteed. |

