# Docker Usage Guide

## Quick Start

### 1. Build the Image
```bash
docker build -t nifty-smc-trading .
```

### 2. Start the Container
```bash
docker run -d -p 8501:8501 --name nifty-app nifty-smc-trading
```

### 3. Initialize (First Time Only)

**From your project directory:**
```powershell
# Windows PowerShell (must be in project directory!)
cd path\to\nifty5m-smc-trading-zoomcamp
.\docker-init.ps1
```

**From a Linux/macOS shell:**
```bash
docker exec -it nifty-app bash /app/docker-init.sh
```

**Or initialize manually from any terminal:**
```bash
docker exec -it nifty-app python main.py
```

### 4. Access Dashboard
Open your browser: http://localhost:8501

---

## Common Issues

### Issue: "docker-init.ps1 not recognized"
**Problem:** You're not in the project directory

**Solution:**
```powershell
# Navigate to project first
cd path\to\nifty5m-smc-trading-zoomcamp

# Then run script
.\docker-init.ps1
```

**OR just run manually:**
```powershell
docker exec -it nifty-app python main.py
```

### Issue: "ValueError: Found array with 0 sample(s)"
**Problem:** This was a date range issue (now fixed)

**Solution:** 
- Pull latest code
- Rebuild Docker image:
```bash
docker build -t nifty-smc-trading .
docker run -d -p 8501:8501 --name nifty-app-new nifty-smc-trading
docker exec -it nifty-app-new python main.py
```

---

## Manual Initialization (Recommended)

**Easiest method - works from anywhere:**

```bash
# 1. Start container
docker run -d -p 8501:8501 --name nifty-app nifty-smc-trading

# 2. Initialize inside container
docker exec -it nifty-app python main.py

# 3. Open browser
# http://localhost:8501
```

This will:
- Download 60 days of NIFTY data from Yahoo Finance (~30 seconds)
- Generate SMC features (~1 minute)
- Tune Decision Tree, Random Forest, and XGBoost; select a model using validation ROC-AUC (~1 minute)
- Run simulations (~1 minute)
- **Total time: ~3-4 minutes**

---

## What Gets Downloaded

When running in Docker without local data:
- **Source:** Yahoo Finance (^NSEI)
- **Data:** Last 60 days of 5-minute bars
- **Volume:** ~4,500 bars
- **Storage:** Saved to `/app/data/` inside container
- **Persistence:** Data lost when container is removed

---

## To Preserve Data

If you want to keep data between container restarts:

```bash
# Create local directories
mkdir -p ./docker-data
mkdir -p ./docker-models

# Run with volume mounts
docker run -d \
  -p 8501:8501 \
  -v "$(pwd)/docker-data:/app/data" \
  -v "$(pwd)/docker-models:/app/models" \
  -e RAW_DATA_PATH=/app/data/1masterdfORG.parquet \
  --name nifty-app \
  nifty-smc-trading

# Initialize once
docker exec -it nifty-app python main.py

# Data is now saved to ./docker-data/
# Models saved to ./docker-models/
# Persists even if you remove the container
# If the raw parquet is mounted in ./docker-data, RAW_DATA_PATH points to it.
```

To explicitly fetch Yahoo Finance data instead of using a mounted raw parquet or cached 5-minute bars, set `USE_LIVE_API=true` when running the pipeline. For example:

```bash
docker exec -e USE_LIVE_API=true nifty-app python main.py --recompute-data
```

---

## Container Management

### View logs
```bash
docker logs nifty-app
```

### Stop container
```bash
docker stop nifty-app
```

### Remove container
```bash
docker rm nifty-app
```

### Remove image
```bash
docker rmi nifty-smc-trading
```

### Start fresh
```bash
docker stop nifty-app
docker rm nifty-app
docker run -d -p 8501:8501 --name nifty-app nifty-smc-trading
docker exec -it nifty-app python main.py
```

---

## Troubleshooting

### Dashboard shows warnings
**This is normal on first run!**

Just run:
```bash
docker exec -it nifty-app python main.py
```

Then refresh your browser.

### "Container not found"
Check if it's running:
```bash
docker ps -a | grep nifty
```

If not running, start it:
```bash
docker start nifty-app
```

If doesn't exist, create it:
```bash
docker run -d -p 8501:8501 --name nifty-app nifty-smc-trading
```

### Port already in use
Either:
1. Stop the other container using port 8501
2. Use a different port:
```bash
docker run -d -p 8502:8501 --name nifty-app-8502 nifty-smc-trading
# Access at http://localhost:8502
```

---

## Performance Notes

### First Run (Cold Start)
- Download data: 30s
- Feature engineering: 60s
- Model training: 60s
- Simulations: 60s
- **Total: ~3-4 minutes**

### Subsequent Runs
- Uses cached data: instant
- Uses cached model: instant
- Dashboard loads: <5 seconds

### Data Limitations
- Yahoo Finance: 60 days max
- Full backtest requires local parquet file
- For best results: mount local data volume

---

## Summary Commands

```bash
# Complete workflow (copy-paste ready)
docker run -d -p 8501:8501 --name nifty-app nifty-smc-trading
docker exec -it nifty-app python main.py
# Open http://localhost:8501
```

That's it! 🚀
