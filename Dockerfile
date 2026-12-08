FROM python:3.11-slim

# Avoid prompt questions during install
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Environment variables for data paths (can be overridden)
ENV RAW_DATA_PATH=/app/data/1masterdfORG.parquet
ENV USE_LIVE_API=false

WORKDIR /app

# Install system utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files (excluding data via .dockerignore)
COPY . .

# Create data and models directories
RUN mkdir -p /app/data /app/models

# Note: For production use, mount data volume or set USE_LIVE_API=true
# Example: docker run -v /path/to/data:/app/data -p 8501:8501 nifty-trading
# Or: docker run -e USE_LIVE_API=true -p 8501:8501 nifty-trading

# Expose Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Default command: launch the interactive trading dashboard
# Falls back to Yahoo Finance API if data not mounted
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]

