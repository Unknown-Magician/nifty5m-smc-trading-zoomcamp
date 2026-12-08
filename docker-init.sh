#!/bin/bash
# Docker Initialization Script
# Run this inside the Docker container to initialize data and train the model

echo "================================================"
echo "NIFTY 5m SMC Trading - Docker Initialization"
echo "================================================"
echo ""
echo "This script will:"
echo "1. Download NIFTY data from Yahoo Finance"
echo "2. Generate SMC features"
echo "3. Train ML models"
echo "4. Run simulations"
echo ""
echo "Expected time: 3-5 minutes"
echo "================================================"
echo ""

# Navigate to app directory
cd /app || exit 1

# Run the main pipeline
python main.py

# Check if successful
if [ $? -eq 0 ]; then
    echo ""
    echo "================================================"
    echo "✅ Initialization Complete!"
    echo "================================================"
    echo ""
    echo "The dashboard is now fully functional."
    echo "Refresh your browser to see all features."
    echo ""
    echo "Access the dashboard at: http://localhost:8501"
    echo "================================================"
else
    echo ""
    echo "================================================"
    echo "❌ Initialization Failed"
    echo "================================================"
    echo ""
    echo "Please check the error messages above."
    echo "Common issues:"
    echo "  - No internet connection (needed for Yahoo Finance)"
    echo "  - Insufficient memory"
    echo "  - Missing dependencies"
    echo ""
    echo "Try running manually: python main.py"
    echo "================================================"
    exit 1
fi
