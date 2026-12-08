# Docker Initialization Script (PowerShell)
# Run this to initialize the Docker container

Write-Host "================================================" -ForegroundColor Cyan
Write-Host "NIFTY 5m SMC Trading - Docker Initialization" -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "This script will:" -ForegroundColor Yellow
Write-Host "1. Find your running Docker container"
Write-Host "2. Execute the initialization inside the container"
Write-Host "3. Download data and train models"
Write-Host ""
Write-Host "Expected time: 3-5 minutes"
Write-Host "================================================" -ForegroundColor Cyan
Write-Host ""

# Find the container
$containerName = docker ps --filter "ancestor=nifty-smc-trading:latest" --format "{{.Names}}" | Select-Object -First 1

if (-not $containerName) {
    Write-Host "❌ No running container found!" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please start the container first:" -ForegroundColor Yellow
    Write-Host "  docker run -d -p 8501:8501 --name nifty-app nifty-smc-trading:latest" -ForegroundColor White
    Write-Host ""
    exit 1
}

Write-Host "✅ Found container: $containerName" -ForegroundColor Green
Write-Host ""
Write-Host "🚀 Starting initialization..." -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan
Write-Host ""

# Execute initialization
docker exec -it $containerName python main.py

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "================================================" -ForegroundColor Green
    Write-Host "✅ Initialization Complete!" -ForegroundColor Green
    Write-Host "================================================" -ForegroundColor Green
    Write-Host ""
    Write-Host "The dashboard is now fully functional." -ForegroundColor Cyan
    Write-Host "Refresh your browser to see all features." -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Access the dashboard at: http://localhost:8501" -ForegroundColor Yellow
    Write-Host "================================================" -ForegroundColor Green
} else {
    Write-Host ""
    Write-Host "================================================" -ForegroundColor Red
    Write-Host "❌ Initialization Failed" -ForegroundColor Red
    Write-Host "================================================" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please check the error messages above." -ForegroundColor Yellow
    Write-Host "Common issues:" -ForegroundColor Yellow
    Write-Host "  - No internet connection (needed for Yahoo Finance)"
    Write-Host "  - Insufficient memory"
    Write-Host "  - Missing dependencies"
    Write-Host ""
    Write-Host "Try running manually inside the container:" -ForegroundColor Yellow
    Write-Host "  docker exec -it $containerName python main.py" -ForegroundColor White
    Write-Host "================================================" -ForegroundColor Red
    exit 1
}
