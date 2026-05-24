# Multimodal Emotion Detection System - Startup Script (PowerShell)
# This script starts both backend and frontend in development mode

Write-Host ""
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "Multimodal Emotion Detection System" -ForegroundColor Cyan
Write-Host "Final Year Project" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host ""

# Check if virtual environment exists
if (-not (Test-Path "C:\emotion_venv_short\Scripts\Activate.ps1")) {
    Write-Host "ERROR: Virtual environment not found at C:\emotion_venv_short" -ForegroundColor Red
    Write-Host "Please run setup.py first to create the environment" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

# Check if Node.js is installed
try {
    $null = node --version
}
catch {
    Write-Host "ERROR: Node.js not found. Please install Node.js first." -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

$projectDir = Split-Path -Parent $MyInvocation.MyCommand.Definition

Write-Host "Starting Backend Server (Flask)..." -ForegroundColor Green
Write-Host ""

# Start backend in new PowerShell window
$backendScript = @"
    & 'C:\emotion_venv_short\Scripts\Activate.ps1'
    cd '$projectDir'
    Write-Host "Backend server starting on http://localhost:5001" -ForegroundColor Green
    python app.py
"@

Start-Process PowerShell -ArgumentList "-NoExit", "-Command", $backendScript -WindowStyle Normal

Write-Host "Waiting 5 seconds for backend to initialize..." -ForegroundColor Yellow
Start-Sleep -Seconds 5

Write-Host ""
Write-Host "Starting Frontend Development Server (React)..." -ForegroundColor Green
Write-Host ""

# Start frontend in new PowerShell window
$frontendScript = @"
    cd '$projectDir\Final_Project'
    Write-Host "Installing dependencies..." -ForegroundColor Yellow
    npm install --silent
    Write-Host "Frontend server starting on http://localhost:5173" -ForegroundColor Green
    npm run dev
"@

Start-Process PowerShell -ArgumentList "-NoExit", "-Command", $frontendScript -WindowStyle Normal

Write-Host ""
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "System Starting..." -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Backend: http://localhost:5001" -ForegroundColor Yellow
Write-Host "Frontend: http://localhost:5173 (check frontend window)" -ForegroundColor Yellow
Write-Host ""
Write-Host "Opening application in default browser..." -ForegroundColor Green

# Wait a moment then open browser
Start-Sleep -Seconds 3
Start-Process "http://localhost:5001"

Write-Host ""
Write-Host "Application opened in browser" -ForegroundColor Green
Write-Host ""
Write-Host "To stop the servers:" -ForegroundColor Yellow
Write-Host "  1. Close the backend window (Flask)" -ForegroundColor Yellow
Write-Host "  2. Close the frontend window (React) or press Ctrl+C" -ForegroundColor Yellow
Write-Host ""
Write-Host "Press any key to exit this launcher..." -ForegroundColor Cyan
Read-Host
