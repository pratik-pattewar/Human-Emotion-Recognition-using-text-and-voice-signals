@echo off
REM Multimodal Emotion Detection System - Startup Script
REM This script starts both backend and frontend in development mode

echo.
echo ==========================================
echo Multimodal Emotion Detection System
echo Final Year Project
echo ==========================================
echo.

REM Check if virtual environment exists
if not exist "C:\emotion_venv_short\Scripts\activate.bat" (
    echo ERROR: Virtual environment not found at C:\emotion_venv_short
    echo Please run setup.py first to create the environment
    pause
    exit /b 1
)

REM Check if Node.js is installed
where node >nul 2>nul
if %errorlevel% neq 0 (
    echo ERROR: Node.js not found. Please install Node.js first.
    pause
    exit /b 1
)

echo Starting Backend Server (Flask)...
echo.
start "Backend - Emotion Detection API" cmd /k "C:\emotion_venv_short\Scripts\activate.bat && cd %CD% && python app.py"

echo Waiting 5 seconds for backend to start...
timeout /t 5 /nobreak

echo.
echo Starting Frontend Development Server (React)...
echo.
start "Frontend - React UI" cmd /k "cd %CD%\Final_Project && npm install --silent && npm run dev"

echo.
echo ==========================================
echo System Starting...
echo Backend: http://localhost:5001
echo Frontend: http://localhost:5173 (or shown in frontend window)
echo ==========================================
echo.
echo Press any key to open the application in browser...
pause

REM Open browser
start http://localhost:5001

echo.
echo Application opened in default browser
echo.
echo To stop the servers:
echo   1. Close the backend window (Flask)
echo   2. Close the frontend window (React) or press Ctrl+C
echo.
