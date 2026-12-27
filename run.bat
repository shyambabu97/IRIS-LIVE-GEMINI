@echo off
REM IRIS Gemini voice assistant - Windows launcher
cd /d "%~dp0"
chcp 65001 >nul
if not exist .venv (
    echo Setting up for the first time...
    py -3 -m venv .venv || python -m venv .venv
    .venv\Scripts\python -m pip install --upgrade pip
    .venv\Scripts\python -m pip install -r requirements.txt
)
if not exist .env (
    copy .env.example .env >nul
    echo Created .env - open it, add your GEMINI_API_KEY, then run this again.
    notepad .env
    exit /b 1
)
.venv\Scripts\python main.py %*
