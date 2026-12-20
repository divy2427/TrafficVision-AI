@echo off
cd /d "%~dp0"
python -m venv .venv
if errorlevel 1 exit /b 1
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 exit /b 1
python download_safety_models.py
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
