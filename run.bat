@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=%~dp0venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo The project virtual environment is missing or incomplete:
    echo %PYTHON%
    pause
    exit /b 1
)

echo Starting FastAPI backend on http://127.0.0.1:8000 ...
start "Insurance Fraud API" /D "%~dp0" "%PYTHON%" -m uvicorn api:app --host 127.0.0.1 --port 8000

timeout /t 2 /nobreak >nul

echo Starting Streamlit dashboard on http://localhost:8501 ...
start "Insurance Fraud Dashboard" /D "%~dp0" "%PYTHON%" -m streamlit run app.py --server.port 8501

timeout /t 4 /nobreak >nul
start "" http://localhost:8501
endlocal
