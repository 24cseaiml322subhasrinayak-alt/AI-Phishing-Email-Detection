@echo off
setlocal
cd /d "%~dp0"

set "VENV_PYTHON=%~dp0.venv\Scripts\python.exe"

if exist "%VENV_PYTHON%" (
    "%VENV_PYTHON%" -m streamlit run "%~dp0app.py" %*
) else (
    echo [INFO] Virtual environment not found at ".venv". Falling back to system Python...
    python -m streamlit run "%~dp0app.py" %*
)

if errorlevel 1 (
    echo.
    echo [ERROR] Failed to launch the Streamlit application.
    echo Run: python -m pip install -r requirements.txt
    pause
)
endlocal
