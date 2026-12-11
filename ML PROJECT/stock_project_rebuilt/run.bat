@echo off
cd /d "%~dp0"
echo ==========================================
echo Stock Price Return Prediction - Setup
 echo ==========================================
where py >nul 2>nul
if errorlevel 1 (
  set PY=python
) else (
  set PY=py -3.12
  %PY% --version >nul 2>nul
  if errorlevel 1 set PY=py -3
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  %PY% -m venv .venv
  if errorlevel 1 goto error
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
if errorlevel 1 goto error
pip install -r requirements.txt
if errorlevel 1 goto error
python main.py
if errorlevel 1 goto error
echo.
echo Project finished. Press any key to close.
pause >nul
exit /b 0
:error
echo.
echo Setup or run failed. Read the error message above.
pause
exit /b 1
