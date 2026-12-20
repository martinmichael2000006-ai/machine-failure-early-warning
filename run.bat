@echo off
cd /d "%~dp0"
title Machine Failure Early Warning
echo ==== Machine Failure Early Warning: setup + run ====

set PY=
python --version >nul 2>nul && set PY=python
if "%PY%"=="" (
  py -3 --version >nul 2>nul && set PY=py -3
)
if "%PY%"=="" (
  echo Python 3.10+ not found. Install it from python.org and tick "Add Python to PATH", then run this file again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [1/4] Creating virtual environment...
  %PY% -m venv .venv
  if errorlevel 1 goto :err
)
set VPY=.venv\Scripts\python.exe

if not exist ".venv\deps_ok.txt" (
  echo [2/4] Installing requirements ^(first time only, needs internet^)...
  "%VPY%" -m pip install --upgrade pip
  "%VPY%" -m pip install -r requirements.txt
  if errorlevel 1 goto :err
  echo ok> ".venv\deps_ok.txt"
)

if exist "artifacts\model.joblib" (
  "%VPY%" -c "import joblib; joblib.load('artifacts/model.joblib')" >nul 2>nul
  if errorlevel 1 (
    echo The saved model was built with another scikit-learn version - retraining it for this computer...
    del "artifacts\model.joblib"
  )
)

if not exist "artifacts\model.joblib" (
  echo [3/4] Running EDA and training ^(first time only, a few minutes^)...
  "%VPY%" eda.py
  if errorlevel 1 goto :err
  "%VPY%" train.py
  if errorlevel 1 goto :err
)

echo [4/4] Starting the app - your browser will open. Close this window to stop it.
"%VPY%" -m streamlit run app.py
if errorlevel 1 goto :err
exit /b 0

:err
echo.
echo Something failed - read the message above ^(common: no internet, or data\ai4i2020.csv missing^).
pause
exit /b 1
