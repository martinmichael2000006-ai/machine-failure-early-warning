#!/usr/bin/env bash
# Mac: double-click (first time: right-click > Open).  Linux: bash run.command
cd "$(dirname "$0")" || exit 1
echo "==== Machine Failure Early Warning: setup + run ===="
fail() { echo; echo "Something failed - read the message above (common: no internet, or data/ai4i2020.csv missing)."; read -r -p "Press Enter to close..."; exit 1; }
PY=$(command -v python3 || command -v python) || { echo "Python 3.10+ not found. Install it from python.org."; read -r -p "Press Enter..."; exit 1; }
if [ ! -x .venv/bin/python ]; then echo "[1/4] Creating virtual environment..."; "$PY" -m venv .venv || fail; fi
VPY=.venv/bin/python
if [ ! -f .venv/deps_ok.txt ]; then
  echo "[2/4] Installing requirements (first time only, needs internet)..."
  "$VPY" -m pip install --upgrade pip && "$VPY" -m pip install -r requirements.txt || fail
  echo ok > .venv/deps_ok.txt
fi
if [ -f artifacts/model.joblib ] && ! "$VPY" -c "import joblib; joblib.load('artifacts/model.joblib')" >/dev/null 2>&1; then
  echo "The saved model was built with another scikit-learn version - retraining it for this computer..."; rm -f artifacts/model.joblib
fi
if [ ! -f artifacts/model.joblib ]; then
  echo "[3/4] Running EDA and training (first time only, a few minutes)..."
  "$VPY" eda.py && "$VPY" train.py || fail
fi
echo "[4/4] Starting the app - your browser will open. Press Ctrl+C to stop."
"$VPY" -m streamlit run app.py || fail
