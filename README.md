# Credit Card Fraud Detection

End-to-end machine learning project for detecting fraudulent credit card transactions under severe class imbalance, complete with a leakage-free training pipeline, threshold optimization, FastAPI real-time scoring service, and interactive monitoring dashboard.

---

## Features

- **Data Pipeline (`data/generate_data.py`):**
  - Compatible with the standard Kaggle/ULB `creditcard.csv` schema (`Time`, `V1`–`V28`, `Amount`, `Class`).
  - Built-in deterministic synthetic transaction generator so the full pipeline works out of the box.
- **Leakage-Free Feature Engineering (`src/features.py`):**
  - Cyclical hour-of-day (`hour_sin`, `hour_cos`), late-night indicator (`is_night_window`), log-scaled transaction amount (`log_amount`), and micro-amount indicator (`amount_zero_flag`).
  - `RobustScaler` wrapped inside a `scikit-learn` `Pipeline` fitted only on training folds.
- **Imbalanced ML Benchmarking (`src/train.py`, `src/evaluate.py`):**
  - 3-fold Stratified CV comparison across **Logistic Regression**, **Random Forest**, and **XGBoost**.
  - Selects the top model by **PR-AUC (Average Precision)** and tunes the probability threshold for precision/recall balance.
- **Real-Time API & Web Console (`src/api.py`, `web/`):**
  - `POST /api/predict` — scores a single transaction with fraud probability, risk tier (`LOW`, `MEDIUM`, `HIGH`), and top feature risk drivers.
  - `POST /api/predict/batch` — scans uploaded transaction CSVs and flags high-risk rows.
  - `GET /api/metrics` & `GET /api/health` — exposes evaluation metrics, PR/ROC curves, and model status.

---

## Quick Start

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train and evaluate models (generates synthetic data automatically if none provided)
python -m src.train

# Optional: train on a real Kaggle creditcard.csv file
python -m src.train --data path\to\creditcard.csv

# 4. Run automated tests
pytest -v

# 5. Launch the API + interactive dashboard
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000` in your browser....
