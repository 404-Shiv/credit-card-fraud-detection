# Contributing to Credit Card Fraud Detection

Thank you for contributing to this imbalanced ML fraud detection pipeline and FastAPI scoring service.

## Key Modules

- `data/generate_data.py` — Synthetic transaction generator compatible with the `creditcard.csv` schema.
- `src/features.py` — Leakage-free feature engineering (`hour_sin`, `hour_cos`, `is_night_window`, `log_amount`, `amount_zero_flag`).
- `src/train.py` & `src/evaluate.py` — 3-fold Stratified CV benchmarking (Logistic Regression, Random Forest, XGBoost) and threshold tuning.
- `src/api.py` & `web/` — Real-time scoring API (`/api/predict`, `/api/predict/batch`, `/api/metrics`, `/api/health`) and dashboard.

## Pull Request Workflow

1. Branch from `main` (`feat/...`, `fix/...`, `docs/...`).
2. Avoid introducing data leakage — fit scalers/transformers only inside training folds.
3. Run existing tests in `tests/` before opening a PR.
4. Summarize metric changes (PR-AUC, precision, recall) when touching model or feature code.
