# 03 — Predicting US Recessions 12 Months Ahead

**ML Capstone (Advanced Level — DATA110: Intro to Machine Learning, Summer A Batch)**  
**Author:** Hadin Shaikh

## Overview
This project tests whether monthly US macroeconomic indicators can warn of an NBER recession within the next 12 months, comparing a Constant-Rate Baseline, L2-regularized Logistic Regression, and a shallow Random Forest under a leak-free 12-month-gap chronological split, followed by coefficient and permutation-importance explainability.

## Offline, Publicly Downloadable Dataset
All data is stored locally in `data/` with zero live URL calls at runtime:
- `data/fred_md_current.csv` — Official St. Louis Fed **FRED-MD** monthly database (1959–2025).
- `data/nber_recessions.csv` — Official **NBER** Business Cycle Dating Committee peak-to-trough dates.
- `data/prepare_dataset.py` — Reproducible script that builds `data/us_macro_recession_dataset.csv` (`801` rows × `10` columns, `1959-01-01` to `2025-09-01`).

## Methodology & Results
- **8 Engineered Features:** `spread`, `spread_lag6`, `fedfunds`, `credit_spread`, `unrate`, `unrate_chg12`, `indpro_yoy`, `cpi_yoy`.
- **Target:** Binary indicator $y_t = 1$ if any month in $[t+1, t+12]$ is an NBER recession month, else $0$.
- **Leakage-Free Split:** Train on `1960–1998` (`468` rows, `26.7%` positive), skip `1999` (12-month label gap), test on `2000-01-01` to `2024-09-01` (`297` rows, `20.5%` positive). `StandardScaler` is fit on `X_train` only.
- **Results (`results_static.csv`):**
  - `Baseline`: `AUC = 0.500`, `Brier = 0.167`, `RMSE = 0.409`, `F1 = 0.000`
  - `Logistic Reg` (`C=0.1`): `AUC = 0.802`, `Brier = 0.174`, `RMSE = 0.417`, `F1 = 0.372`
  - `Random Forest` (`n_estimators=200`, `max_depth=4`): `AUC = 0.816`, `Brier = 0.141`, `RMSE = 0.376`, `F1 = 0.291`
- **Explainability:** Both models identify `spread_lag6` (`perm_AUC_drop_test = 0.206`, `LR coef = -0.854`, `odds_x = 0.426`) and `spread` (`perm_AUC_drop_test = 0.079`, `LR coef = -0.535`) as the dominant out-of-sample predictors.
