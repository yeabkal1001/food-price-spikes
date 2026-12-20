# Sprint-2 Modeling & Evaluation Protocol (Locked Pre-Training)

**Owner:** Enaya Hussien (0118/24)  
**Date:** 20 December 2026  
**Status:** Protocol & unit tests verified; **no models trained or holdout evaluated at this checkpoint**.

## 1. Supervised Regression Formulation

- **Target:** `target_pct_change = 100 * (next_price / price - 1)` for exact consecutive calendar months `t -> t+1` within series `(market_id, commodity_id, unit, currency, pricetype)` (`Retail`, `actual`, food categories, `ETB`, positive price).
- **Predictors (past-only):** `log_current_price`, `pct_change_lag_1m`, `pct_change_lag_3m`, `pct_change_lag_12m`, `recent_3m_volatility_pct`, `market_id_feature`, `commodity`, `category`, `unit`, `region`, `target_month_name`.
- **Explicit Exclusions:** `next_price`, `usdprice`, `priceflag`, and target-period fields are prohibited as predictors. Missing lags stay `NaN` until imputed inside each training pipeline.

## 2. Chronological Validation & Untouched Final Holdout

- **Development Window:** Target months through `2025-09`.
- **Expanding Chronological Validation Blocks:** Target blocks `2021`, `2022`, `2023`, `2024`, and `Jan–Sep 2025`, always placing every market-commodity observation for a given `target_month` on the same side of the boundary (never random row splitting).
- **Final Holdout:** Target months **October 2025–September 2026**, locked untouched until all feature, imputation, encoding, and hyperparameter decisions are frozen from development CV.

## 3. Baseline & Course-Scope Candidate Models

1. **No-change persistence baseline:** predicts `0%` change (`next_price == current_price`).
2. **Linear Regression:** median imputation + `StandardScaler` on numeric features; most-frequent imputation + `OneHotEncoder(handle_unknown="ignore", drop="first")` on categoricals.
3. **Decision Tree Regressor:** median imputation + one-hot encoding (`random_state=42`), comparing limited `(max_depth, min_samples_leaf)` complexity settings on validation MAE.
4. **Random Forest Regressor:** median imputation + one-hot encoding (`random_state=42`, `n_estimators=40`), comparing limited `(max_depth, min_samples_leaf)` settings on validation MAE.

All preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) must be fit inside `sklearn.pipeline.Pipeline` on training folds only.

## 4. Metrics & Overfitting / Subgroup Checks

- **Primary metric:** MAE in percentage points (`pp`) across identical validation/holdout examples.
- **Secondary metrics:** RMSE (`pp`), training-only **price-level MASE** on reconstructed ETB forecasts (`current_price * (1 + pred_pct / 100)`), and MAE skill vs persistence (`1 - model_MAE / persistence_MAE`). Do **not** report accuracy, recall, F1, or ROC-AUC.
- **Diagnostics required in Sprint 2:** Fold-level train vs. validation MAE/RMSE comparison (overfitting audit), disaggregated market/category/unit ETB error tables (never pooling unlike units), and development-defined cold-start diagnostics.
- **Reproducibility:** Fixed `RANDOM_SEED = 42` and verification across repeated runs.
