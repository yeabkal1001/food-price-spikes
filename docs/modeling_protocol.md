# Sprint-2 Modeling & Evaluation Protocol (Binary Classification)

**Owner:** Enaya Hussien  
**Updated:** 22 December 2026

## 1. Target & Sample Rules
- **Population:** `priceflag = 'actual'`, `pricetype = 'Retail'`, `price > 0`, `date <= 2026-03-15`, Core Dietary Staples (`cereals and tubers`, `pulses and nuts`, `oil and fats`).
- **Series Partition:** Strictly `(market_id, commodity_id, unit, currency)` so currency switches never manufacture spikes.
- **Target (`is_spike`):** `1` if exact next-calendar-month `((price_{t+1} - price_t) / price_t) * 100 >= 10.0%`, else `0` (with `+15.0%` severe-spike sensitivity check). No gap bridging across missing months.

## 2. Chronological Split (Zero Future Leakage)
- **Train (`<= 2022-12-15`):** Fit `SimpleImputer(strategy="median")`, `StandardScaler()`, `OneHotEncoder(handle_unknown="ignore")`, and classifiers.
- **Validation (`2023-01-15` to `2024-12-15`):** Tune Decision Tree `max_depth` and F1-optimal probability threshold.
- **Holdout Test (`2025-01-15` to `2026-03-15`):** Scored once at the end.

## 3. Class-Scope Models & Evaluation
- **Models:** `DummyClassifier(strategy="most_frequent")` (majority baseline), `LogisticRegression(class_weight="balanced")`, `DecisionTreeClassifier(class_weight="balanced")`, `RandomForestClassifier(class_weight="balanced")` (sampled `250k` train rows for Colab RAM safety).
- **Operational Triage:** Compare fixed Validation threshold vs. **Top-10% / Top-15% / Top-20%** monthly watchlist capacity ranking.
