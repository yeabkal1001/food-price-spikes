# Predicting Monthly Food Price Spikes in Global Markets Using Machine Learning
## Presentation Outline (12 Clean Slides)

---

### Slide 1 - Title and Group Members
- **Institution & Course:** BITS College | Knowledge Discovery and Data Mining (KDD)
- **Title:** Predicting Monthly Food Price Spikes in Global Markets Using Machine Learning
- **Subtitle:** A Classification Analysis of Historical World Food Programme Price Data (2015-2026)
- **Group Members:** Yeabsira Kayel (`0170/24`), Saliha Abdo (`0159/24`), Feven Workayehu (`0126/24`), Hosana Endalkachew (`0130/24`), Enaya Hussien (`0118/24`)

---

### Slide 2 - Abstract
- **Goal:** Estimate whether a local market's retail staple food price will jump by 10% or more in the next calendar month (`t` to `t+1`).
- **Data & Scope:** Audited 12 annual WFP CSV files (`3,668,967` rows across `96` countries), built a 6-table DuckDB star schema with unit and currency separation, and prepared `929,708` clean monthly pairs across `86` countries.
- **Headline Result:** Random Forest reaches `0.805` ROC-AUC on untouched `2025-2026` holdout data, catching `57.2%` of future spikes at its tuned threshold and delivering `34.6%` precision on the Top-10% monthly watchlist.

---

### Slide 3 - Introduction, Class Imbalance Framing & Literature Review
- **Household Impact & Related Systems:** WFP ALPS and FAO FPMA monitor markets reactively after prices breach historical norms; one-month-ahead classification supports earlier triage.
- **Class Imbalance Recognition (`~10%-12%` Spikes):** Spikes represent roughly 1 in 9 observations (`11.74%` overall, `9.87%` Holdout), so accuracy misleads and we pair `class_weight="balanced"` + threshold tuning with `Precision`, `Recall`, `F1`, `ROC-AUC`, and `PR-AUC`.
- **Research Questions:** Warehouse integration across 12 CSVs, category/seasonal volatility patterns, out-of-time model performance (`2025-2026`), and practical analyst watchlists.

---

### Slide 4 - EDA and Source Data Audit (`12` CSVs, `464.85 MB`)
- **Four Issues Caught:**
  1. Five-column grain key `(date, market_id, commodity_id, unit, pricetype)` needed (`0` dupes vs. `926` `actual` collisions without `unit`).
  2. `5,415` `usdprice` nulls isolated strictly to Somaliland (`SLS`) and Transnistria (`PRB`).
  3. Seven countries switch currencies (`ZWE`, `SOM`, `MWI`, `MDA`, etc.) -> lags must partition by currency.
  4. Coverage drops after `2026-03-15` -> clean temporal cut-off.
- **Performance:** Polars lazy scan ran `17.8x` faster than Pandas (`0.32s` vs. `5.69s`) with exact `8/8` parity.

---

### Slide 5 - DuckDB Star Schema and Validation
- Six tables (`dw.dim_date`, `dw.dim_market`, `dw.dim_commodity`, `dw.dim_unit`, `dw.dim_price_type`, `dw.fact_prices`).
- Verified `6/6` primary keys, `0` orphan foreign keys (`ANTI JOIN`), and exact fixed-point `DECIMAL(24,4)` totals matching raw sums (`45.60B` local, `36.23M` USD).
- KG-only OLAP confirmed median cereal prices climbed `$0.66` to `$0.79/kg` across `2022-2025`.

---

### Slide 6 - Why We Focused on Core Dietary Staples (`fig2`)
- Sequential filter cascade (`3.67M` -> `2.51M` `actual` -> `2.40M` `Retail` -> `2.24M` food -> `1,167,380` Core Staples).
- Fresh produce swings `14.30` pp IQR (`22.29%` spikes) on harvest seasons; Core Staples share tighter `3.04-6.07` pp IQR (`929,708` modeling pairs).

---

### Slide 7 - Target Definition and Past-Only Features (`fig4`)
- Exact 1-month calendar pairs without bridged gaps (`11.74%` spikes); older missing lags kept as `NaN` for train-only imputation inside pipelines.
- Four feature groups observed at month `t`: own lags and 6-month volatility, relative local-to-national price index, province/basket/national spillovers, and local-vs-USD difference + calendar month.

---

### Slide 8 - Chronological Validation, Imbalance Handling & Overfitting Check (`fig5`)
- Strict forward split: Train `<= 2022` (`618,298` rows, `12.2%` spikes), Validation `2023-2024` (`198,267` rows, `11.3%`), Holdout `2025-2026` (`113,143` rows, `9.9%`).
- **Imbalance & Tuning:** Applied `class_weight="balanced"` (~8.2x minority weighting without synthetic SMOTE leakage), selected `max_depth = 8` on Validation (`0.7632` peak AUC before overfitting past depth 8), and tuned probability thresholds (`0.60`/`0.65`) strictly on Validation.

---

### Slide 9 - Holdout Model Comparison (`N = 113,143`)
- `Baseline (always stable)`: `0.901` accuracy, `0.000` recall/F1, `0.500` ROC-AUC, `0.099` PR-AUC.
- `Logistic Regression`: `0.767` ROC-AUC, `0.263` PR-AUC, `0.337` F1.
- `Decision Tree (depth 8)`: `0.784` ROC-AUC, `0.286` PR-AUC, `0.349` F1.
- `Random Forest (n=100, d=12)`: **`0.805` ROC-AUC, `0.331` PR-AUC, `0.572` recall, `0.366` F1 (`-0.012` overfit gap; Colab check `0.805` AUC / `0.367` F1)**, outperforming every simpler model across ranking and F1.

---

### Slide 10 - Monthly Watchlists and Threshold Trade-Offs (`fig7`)
- **Top 10% Watchlist:** `11,307` pairs -> `34.6%` precision (`3.5x` base rate) & `35.0%` recall.
- **Top 15% Watchlist:** `16,963` pairs -> `30.1%` precision & `45.7%` recall (`0.362` F1).
- **Tuned Cutoff (`0.60`):** `57.2%` recall (`6,391` true alerts caught vs `0` for baseline) at `26.9%` precision (`0.366` F1).

---

### Slide 11 - Key Drivers and Real Holdout Alerts
- Top drivers: 6-month volatility (`12.6%`), national commodity trend (`12.5%`), country seasonal history (`9.3%`), and relative price index (`9.1%`).
- **10 out of 10** highest-probability Holdout alerts (`0.898-0.903`) spiked next month (`+12.50%` ZMB Beans, `+1,096.05%` CAF Groundnuts, `+108.33%` ETH Vegetable Oil, `+159.07%` TCD Maize).

---

### Slide 12 - Insights, Recommendations, Limitations and Next Steps
- **Insights (So-What):** Use Top-10% watchlists for tight analyst budgets or `0.60` threshold for broader warning triage one month ahead of reactive alerts; isolate units and currencies cleanly.
- **Limitations & Next Steps:** Price-only features miss external droughts, conflict, and sudden FX drops; `2026` coverage falls after March; RF used a `250k` (`40.4%`) Train subsample for Colab RAM; join CHIRPS rainfall/NDVI, ACLED conflict, and FX rates onto `(date_key, market_key)` next.
