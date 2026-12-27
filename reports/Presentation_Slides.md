# Predicting Monthly Food Price Spikes in Global Markets Using Machine Learning
## Presentation Deck (10-Minute Talk + 5-Minute Q&A)

---

### Slide 1 — Title & Team
- **Title:** Predicting Monthly Food Price Spikes in Global Markets Using Machine Learning: A Classification Analysis of Historical WFP Food Prices (`2015–2026`)
- **Course:** Knowledge Discovery & Data Mining (KDD) Final Project
- **Group:** Yeabsira Kayel (`0170/24` — Team Lead), Saliha Abdo (`0159/24`), Feven Workayehu (`0126/24`), Hosana Endalkachew (`0130/24`), Enaya Hussien (`0118/24`)
- **Speaker Note:** State our shift from monitoring spikes *after* they happen (reactive indicators) to forecasting next-month binary spike risk (`>= +10%`) one month ahead across global WFP markets.

---

### Slide 2 — Business Context & Literature Motivation
- **Why It Matters:** Sudden food inflation hurts household purchasing power first in low- and middle-income food markets.
- **Monitoring Gap:** Institutional systems (**WFP ALPS**, **FAO FPMA**) detect anomalies once prices breach historical norms; anticipatory early warning requires **predictive classification (`t -> t+1`)**.
- **Core Questions:**
  1. Can 12 annual global CSVs integrate cleanly into a unit/currency-safe star schema?
  2. How do volatility and spike frequencies vary across food categories and seasons?
  3. Can class-scope classifiers beat a majority baseline on an untouched future `2025–2026` holdout?

---

### Slide 3 — Multi-File Data Audit (`raw` Schema, `3.67M` Rows)
- **Scale:** 12 annual files (`2015–2026`), **`464.85 MB`**, **`3,668,967` rows**, `96` countries, `4,629` markets, `872` commodities, `170` units, `83` currencies.
- **Big Data Tooling:** Polars lazy `scan_csv` completed category aggregation in **`0.32s`** vs. **`5.68s`** for eager Pandas `concat`.
- **4 Quality Catches:**
  - `0` grain duplicates on `(date, market_id, commodity_id, unit, pricetype)` (`100%` stamped on the `15th`).
  - `5,415` `usdprice` nulls isolated to `SOM/SLS` & `MDA/PRB` (local `price > 0` everywhere).
  - **`7` multi-currency countries** (`ZWE`, `SOM`, `MDA`, etc.) → must partition series by `currency`.
  - **Incomplete 2026 tail** after `2026-03-15` + **`3,030` `SYR`-only rows on `2026-12-15`** → cut off at `2026-03-15`.

---

### Slide 4 — DuckDB Star Schema & OLAP Validation (`dw` Schema)
- **Kimball Design:** 5 Dimensions (`dim_date`, `dim_market`, `dim_commodity`, `dim_unit`, `dim_price_type`) + `dw.fact_prices`.
- **100% Verification Passed:**
  - `6/6` Primary Keys verified in `duckdb_constraints()`.
  - `3,668,967` exact row reconciliation & exact `SUM(price)` (`45.60B`) / `SUM(usdprice)` (`36.23M`) parity.
  - **`0` orphan foreign keys** via `ANTI JOIN` across all 5 dimensions.
- **OLAP Rule:** Never average raw local prices across incompatible units or currencies—use observation counts and `KG`-only median `usdprice`.

---

### Slide 5 — Stage 1 Selection & Category Dispersion (`EDA`)
- **Visuals:** `figures/fig1_data_selection_and_coverage.png` & `figures/fig2_category_dispersion_and_spike_rates.png`
- **Filter Cascade:** `3.67M` raw → `2.51M` `actual` → `2.40M` `Retail` → `2.40M` `<= 2026-03-15` → `2.24M` food only → **`1,167,380` Core Dietary Staples**.
- **Why Core Staples (`cereals & tubers`, `pulses & nuts`, `oil & fats`)?**
  - `vegetables and fruits` has `14.30` pp monthly IQR (`22.29%` spikes), reflecting routine perishability.
  - Core staples show coherent `3.04–6.07` pp IQR (`8.47%–13.75%` spikes) and keep **`929,708`** modeling pairs (`86` countries).

---

### Slide 6 — Leakage-Free Target & Past-Only Features
- **Visuals:** `figures/fig3_seasonality_and_top_countries.png` & `figures/fig4_monthly_pct_change_distribution.png`
- **Strict Calendar Adjacency:** Partition by `(market_id, commodity_id, unit, currency)`; require `date_diff('month', t, t+1) == 1` (`0` bridged gaps).
- **Target:** `is_spike = 1` if `next_pct_change >= +10%` (`11.74%` overall).
- **Past-Only Predictors (`21` numeric + `3` categorical):** `1m/2m/3m/6m/12m` lags (`NaN` preserved for train-only imputation), `cv6`, `ratio_ma6`, `z12_price`, `pos_in_12m_range`, expanding `past_spike_rate`, **`relative_price_index` (`price / national_avg_price`)**, **`admin1` & market-basket spillovers**, **`fx_wedge_1m` (`local - usd 1m%`)**, plus one-hot `target_month`, `category`, `countryiso3`.

---

### Slide 7 — Chronological Validation & Complexity Control
- **Visual:** `figures/fig5_decision_tree_depth_overfitting.png`
- **No Random Splitting:**
  - **Train (`<= 2022`):** `618,298` rows (`12.20%` spikes)
  - **Validation (`2023–2024`):** `198,267` rows (`11.34%` spikes)
  - **Holdout Test (`2025–2026-03`):** `113,143` rows (`9.87%` spikes)
- **Overfitting Check:** Decision Tree depth scan (`[2..12]`) peaks cleanly on Validation at **`max_depth = 8`** (`Train AUC = 0.7787`, `Val AUC = 0.7632`), after which deeper trees overfit (`depth=12`: `0.8034` vs `0.7544`).

---

### Slide 8 — Final Holdout Test Results (`2025–2026-03`)
- **Visual:** `figures/fig6_roc_and_pr_curves.png`

| Model | Val Th | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Baseline (always stable)` | 0.50 | 0.901 | 0.000 | 0.000 | 0.000 | 0.500 | 0.099 |
| `Logistic regression` | 0.60 | 0.774 | 0.237 | 0.584 | 0.337 | 0.767 | 0.263 |
| `Decision tree (depth 8)` | 0.65 | 0.812 | 0.265 | 0.511 | 0.349 | 0.784 | 0.286 |
| **`Random forest`** | **0.60** | **0.804** | **0.269** | **0.572** | **0.366** | **0.805** | **0.331** |

- **Takeaway:** Majority baseline gets `90.1%` accuracy by missing **100% of spikes**; Random Forest reaches **`0.805` ROC-AUC** and **3.3× PR-AUC lift (`0.331` vs. `0.099`)** with `-0.012` generalization gap.

---

### Slide 9 — Threshold Calibration & Top-K Watchlist Triage
- **Visual:** `figures/fig7_confusion_matrices_and_thresholds.png`
- **Threshold Scan (`th=0.60`):** Catches **`57.2%` of real spikes** (`Precision = 0.269`, `F1 = 0.366`) one month ahead.
- **Top-K Monthly Capacity Watchlist (Holdout):**
  - **Top 10%** (`11,307` alerts): **`34.3%` precision** (**3.5× lift**), `34.7%` recall.
  - **Top 15%** (`16,963` alerts): **`30.1%` precision**, `45.7%` recall (`F1 = 0.363`).
  - **Top 20%** (`22,623` alerts): **`27.1%` precision**, `54.9%` recall (`F1 = 0.363`).

---

### Slide 10 — What Drives Spikes & Geographic Generalization
- **Visual:** `figures/fig8_feature_importance_and_region_perf.png`
- **Top Drivers (`Random Forest`):** `cv6` (`12.6%`), `national_comm_lag1_pct` (`12.0%`), `relative_price_index` (`9.4%`), and `country_same_month_spike_rate` (`9.4%`) lead split importance.
- **Category & Severe-Shock Sensitivity:** Strong holdout AUC across `oil & fats` (`0.831`), `cereals & tubers` (`0.805`), `pulses & nuts` (`0.774`), and **`0.828` ROC-AUC** on severe `>= +15%` shocks.
- **Top-10 Alerts:** **9 out of 10** highest-probability Holdout alerts (`0.899–0.908`) experienced genuine surges (`+22.9%` to `+2300.0%`).

---

### Slide 11 — Insights & Recommendations ("So What")
1. **Use Top-K Watchlists for Finite Capacity:** Inspecting just the **Top 10%–15%** highest-risk series each month captures `35%–46%` of upcoming spikes at `30%–35%` precision a full month ahead of reactive alerts.
2. **Track National & Regional Spillovers (`admin1 -> country`):** Multi-market commodity acceleration (`national_comm_lag1_pct`) and relative price ratios (`relative_price_index`) strongly anticipate next-month surges.
3. **Never Pool Currencies or Units:** Currency-partitioned (`market, commodity, unit, currency`) pipelines eliminate artificial spikes during FX transitions.

---

### Slide 12 — Honest Limitations, Next Steps & Q&A
- **Limitation 1 (Price-Only Ceiling):** Without exogenous shocks (drought/NDVI, conflict events, FX devaluations, fuel hikes), Holdout precision sits at `26.9%` (`th=0.60`) / `34.3%` (Top-10%) because sudden external triggers aren't in historical prices.
- **Limitation 2 (Sparse Countries & 2026 Tail):** Very-low-spike countries (`GMB 1.9%`, `IDN 0.7%`) remain harder to calibrate (`IDN` reached `0.780` ROC-AUC); reporting drops after `2026-03`.
- **Limitation 3 (Random Forest Subsample):** Trained on a reproducible `250,000`-row sample (`40.4%` of the `618,298` training set) to keep Colab fast and memory-safe.
- **Next Steps:** Join satellite rainfall/NDVI, exchange-rate indices, and conflict alerts onto `(date_key, market_key)` and monitor monthly drift post-deployment.
