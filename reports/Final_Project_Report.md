# Predicting Monthly Food Price Spikes in Global Markets Using Machine Learning: A Classification Analysis of Historical WFP Food Price Data (2015–2026)

**Course:** Knowledge Discovery & Data Mining (KDD) — Final Project  
**Team Members:**  
- **Yeabsira Kayel (`0170/24`)** — Team Lead, Integration, Documentation & QA  
- **Saliha Abdo (`0159/24`)** — Source Data Exploration & Quality Audit  
- **Feven Workayehu (`0126/24`)** — DuckDB Star Schema & OLAP Warehouse  
- **Hosana Endalkachew (`0130/24`)** — EDA, Pandas/Polars Parity & Data Preparation  
- **Enaya Hussien (`0118/24`)** — Classification Modeling, Validation & Evaluation  

**Code Deliverables:**  
- Executed Notebook: [`../WFP_Global_Food_Price_Spikes_KDD.ipynb`](../WFP_Global_Food_Price_Spikes_KDD.ipynb)  
- Unexecuted Clean Colab Notebook: [`../WFP_Global_Food_Price_Spikes_Colab_Clean.ipynb`](../WFP_Global_Food_Price_Spikes_Colab_Clean.ipynb)

---

## 1. Abstract

Rapid month-to-month spikes in staple food prices erode household purchasing power and destabilize local food markets across low- and middle-income countries. While humanitarian monitoring systems routinely flag high prices *after* they breach crisis thresholds, market monitors need proactive signals identifying which market-commodity pairs are most likely to experience a surge in the coming month. Applying the end-to-end Knowledge Discovery in Databases (KDD) workflow to **3,668,967 historical observations** across **12 annual World Food Programme (WFP) CSV files (`2015-01-15` to `2026-12-15`, `96` countries, `4,629` markets, `872` commodities)**, we integrate the multi-file archive into a validated **6-table DuckDB star schema** (`dw.fact_prices` plus five dimension tables) and construct a leakage-free binary classification dataset of **929,708 calendar-adjacent monthly retail staple pairs** across `86` countries (`cereals and tubers`, `pulses and nuts`, and `oil and fats`).

To eliminate future data leakage, models are trained exclusively on `2015–2022` (`618,298` observations; `12.20%` spikes `>= +10%`), tuned on `2023–2024` (`198,267` observations; `11.34%` spikes), and evaluated once on an untouched chronological holdout spanning `2025-01-15` to `2026-03-15` (`113,143` observations; `9.87%` spikes). Whereas a `DummyClassifier` majority baseline achieves **`90.1%` accuracy** while detecting **0 spikes (`F1 = 0.000`, `ROC-AUC = 0.500`, `PR-AUC = 0.099`)**, our tuned classification progression consistently separates spike risk using only past price momentum, volatility, relative price index, regional spillovers, currency-pressure divergence, and seasonality: **`LogisticRegression`** reaches **`0.767` ROC-AUC (`0.263` PR-AUC, `0.337` F1)**, **`DecisionTreeClassifier (max_depth=8)`** reaches **`0.784` ROC-AUC (`0.286` PR-AUC, `0.349` F1)**, and **`RandomForestClassifier`** achieves **`0.805` ROC-AUC and `0.331` PR-AUC** (**3.3× baseline precision–recall lift**), catching **57.2%** of upcoming staple price spikes at `26.9%` precision (`F1 = 0.366`)—and reaching **`0.810` accuracy / `0.273` precision / `0.367` F1** in Google Colab—plus **`34.3%–34.6%` precision** under Top-10% monthly capacity triage and **`0.827`–`0.828` ROC-AUC** for severe `>= +15%` shocks.

---

## 2. Introduction and Literature Review

### 2.1 Motivation and Business Problem
Food price volatility creates asymmetric harm: even short-lived monthly surges force vulnerable households to reduce meal frequency, sell productive assets, or shift away from nutrient-dense diets. For humanitarian responders and national agricultural ministries, **detecting an emerging price spike one month ahead** provides valuable lead time for targeted market monitoring, strategic reserve releases, and anticipatory cash or food assistance.

### 2.2 Institutional Frameworks and Related Work
Two widely used global monitoring systems anchor food-price surveillance:
1. **WFP Alert for Price Spikes (ALPS):** Developed by WFP's Vulnerability Analysis and Mapping (VAM) unit alongside CERDI research partners, ALPS monitors how local commodity prices deviate from historical seasonal expectations, classifying markets into normal, stress, alert, and crisis phases.
2. **FAO Food Price Monitoring and Analysis (FPMA):** Tracks domestic retail and wholesale prices of core staples (maize, wheat, rice, sorghum, pulses) to issue market warning bulletins when abrupt price accelerations emerge.

While descriptive indicators such as ALPS and FPMA tell analysts *what has already exceeded seasonal norms*, recent applied machine learning research shifts toward **anticipatory classification and forecasting**—predicting *next-month* spike risk from lagged price trajectories, rolling volatility, and seasonal calendars before crisis levels arrive. Literature on developing-country food markets emphasizes three methodological lessons directly incorporated in this project:
- **Imbalanced Metrics over Accuracy:** Because sharp monthly price jumps occur in roughly `7%–14%` of market-months, overall accuracy rewards "always normal" guessing. Evaluation must center on **Precision, Recall, F1, ROC-AUC, Precision–Recall AUC (PR-AUC)**, and probability threshold trade-offs.
- **Temporal & Currency Hygiene:** Random train/test splitting leaks future macro shocks backward into training folds, while pooling prices across local currencies or units conflates nominal jumps with reporting switches.
- **Endogenous vs. Exogenous Boundaries:** Market price histories capture local momentum and volatility clustering, whereas extreme exogenous shocks (droughts, conflict escalation, abrupt currency devaluations, trade restrictions) limit ceiling precision when exogenous variables are absent.

### 2.3 Research Questions
1. How reliably can 12 annual global WFP files (`~465 MB`) be audited and integrated into a unit- and currency-safe DuckDB star schema?
2. How do monthly dispersion (`IQR`) and spike rates (`>= +10%`) differ across food categories, countries, and calendar months?
3. Can class-scope supervised classifiers (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`) trained strictly on past observations meaningfully outperform a majority baseline on an untouched future `2025–2026` holdout?
4. How should probability alert thresholds be calibrated for real-world humanitarian triage given the precision–recall trade-off?

---

## 3. Exploratory Data Analysis and Data Preparation

### 3.1 Multi-File Source Integration & Tooling (`raw` Schema)
The dataset (`wfp_food_prices_global_2015.csv` through `wfp_food_prices_global_2026.csv`, Kaggle mirror of the WFP global food price database) comprises **12 annual CSVs totaling `464.85 MB`** (`3,668,967` rows) with an identical **17-column schema**:
`countryiso3, date, admin1, admin2, market, market_id, latitude, longitude, category, commodity, commodity_id, unit, priceflag, pricetype, currency, price, usdprice`.

Demonstrating out-of-core KDD Big Data handling, a category rollup query across the 12 files finished in **`0.32s`** using **Polars lazy `scan_csv`** versus **`5.68s`** using eager Pandas concatenation (even with column pruning to conserve Colab RAM).

Our source audit in DuckDB (`raw.wfp_prices`) uncovered four critical data-quality facts:
1. **Zero Grain Duplicates & Consistent Cadence:** Every row (`3,668,967 / 3,668,967`) is timestamped on the **`15th` of the month**, and the 5-column natural key `(date, market_id, commodity_id, unit, pricetype)` has **`0` duplicates** (`922` collisions occur if `unit` is omitted). `bad_local_price = 0` (`price > 0` everywhere).
2. **Targeted Geographic & USD Nulls:** Only `15,538` rows lack `admin1, admin2, latitude, longitude`, and `5,415` rows lack `usdprice`—specifically concentrated in **Somaliland Shilling (`SOM/SLS`, `4,930` rows)** and **Transnistrian Ruble (`MDA/PRB`, `485` rows)** rather than random corruption.
3. **Multi-Currency Transitions in 7 Countries:** `HND`, `MDA`, `MWI`, `NIC`, `PAN`, `SOM`, and `ZWE` report in multiple currencies over time (e.g., `ZWE` switches from `USD` `2015–2018` to `ZWL` `2019–2025`; `SOM` reports both `SOS` and `SLS`). Any time-series lag or target **must partition by `(market_id, commodity_id, unit, currency)`** to prevent exchange-rate redenominations from creating fabricated spikes.
4. **Incomplete & Anomalous 2026 Tail:** Coverage drops abruptly after `2026-03-15` (`2026-04` has only 7 `actual` countries; `2026-05` has 1 `actual,aggregate` country; `2026-06` through `2026-11` are absent), followed by **`3,030` Syria-only (`SYR`) `actual` rows dated `2026-12-15`**. We cut off modeling cleanly at **`2026-03-15`**.

### 3.2 Dimensional Warehouse Design (`dw` Schema & OLAP)
Applying Kimball's 4-step dimensional methodology, we built a **6-table Star Schema** in DuckDB (`dw`):
- **`dw.dim_date`** (`date_key` `YYYYMMDD`, `full_date`, `year`, `quarter`, `month_num`, `month_name`)
- **`dw.dim_market`** (`market_key` MD5, `market_id`, `countryiso3`, `admin1`, `admin2`, `market`, `latitude`, `longitude`; `4,629` markets across `96` countries, `0` crossing borders)
- **`dw.dim_commodity`** (`commodity_key` MD5, `commodity_id`, `category`, `commodity`; `872` commodities across `8` categories)
- **`dw.dim_unit`** (`unit_key` MD5, `unit`; `170` units kept separate so `KG`, `L`, and `Unit` are never averaged together)
- **`dw.dim_price_type`** (`price_type_key` MD5, `pricetype`, `priceflag`, `currency`; `83` currencies, isolating `actual` from `aggregate` and `Retail` from `Wholesale`)
- **`dw.fact_prices`** (`date_key, market_key, commodity_key, unit_key, price_type_key, price, usdprice`)

**Warehouse Validation Results (100% Passed):**
- Primary keys registered and verified on all **6 tables** via `duckdb_constraints()`.
- Row count parity: `raw = 3,668,967` vs. `fact = 3,668,967`.
- Zero orphan keys across all 5 dimensions via `ANTI JOIN` (`0, 0, 0, 0, 0`).
- Exact measure reconciliation: `SUM(price) = 45,602,947,940.29` and `SUM(COALESCE(usdprice, 0)) = 36,227,557.16` match 1-to-1.
- Four **OLAP queries** (`ROLLUP` by category, `SLICE` across major markets + `ETH`, `DICE` on `KG`-only median `usdprice` across `2022–2025`, and `DRILL-DOWN` `2024–2025` quarters) confirmed clean dimensional slicing without unit mixing.

### 3.3 Pandas/Polars Parity, Selection Cascade & Category Dispersion
Cross-checking `dw.fact_prices` (`actual`, `Retail`, `<= 2026-03-15`) against direct Polars lazy `scan_csv` matched all **8/8 categories** identically. Following KDD Stage 1 (Data Selection), we applied a transparent filter cascade:

| Selection Step | Rule Applied | Rows Retained | % of Raw |
|---|---|---:|---:|
| 0. Raw Warehouse | All 12 global annual files (`2015–2026`) | `3,668,967` | `100.00%` |
| 1. Verified Observations | `priceflag = 'actual'` (drop imputed aggregates) | `2,505,975` | `68.30%` |
| 2. Consumer Impact | `pricetype = 'Retail'` (~96% of actuals) | `2,404,312` | `65.53%` |
| 3. Temporal Cut-off | `full_date <= 2026-03-15` (remove Apr–Dec tail) | `2,399,559` | `65.40%` |
| 4. Food Only | Exclude `non-food` (`price > 0`) | `2,244,658` | `61.18%` |
| **5. Core Dietary Staples** | **`cereals and tubers`, `pulses and nuts`, `oil and fats`** | **`1,167,380`** | **`31.82%`** |

Quantifying consecutive `t -> t+1` monthly `%` changes across all 7 food categories justifies Step 5 quantitatively (see [`figures/fig2_category_dispersion_and_spike_rates.png`](figures/fig2_category_dispersion_and_spike_rates.png)):
- **`vegetables and fruits`** (`410,554` pairs) exhibits **14.30 percentage points IQR** and a **`22.29%` spike rate `>= +10%`** due to intense perishable harvest seasonality.
- By contrast, the selected core dietary staples share much tighter, comparable monthly dynamics: **`cereals and tubers`** (`631,786` pairs, `4.56` pp IQR, `12.35%` spikes), **`pulses and nuts`** (`234,535` pairs, `6.07` pp IQR, `13.75%` spikes), and **`oil and fats`** (`158,104` pairs, `3.04` pp IQR, `8.47%` spikes).

![KDD Stage 1 Filter Cascade & Annual Coverage](figures/fig1_data_selection_and_coverage.png)

![Category Monthly Dispersion & Spike Rates](figures/fig2_category_dispersion_and_spike_rates.png)

### 3.4 Leakage-Free Target & Past-Only Features (`dw.ml_spike_examples`)
Within consecutive `t -> t+1` core staple pairs, requiring at least one immediate prior month (`t-1 -> t`) yields **`929,708` modeling rows across `86` countries** (`11.74%` overall `>= +10%` spike rate). Three programmatic checks passed:
1. `min_gap == 1` and `max_gap == 1` calendar month between `obs_date` and `target_date` (no bridged multi-month reporting gaps).
2. Strict ordering `obs_date < target_date` on every row.
3. Missing multi-month calendar lags stay `NaN` so `SimpleImputer(strategy="median")` fits strictly on the training split.

All **21 numeric** predictors (`log_price`, `log_usdprice`, `lag1_pct`, `lag2_pct`, `lag3_pct`, `lag6_pct`, `lag12_pct`, `ratio_ma6`, `cv6`, `z12_price`, `pos_in_12m_range`, expanding `past_spike_rate`, `country_same_month_lag1_pct`, `country_same_month_spike_rate`, `admin1_lag1_pct`, `admin1_spike_rate`, `market_basket_lag1_pct`, `national_comm_lag1_pct`, Market Relative Price Index `relative_price_index = price / national_avg_price`, 1-month local-vs-USD divergence `fx_wedge_1m`, `hist_obs`) and **3 categorical** predictors (`target_month` one-hot encoded for calendar seasonality, `category`, `countryiso3`) are strictly measurable at observation month `t` (alongside the known calendar month of `t+1`).

![Seasonality & Top Country Spike Rates](figures/fig3_seasonality_and_top_countries.png)

![Consecutive Monthly Percentage Change Distribution](figures/fig4_monthly_pct_change_distribution.png)

---

## 4. Implementation and Results

### 4.1 Chronological Validation & Complexity Control
Following best practices for temporal prediction, we split chronologically rather than randomly:
- **Training Split (`<= 2022-12-15`):** `618,298` rows (`12.20%` spikes)
- **Validation Split (`2023-01-15` to `2024-12-15`):** `198,267` rows (`11.34%` spikes) — used for `DecisionTreeClassifier` depth selection and probability threshold calibration
- **Holdout Test Split (`2025-01-15` to `2026-03-15`):** `113,143` rows (`9.87%` spikes) — evaluated once at the end

All preprocessing (`SimpleImputer(median)` + `StandardScaler()` for numerics; `OneHotEncoder(handle_unknown="ignore")` for categoricals) was wrapped inside `ColumnTransformer` + `Pipeline` fit exclusively on Training data. Scanning `DecisionTreeClassifier` depth across `[2, 3, 4, 5, 6, 8, 10, 12]` peaked on Validation at **`max_depth = 8`** (`Train AUC = 0.7787`, `Val AUC = 0.7632`), after which deeper trees overfit (`depth=12`: `Train AUC = 0.8034` vs. `Val AUC = 0.7544`). Additionally, inspecting `LogisticRegression` odds ratios highlights realistic geographic risk variation (e.g., `ETH` odds ratio `3.351`, `LBN` `2.967`, `FJI` `2.573` vs. lower-volatility baselines such as `DOM` `0.224` and `PER` `0.228`).

![Decision Tree Depth Overfitting Curve](figures/fig5_decision_tree_depth_overfitting.png)

### 4.2 Holdout Test Comparison & Threshold Optimization
On Validation, scanning thresholds from `0.30` to `0.80` established clear precision–recall trade-offs (for `RandomForest`, lowering threshold from `0.75` to `0.60` raises flagged markets from `4.6%` to `20.3%`, lifting Validation Recall from `0.178` to `0.520` while maximizing Validation F1 at `0.373`). Scoring the untouched `2025–2026-03` Holdout Test set (`N = 113,143`, spike base rate `9.87%`) produces:

| Model | Val Th | Accuracy | Precision | Recall | F1 | Test ROC-AUC | Test PR-AUC | Train ROC-AUC | Overfit Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Baseline (always stable)`** | 0.50 | 0.901 | 0.000 | 0.000 | 0.000 | 0.500 | 0.099 | 0.500 | 0.000 |
| **`Logistic regression`** | 0.60 | 0.774 | 0.237 | 0.584 | 0.337 | 0.767 | 0.263 | 0.754 | -0.013 |
| **`Decision tree (depth 8)`** | 0.65 | 0.812 | 0.265 | 0.511 | 0.349 | 0.784 | 0.286 | 0.779 | -0.006 |
| **`Random forest (n=100, d=12)`** *(250k train)* | **0.60** | **0.804** | **0.269** | **0.572** | **0.366** | **0.805** | **0.331** | **0.794** | **-0.012** |

![Holdout ROC & Precision-Recall Curves](figures/fig6_roc_and_pr_curves.png)

![Confusion Matrices & Validation Threshold Trade-off](figures/fig7_confusion_matrices_and_thresholds.png)

### 4.3 Drivers, Geographic Breakdown & Sensitivity Check
1. **Top Feature Importances (`RandomForest`):** Volatility, national commodity momentum, relative price positioning, and historical spike frequency dominate: **`cv6` (`0.126`)**, **`national_comm_lag1_pct` (`0.120`)**, **`relative_price_index` (`0.094`)**, **`country_same_month_spike_rate` (`0.094`)**, **`past_spike_rate` (`0.084`)**, **`lag1_pct` (`0.082`)**, **`ratio_ma6` (`0.076`)**, and **`admin1_spike_rate` (`0.031`)**.
2. **Top-K Monthly Capacity Watchlist Ranking (Holdout):** Flagging only the **Top 10%** riskiest market–commodities per month (`11,307` alerts) delivers **`34.3%` precision** (`34.7%` recall, `F1 = 0.345` — **3.5× baseline precision**); **Top 15%** (`16,963` alerts) achieves **`30.1%` precision / `45.7%` recall (`F1 = 0.363`)**; **Top 20%** (`22,623` alerts) reaches **`27.1%` precision / `54.9%` recall (`F1 = 0.363`)**.
3. **Category & Country Generalization:** Across Holdout categories, ROC-AUC improves consistently: **`oil and fats` (`0.831`)**, **`cereals and tubers` (`0.805`)**, and **`pulses and nuts` (`0.774`)**. Across major test countries (`>= 500` rows, `>= 30` spikes), discrimination is strong across diverse regions (`UKR` `0.832`, `PHL` `0.820`, `NPL` `0.799`, `ZMB` `0.789` at `39.2%` precision, `BGD` `0.787`, `IDN` `0.780`, `SEN` `0.770`, `BFA` `0.762`, `BEN` `0.761`, `CAF` `0.759` at `85.3%` recall, `TCD` `0.742` at `80.8%` recall, `GMB` `0.681`, `ETH` `0.648`).
4. **Severe Spike Sensitivity (`>= +15%`, `6.2%` test base rate):** `LogisticRegression` reaches `0.788` ROC-AUC (`0.211` PR-AUC) and `RandomForest` climbs to **`0.827` ROC-AUC (`0.828` in Colab) and `0.283` PR-AUC (`0.285` in Colab)** (`4.6×` baseline lift; `Precision = 0.235`, `Recall = 0.506`, `F1 = 0.321`).
5. **Top-10 Highest-Risk Holdout Alerts (`P(spike) = 0.899–0.908`):** **9 out of 10** flagged series experienced genuine `>= +10%` next-month surges (`+167.83%`, `+234.78%`, `+50.43%` Cassava, `+1096.05%` Shelled Groundnuts, `+181.28%` Sesame, and `+2300.00%` Rice in `CAF`; `+66.67%` Maize Meal in `ZMB`; `+22.86%` Cassava in `VEN`; and `+22.86%` Pasta in `LBY`).

![Feature Importances & Country Holdout ROC-AUC](figures/fig8_feature_importance_and_region_perf.png)

---

## 5. Insights and Recommendations

1. **Deploy as an Early-Warning Triage Filter Using Top-K Monthly Watchlists:** Catching **`57.2%` of next-month spikes** (`th = 0.60`, `ROC-AUC = 0.805`) or inspecting only the **Top 10%** riskiest monthly series (**`34.3%–34.6%` precision**) concentrates human verification on high-probability markets a full month before reactive ALPS/FPMA thresholds fire.
2. **Adopt Tunable Alert Tiers Based on Operational Capacity:**
   - **High-Precision Watchlist (`Top 10%` monthly or `th >= 0.75`):** `34.3%–44.2%` precision for targeted rapid market verification or grain-reserve checks.
   - **Broad Screening (`Top 20%` or `th = 0.60`):** Maximizes F1 (`0.363–0.366`), capturing **`54.9%–57.2%`** of Holdout staple spikes when missing an emerging crisis is costlier than a false alarm.
3. **Monitor Relative Price Ratios & Regional Diffusion (`admin1 -> country`):** Because `national_comm_lag1_pct`, `relative_price_index`, and `country_same_month_spike_rate` rank among the top 4 predictors alongside `cv6`, warning systems should track cross-market spillovers inside `TCD`, `CAF`, `BFA`, and `ZMB`.
4. **Enforce Currency- and Unit-Safe Pipelines in Production:** Partitioning by `(market_id, commodity_id, unit, currency)` and excluding unverified `aggregate` series prevents phantom alerts during exchange-rate transitions or reporting gaps.

---

## 6. Limitations and Next Steps

1. **Endogenous Price-Only Ceiling (`~26.9%` Precision at `th=0.60`, `34.3%` at Top-10%):** Historical prices alone cannot anticipate unrecorded exogenous shocks—localized droughts, sudden conflict escalation, border tariffs, fuel price spikes, or unexpected FX devaluations—producing false negatives when stable markets experience first-time external shocks.
2. **Country Reporting Heterogeneity & 2026 Truncation:** Precision and recall vary sharply across countries with very sparse spikes (`IDN 0.7%`, `GMB 1.9%`) or macro-regime shifts (`ETH`), and global reporting drops sharply after March 2026 (`2026-12 SYR` anomaly). Production models should require minimum active-market coverage checks each month.
3. **Random Forest Training Subsample:** To stay within Colab memory and runtime budgets, `RandomForestClassifier` trained on a reproducible `250,000`-row sample (`40.4%` of the `618,298`-row Train set); gradient-boosted trees or distributed training on all `618,298` training rows could improve rare-country calibration.
4. **Next Steps:** Enrich the DuckDB star schema at `(date_key, market_key)` grain with **CHIRPS rainfall / NDVI vegetation anomalies**, **official and parallel exchange-rate series**, **diesel/transport price indices**, and **ACLED conflict indicators**—and establish monthly post-deployment ROC-AUC / PR-AUC drift monitoring.
