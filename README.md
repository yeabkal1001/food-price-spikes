# Predicting Monthly Food Price Spikes in Global Markets Using Machine Learning

**Course:** Knowledge Discovery & Data Mining (KDD) — Final Project  
**Group Participants:**  
- **Yeabsira Kayel (`0170/24`)** — Team Lead, Integration, Docs, QA  
- **Saliha Abdo (`0159/24`)** — Source Data Exploration & Quality Audit  
- **Feven Workayehu (`0126/24`)** — DuckDB Star Schema & OLAP Warehouse  
- **Hosana Endalkachew (`0130/24`)** — EDA & Feature/Target Preparation  
- **Enaya Hussien (`0118/24`)** — Classification Modeling, Validation & Evaluation  

---

## Project Overview

This repository implements an end-to-end **Knowledge Discovery and Data Mining (KDD)** binary classification pipeline on the **World Food Programme (WFP) Global Food Prices Database (2015–2026)** (`3,668,967` observations across `96` countries, `4,629` markets, and `872` commodities in 12 annual CSVs).

The objective is to predict **whether a retail staple food commodity (`cereals and tubers`, `pulses and nuts`, `oil and fats`) in a given market will experience a monthly price spike (`>= +10%`) in the next calendar month (`t + 1`)**, using only strictly past price history, volatility, market-country momentum, and seasonality known at month `t`.

### Alignment with Course Scope (`01`–`04` Workflow)
1. **Multi-File Integration & Source Audit (`raw` schema):** DuckDB glob ingestion + Polars lazy `scan_csv`, schema verification across 12 annual files (`464.85 MB`), missingness audit, currency-switch detection, and identifying the partial/anomalous 2026 tail (`2026-04` to `2026-12`).
2. **Dimensional Modeling & OLAP (`dw` schema):** 4-step Kimball star schema in DuckDB (`dim_date`, `dim_market`, `dim_commodity`, `dim_unit`, `dim_price_type`, and `fact_prices`), declared primary keys, `ANTI JOIN` zero-orphan validation, sum reconciliation, and OLAP `ROLLUP`, `SLICE`, `DICE`, and `DRILL-DOWN` queries.
3. **EDA & Leakage-Free Data Preparation:** Pandas vs. Polars validation, sequential KDD Stage-1 data selection cascade, category IQR dispersion analysis, currency-partitioned calendar-adjacent (`t -> t+1`) target construction, and strictly past-only features (`1m–12m` lags, volatility `cv6`, Market Relative Price Index, `admin1`/market-basket spillovers, and `fx_wedge_1m` local-vs-USD divergence).
4. **Chronological Classification & Top-K Watchlist Triage:** Leakage-safe chronological splits (Train `2015–2022` `618,298` rows, Validation `2023–2024` `198,267` rows, untouched Holdout Test `2025–2026-03` `113,143` rows) comparing `DummyClassifier`, `LogisticRegression`, `DecisionTreeClassifier`, and `RandomForestClassifier` (fit on a `250,000`-row / `40.4%` subsample of Train; `0.805` ROC-AUC, `0.331` PR-AUC), plus Top-`10%`/`15%`/`20%` monthly watchlist capacity ranking (`34.3%–34.6%` precision at Top `10%`).

---

## Repository Contents

- [`WFP_Global_Food_Price_Spikes_KDD.ipynb`](WFP_Global_Food_Price_Spikes_KDD.ipynb) — Complete, locally executed 76-cell modular KDD notebook (`51` code + `25` markdown, averaging `17.5` lines per code cell) with all saved outputs, validation assertions, and 8 embedded charts matching the professor's `01`–`04` teaching style.
- [`WFP_Global_Food_Price_Spikes_Colab_Clean.ipynb`](WFP_Global_Food_Price_Spikes_Colab_Clean.ipynb) — Identical 76-cell unexecuted clean notebook (zero saved outputs or execution counts) with Google Colab PC upload (`UPLOAD_FROM_COMPUTER = True`), Google Drive, and `kagglehub` support.
- [`reports/Final_Project_Report.md`](reports/Final_Project_Report.md) — Full written report covering Abstract, Introduction & Literature Review, EDA & Data Preparation, Implementation & Results, Insights & Recommendations, and Limitations & Next Steps.
- [`reports/Presentation_Slides.md`](reports/Presentation_Slides.md) — Structured slide-by-slide deck for a 10-minute presentation + 5-minute Q&A.
- `reports/figures/` — Generated EDA, overfitting, ROC/PR, confusion-matrix, threshold-scan, and feature-importance figures.

---

## Dataset Setup (Local & Google Colab)

**Source:** [Global Food Prices Database (WFP) on Kaggle](https://www.kaggle.com/datasets/abhishekgupta56447/global-food-prices-database-wfp) (`wfp_food_prices_global_2015.csv` through `wfp_food_prices_global_2026.csv`).

### Running Locally
```bash
pip install -r requirements.txt
# Ensure the 12 CSV files are in ../archive (1) or ./data/raw
jupyter notebook WFP_Global_Food_Price_Spikes_KDD.ipynb
```

### Running in Google Colab
1. Open `WFP_Global_Food_Price_Spikes_KDD.ipynb` in Google Colab.
2. Provide the dataset using any of three built-in paths in Cell 1:
   - **Upload from your computer:** Set `UPLOAD_FROM_COMPUTER = True` in Cell 1 (or let the fallback prompt appear) and select either **`archive (1).zip`** or the **12 CSV files** directly.
   - **Google Drive:** Mount Drive containing `archive (1)/wfp_food_prices_global_*.csv`.
   - **Kaggle automatic download:** Leave `AUTO_DOWNLOAD_KAGGLE = True` so `kagglehub` pulls the dataset automatically.
3. Click **Runtime -> Run all**. All helper functions are self-contained inside the notebook (zero external `src/` module imports required).
