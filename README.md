# Predicting Monthly Food Price Spikes in Global Markets Using Machine Learning

**Course:** Knowledge Discovery and Data Mining (KDD) - Final Project  
**Institution:** BITS College  

## Group Participants

- Yeabsira Kayel (`0170/24`) - Team Lead, Integration, Documentation, QA
- Saliha Abdo (`0159/24`) - Source Data Exploration and Quality Audit
- Feven Workayehu (`0126/24`) - DuckDB Star Schema and OLAP Warehouse
- Hosana Endalkachew (`0130/24`) - EDA and Data Preparation
- Enaya Hussien (`0118/24`) - Classification Modeling, Validation and Evaluation

---

## Project Overview

This repository contains our Knowledge Discovery in Databases (KDD) final project using the **World Food Programme (WFP) Global Food Prices Database (2015-2026)** (`3,668,967` records across `96` countries, `4,629` markets, and `872` items spread across 12 annual CSV files totaling `464.85 MB`).

Our goal is to predict **whether a retail staple food price (`cereals and tubers`, `pulses and nuts`, or `oil and fats`) in a given market will jump by 10% or more in the next calendar month (`t` to `t+1`)**, using only past price movements, recent volatility, national and regional price spillovers, relative local price ratios, and calendar seasonality known at month `t`.

### Main Summary & Results

- After auditing all 12 CSVs in DuckDB, we found `926` key collisions among directly surveyed (`actual`) rows when measurement unit is omitted, `7` countries that change currency over time, and an incomplete reporting drop after March 2026 (`2026-03-15` cut-off). We organized all raw data into a six-table DuckDB star schema (`dim_date`, `dim_market`, `dim_commodity`, `dim_unit`, `dim_price_type`, `fact_prices`) with `6/6` primary keys, `0` orphan keys, and exact fixed-point `DECIMAL(24,4)` sum parity.
- In our dual-engine benchmark (Notebook 03 pattern), lazy Polars (`pl.scan_csv`) matched eager Pandas (`0.32s` vs. `5.69s` locally) across all 8 categories. Focusing on core dietary staples keeps `1,167,380` rows and `929,708` gap-free consecutive monthly pairs across `86` countries, excluding fresh fruits and vegetables (`14.30` pp IQR harvest swings).
- Because monthly spikes occur in `11.74%` of rows overall (`9.87%` in the `2025-2026` test period), we trained strictly chronologically (`2015-2022` train on `618,298` rows, `2023-2024` validation on `198,267` rows, and `2025-2026-03` untouched holdout test on `113,143` rows) and handled class imbalance using balanced class weights (`class_weight="balanced"`), Precision-Recall AUC (`PR-AUC`), validation threshold tuning (`0.60`/`0.65`), and within-month Top-K watchlists.
- On the untouched `2025-2026` test split, the majority baseline scores `90.1%` accuracy by predicting no spike every time (`0.000` recall, `0.500` ROC-AUC, `0.099` PR-AUC). Logistic Regression reaches `0.767` ROC-AUC (`0.263` PR-AUC, `0.337` F1), depth-8 Decision Tree reaches `0.784` ROC-AUC (`0.286` PR-AUC, `0.349` F1), and Random Forest (`100` trees, depth `12`) achieves `0.805` ROC-AUC (`0.331` PR-AUC, `0.572` recall, `0.366` F1 locally and `0.367` F1 in Colab, `-0.012` overfit gap), delivering `34.6%` precision on the Top-10% monthly watchlist (`3.5` times the base rate).

---

## Where to Find Everything

| Path | Description |
|---|---|
| [`WFP_Global_Food_Price_Spikes_KDD.ipynb`](WFP_Global_Food_Price_Spikes_KDD.ipynb) | Primary locally executed 76-cell KDD notebook (`51` code + `25` markdown cells) following our course workflow (`01`-`04`). |
| [`WFP_Global_Food_Price_Spikes_Colab_Clean.ipynb`](WFP_Global_Food_Price_Spikes_Colab_Clean.ipynb) | Clean unexecuted 76-cell notebook ready to run fresh in Google Colab (supports PC zip/CSV upload, Google Drive, or Kaggle download). |
| [`WFP_Global_Food_Price_Spikes_Colab_Clean-runned inside colab.ipynb`](WFP_Global_Food_Price_Spikes_Colab_Clean-runned%20inside%20colab.ipynb) | Executed Google Colab verification run (`76/76` passing cells, `0.805` Holdout ROC-AUC). |
| [`src/`](src/) | Reusable Python modules for each stage: [`source_audit.py`](src/source_audit.py), [`warehouse.py`](src/warehouse.py), [`eda_prep.py`](src/eda_prep.py), [`features_and_model.py`](src/features_and_model.py). |
| [`tests/test_pipeline.py`](tests/test_pipeline.py) | Unit tests checking notebook cell parity, schema columns, saved PNG figures, preprocessing pipeline, and Top-K triage calculations. |
| [`docs/`](docs/) | Project records and design notes: [`topic_proposal.md`](docs/topic_proposal.md), [`scope_decision_log.md`](docs/scope_decision_log.md), [`literature_review.md`](docs/literature_review.md), [`modeling_protocol.md`](docs/modeling_protocol.md). |
| [`data/`](data/) | Dataset documentation ([`data/README.md`](data/README.md)) and star schema design ([`data/STAR_SCHEMA.md`](data/STAR_SCHEMA.md)). Raw CSVs and `.duckdb` files stay ignored via `.gitignore`. |
| [`reports/Final_Project_Report.pdf`](reports/Final_Project_Report.pdf) | Final 19-page project report exported from Word (double-spaced, max 12 pt Times New Roman, covering all six required sections). |
| [`reports/Final_Project_Report.docx`](reports/Final_Project_Report.docx) | Editable Word version of the final report ([Markdown source](reports/Final_Project_Report.md)). |
| [`reports/Final_Presentation.pptx`](reports/Final_Presentation.pptx) | Final 12-slide presentation deck with summary charts and speaker notes ([slide outline](reports/Presentation_Slides.md)). |
| [`reports/figures/`](reports/figures/) | All eight saved EDA and evaluation plots (`fig1` through `fig8`). |

---

## How to Run the Project

### 1. Download the Dataset
Download the 12 annual CSV files (`wfp_food_prices_global_2015.csv` through `wfp_food_prices_global_2026.csv`) from Kaggle:  
`https://www.kaggle.com/datasets/abhishekgupta56447/global-food-prices-database-wfp`

Place the CSVs inside `data/raw/` (or `../archive (1)/`), or keep `AUTO_DOWNLOAD_KAGGLE = True` when running in Google Colab.

### 2. Run Locally and Run Unit Tests
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
jupyter notebook WFP_Global_Food_Price_Spikes_KDD.ipynb
```

### 3. Run in Google Colab
1. Upload or open [`WFP_Global_Food_Price_Spikes_Colab_Clean.ipynb`](WFP_Global_Food_Price_Spikes_Colab_Clean.ipynb) in Google Colab.
2. Provide the dataset using any of the three options under Section 0.1:
   - Set `UPLOAD_FROM_COMPUTER = True` in Section 0.1 (the third code cell) to upload `archive (1).zip` or all 12 CSV files from your computer.
   - Or mount Google Drive containing `archive (1)/wfp_food_prices_global_*.csv`.
   - Or leave `AUTO_DOWNLOAD_KAGGLE = True` for automatic `kagglehub` download.
3. Click **Runtime -> Run all**. Every step runs inside the notebook directly without needing separate `src/` uploads.
