# Predicting Food Price Spikes in Ethiopian Markets (KDD Final Project)

**Course:** Knowledge Discovery and Data Mining (KDD)  
**Team Leader:** Yeabsira Kayel (0170/24)  
**Team Members:**
- Saliha Abdo (0159/24) — Source Data Exploration
- Feven Workayehu (0126/24) — Star Schema & Data Warehouse
- Hosana Endalkachew (0130/24) — EDA & Data Preparation
- Enaya Hussien (0118/24) — Modeling & Evaluation

## Initial Project Scope

Our submitted project proposal investigates whether historical WFP Ethiopia food price movements (`2000–2026`) can identify significant next-month price spikes across Ethiopian markets using DuckDB, Pandas, Polars, and introductory classification models (Logistic Regression and Decision Tree compared against a majority baseline).

## Environment Setup

Verified locally with Python 3.14.4:

```powershell
python -m pip install -r requirements.txt
```

Place `wfp_food_prices_eth.csv` and `wfp_markets_eth.csv` under `data/raw/` (ignored by Git per course setup guidelines).

## Planned Structure

- `docs/` — topic submission, decisions, and literature notes
- `data/` — data documentation and local raw CSVs (gitignored)
- `src/` — source audit, DuckDB star schema, EDA, and preprocessing modules
- `tests/` — validation checks
