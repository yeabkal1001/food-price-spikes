# Multi-Commodity Food Price Dynamics and One-Month-Ahead Forecasting Across Ethiopian Markets

**Course:** Knowledge Discovery and Data Mining (KDD)  
**Primary analysis:** Supervised regression for one-month-ahead food-price percentage-change forecasting  
**Team Leader:** Yeabsira Kayel (0170/24)  
**Team Members:**
- Saliha Abdo (0159/24) — Source Data Exploration
- Feven Workayehu (0126/24) — Star Schema & Data Warehouse
- Hosana Endalkachew (0130/24) — EDA & Data Preparation
- Enaya Hussien (0118/24) — Modeling & Evaluation

## Research Question

*Can historical price movements, commodity characteristics, market information, and seasonal patterns improve one-month-ahead food-price forecasts across Ethiopian markets compared with a no-change baseline, and how do forecast errors vary by market and commodity?*

*(Note: Our Dec 7 submission originally proposed binary spike classification. After source auditing and dispersion analysis, the team pivoted to next-calendar-month percentage-change regression—see `docs/scope_decision_log.md` and Issue #4 for rationale and pending instructor confirmation.)*

## Data & Provenance

We use the **WFP Food Prices for Ethiopia** dataset from [Humanitarian Data Exchange (HDX)](https://data.humdata.org/dataset/wfp-food-prices-for-ethiopia) (`wfp_food_prices_eth.csv` and `wfp_markets_eth.csv`). Verified local copies live in `data/raw/` (excluded from Git via `.gitignore`). See `data/README.md` for SHA-256 digests and snapshot caveats (`2026-07-15` HDX metadata vs `2026-09-15` local CSV).

## Environment Setup

Verified locally with Python 3.14.4:

```powershell
python -m pip install -r requirements.txt
```

## Planned & Active Structure

- `docs/` — Dec 7 topic proposal, scope pivot log, literature review, and checkpoint status
- `data/` — provenance documentation, star-schema spec, and gitignored raw CSVs
- `src/` — source audit (`source_audit.py`), DuckDB warehouse (`warehouse.py`), EDA/prep (`eda_prep.py`)
- `tests/` — checkpoint verification tests
- `outputs/` — audited summary tables and EDA figures
