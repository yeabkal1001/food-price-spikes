# Multi-Commodity Food Price Dynamics and One-Month-Ahead Forecasting Across Ethiopian Markets

**Course:** Knowledge Discovery and Data Mining (KDD) — **Mid-Project Checkpoint (~55%–60%)**  
**Primary analysis:** Supervised regression for one-month-ahead food-price percentage-change forecasting  
**Team Leader:** Yeabsira Kayel (0170/24)  
**Team Members:**
- Saliha Abdo (0159/24) — Source Data Exploration
- Feven Workayehu (0126/24) — Star Schema & Data Warehouse
- Hosana Endalkachew (0130/24) — EDA & Data Preparation
- Enaya Hussien (0118/24) — Modeling & Evaluation

## Research Question

*Can historical price movements, commodity characteristics, market information, and seasonal patterns improve one-month-ahead food-price forecasts across Ethiopian markets compared with a no-change baseline, and how do forecast errors vary by market and commodity?*

*(Project evolution note: Our submitted Dec 7 proposal framed this as binary spike classification. During initial auditing and EDA, the team observed sharp dispersion differences across food categories and measurement units, leading us to pivot provisionally to percentage-change regression. See `docs/scope_decision_log.md` and Issue #4 for rationale and pending instructor confirmation.)*

## Current Checkpoint Status (~55%–60%)

- **Completed:** Source data audit (`66,125` rows, `327` markets), DuckDB 5-dimension star schema + 6 declared PKs + OLAP queries, sequential filtering (`66,125 -> 52,245`), Pandas/Polars parity check (`21/21`), unit-aware EDA plots, `>100%` price-jump audit (all retained), calendar-aligned target/lag prep (`41,650` adjacent pairs across `1,723` forecastable series), non-leakage unit tests (`6/6` passing), and locally executed checkpoint notebook through Section 6.
- **Deferred to Sprint 2:** Expanding chronological cross-validation (`2021`–`Sep 2025`), model training (Persistence, Linear Regression, Decision Tree, Random Forest), locked `Oct 2025–Sep 2026` holdout evaluation, final report (`final_report.md`), and presentation slides. See `docs/checkpoint_status.md`.

## Data & Provenance

We use the **WFP Food Prices for Ethiopia** dataset from [Humanitarian Data Exchange (HDX)](https://data.humdata.org/dataset/wfp-food-prices-for-ethiopia) (`wfp_food_prices_eth.csv` and `wfp_markets_eth.csv`). Verified copies belong in `data/raw/` (excluded from Git via `.gitignore`). See `data/README.md` for SHA-256 digests and snapshot caveats (`2026-07-15` HDX metadata vs `2026-09-15` local snapshot).

## Setup & Checkpoint Verification

Verified locally with Python `3.14.4`:

```powershell
python -m pip install -r requirements.txt
python -m src.source_audit
python -m src.warehouse
python -m src.eda_prep
python -m src.target_prep
python -m unittest discover -s tests -v
```

To re-execute the checkpoint notebook locally:

```powershell
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 WFP_Multi_Commodity_Food_Price_Forecasting.ipynb
```

## Repository Map

- `WFP_Multi_Commodity_Food_Price_Forecasting.ipynb` — executed mid-project notebook (Sections 1–6)
- `docs/` — Dec 7 proposal (`topic_proposal.md`), scope pivot (`scope_decision_log.md`), `literature_review.md`, `modeling_protocol.md`, `checkpoint_status.md`
- `data/` — HDX provenance (`README.md`), `STAR_SCHEMA.md`, and gitignored raw CSVs under `data/raw/`
- `src/` — `source_audit.py`, `warehouse.py`, `eda_prep.py`, `target_prep.py`
- `tests/` — `test_checkpoint.py`
- `outputs/tables/` & `outputs/figures/` — audited tables and initial EDA figures
