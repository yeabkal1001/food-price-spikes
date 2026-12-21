# Mid-Project Checkpoint Status (~55%–60% Complete)

**Date:** 21 December 2026  
**Team Lead:** Yeabsira Kayel (0170/24)  
**Team Members:** Saliha Abdo (0159/24), Feven Workayehu (0126/24), Hosana Endalkachew (0130/24), Enaya Hussien (0118/24)

## Completed in Sprint 1 (58% Estimated Progress)

| Deliverable | Owner | Verification Evidence |
|---|---|---|
| Repo setup, `.gitignore`, pinned `requirements.txt`, Dec 7 proposal | Yeabsira | `docs/topic_proposal.md`, `requirements.txt` (Python `3.14.4`) |
| WFP HDX provenance, SHA-256 verification, source audit | Saliha | `src/source_audit.py` (`66,125` price rows, `327` markets, `0` grain duplicates, `0` unmatched IDs, Market `3060` nulls preserved) |
| Alternatives debate & pivot to multi-commodity `% change` regression | Enaya & Yeabsira | GitHub Issues #3 & #4, `docs/scope_decision_log.md`, `docs/literature_review.md` |
| DuckDB `raw` + `dw` 5-dim star schema (`dim_unit` added) & OLAP | Feven | `src/warehouse.py`, `data/STAR_SCHEMA.md`, `6/6` declared PKs in `duckdb_constraints()`, `0` orphans, exact sum reconciliation |
| Sequential filters (`66,125 -> 52,245`), Polars/Pandas parity, 9 EDA plots & jump audit | Hosana | `src/eda_prep.py`, `21/21` `polars_pandas_category_flag_counts.csv` parity, `205` `>100%` jumps flagged & retained |
| Calendar-aligned `t -> t+1` prep, past-only lags, Sprint-2 protocol & unit tests | Enaya | `src/target_prep.py` (`41,650` pairs across `1,723` forecastable series), `docs/modeling_protocol.md`, `6/6` `unittest` cases OK |
| Integrated & locally executed checkpoint notebook through Section 6 | Yeabsira | `WFP_Multi_Commodity_Food_Price_Forecasting.ipynb` (`15` cells, `7/7` code cells executed, `0` errors) |

## Held Back / Deferred to Sprint 2 (~42% Remaining)

- [ ] Receive instructor confirmation on shifting from binary spike classification to percentage-change regression (Issue #4).
- [ ] Verify resource-specific HDX license terms beyond dataset-level `CC BY-IGO`.
- [ ] Run expanding chronological validation (`2021`, `2022`, `2023`, `2024`, `Jan–Sep 2025`) comparing No-change persistence against Linear Regression, Decision Tree Regressor, and Random Forest Regressor (Issue #8).
- [ ] Evaluate locked final holdout (`Oct 2025–Sep 2026`), compute training-only price-level MASE, overfitting checks, and category/market/unit diagnostics.
- [ ] Draft `reports/final_report.md` (with all required course sections) and build `presentation/final_presentation.pptx`.
