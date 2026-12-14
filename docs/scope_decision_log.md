# Scope and Target Evaluation Log

**Date:** 14 December 2026  
**Authors:** Enaya Hussien, Yeabsira Kayel, Saliha Abdo, Feven Workayehu, Hosana Endalkachew  
**Status:** Under team review (see GitHub Issue #3)

## Context

In our Dec 7 topic submission (`docs/topic_proposal.md`), we proposed binary food-price spike classification on the WFP Ethiopia dataset (`wfp_food_prices_eth.csv`), defining a spike via a single percentage-change threshold informed by EDA and comparing Logistic Regression and Decision Tree models against a baseline classifier.

After Saliha's initial source audit (`src/source_audit.py`), we found substantial heterogeneity across the dataset:
- **89 food commodities** across 7 food categories (plus `non-food` items such as `Day` wages and `USD/LCU` exchange rates)
- **5 food measurement units** (`100 KG`, `KG`, `Head`, `L`, `Unit`) spanning prices from `0.88` to `270,000` ETB
- **129 markets** with uneven historical spans and missing intermediate months (`Retail` starts July 2006; `Wholesale` ends October 2021)

## Candidate Modeling Formulations Evaluated

### Option A — Keep Global Binary Price-Spike Classification (Original Proposal)
- **Definition:** Binary label `1` if next-month price increases by at least a chosen threshold `T%`, `0` otherwise.
- **Pros:** Matches our submitted Dec 7 proposal directly and maps closely to Notebook 04 (`LogisticRegression` + `DecisionTreeClassifier`).
- **Concerns:** Defining a single price-spike threshold across different commodities and markets can be misleading because normal monthly price fluctuations differ considerably across perishable vegetables, grains, cooking oil, and livestock. It also discards the magnitude and direction of price changes (collapsing moderate shifts and negative drops into `0`) and forces arbitrary cutoff tuning and class imbalance sensitivity.

### Option B — Narrow to Retail White-Maize Price-Level Regression (Discussion Only)
- **Definition:** Restrict scope to a single standardized series (`Maize (white)`, `Retail`, `100 KG`, `ETB`) across high-coverage markets and forecast next-month ETB price levels directly.
- **Pros:** Eliminates cross-unit pooling (`ETB per 100 KG` everywhere) and gives easily readable ETB errors.
- **Concerns:** Discards 88 of 89 food commodities and a large share of markets, requires an arbitrary historical observation-count cutoff (risking cohort selection bias), and moves away from the broad multi-commodity market monitoring motivation of our WFP proposal.
- **Disposition:** Evaluated in team discussion only; **not selected and not implemented**.

### Option C — Multi-Commodity Next-Calendar-Month Percentage-Change Regression (Proposed Pivot)
- **Definition:** Retain all exact `actual`, food, `Retail`, `ETB`, positive-price observations (`52,245` records) and predict the next-calendar-month percentage change `100 * (price_{t+1} / price_t - 1)` only when `t+1` is actually observed for the same series `(market_id, commodity_id, unit, currency, pricetype)`.
- **Pros:**
  1. Makes one-month movements comparable across `KG`, `100 KG`, `Head`, `L`, and `Unit` without pooling raw ETB scales.
  2. Preserves magnitude and direction (positive increases, stability, and price declines) instead of forcing a single spike cutoff across heterogeneous commodities.
  3. Fits our KDD course scope cleanly using introductory regression methods (No-change persistence baseline, Linear Regression, Decision Tree Regressor, and Random Forest Regressor) with chronological validation and reconstructed unit-grouped ETB diagnostics.
- **Open Requirement:** Confirm with the course instructor whether pivoting from binary classification to percentage-change regression is acceptable given our Dec 7 topic submission.
