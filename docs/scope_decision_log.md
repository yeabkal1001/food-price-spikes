# Scope and Target Evaluation Log

**Date:** 15 December 2026  
**Authors:** Yeabsira Kayel, Enaya Hussien, Saliha Abdo, Feven Workayehu, Hosana Endalkachew  
**Status:** Pivoted provisionally to Multi-Commodity Percentage-Change Regression (Instructor clarification pending — see GitHub Issue #4)

## Background & Original Dec 7 Proposal

In our initial Dec 7 topic submission (`docs/topic_proposal.md`), we proposed a classification approach to identify whether a significant food-price spike would occur in the following month across Ethiopian WFP markets.

However, during source auditing (`src/source_audit.py`) and initial dispersion checks (`src/eda_prep.py`), we identified two major structural constraints across the `52,245` exact-`actual` retail food rows:
- Prices span **5 distinct units** (`100 KG`, `KG`, `Head`, `L`, `Unit`) from `0.88` to `270,000` ETB, so raw ETB values cannot be pooled across units.
- Normal month-to-month fluctuations vary sharply across categories (adjacent-month IQR is `15.89` pp with `28.1%` of pairs `>= +10%` in `vegetables and fruits`, vs. `5.48` pp IQR in `oil and fats` and `6.25` pp in `pulses and nuts`).

## Candidate Formulations Evaluated (GitHub Issue #3)

### Option A — Keep Global Binary Price-Spike Classification (Rejected)
- **Why reconsidered:** Defining a single price-spike threshold across different commodities and markets could be misleading because normal price fluctuations vary considerably between them. Turning continuous monthly changes into a `0/1` spike label also discards both the **magnitude** and **direction** of price movements.

### Option B — Narrow Retail White-Maize Price-Level Forecasting (Discussion Only — Rejected)
- **Definition discussed:** Restrict scope to `Maize (white)`, `Retail`, `100 KG`, `ETB` across high-history markets and predict ETB price levels directly.
- **Why rejected:** Excludes 88 of 89 food commodities, requires an arbitrary minimum-observation market cutoff, and sacrifices the multi-commodity market-monitoring breadth of our WFP dataset. Kept strictly as a documented discussion option; **no code or queries written**.

### Option C — Multi-Commodity Next-Calendar-Month Percentage-Change Regression (Adopted)
- **Primary question:** *Can historical price movements, commodity characteristics, market information, and seasonal patterns improve one-month-ahead food-price forecasts across Ethiopian markets compared with a no-change baseline, and how do forecast errors vary by market and commodity?*
- **Target:** `target_pct_change = 100 * (price_{t+1} / price_t - 1)`, constructed **only** when the same series `(market_id, commodity_id, unit, currency, pricetype)` is observed in the immediately following calendar month. No missing months are bridged or forward-filled.
- **Planned Models (Sprint 2):** No-change persistence baseline (`0%` change), Linear Regression, Decision Tree Regressor, and Random Forest Regressor, evaluated with expanding chronological validation and a locked October 2025–September 2026 final holdout.
- **Metrics:** MAE (primary, percentage points), RMSE (percentage points), training-only price-level MASE on reconstructed ETB forecasts, and MAE skill vs persistence.

## Methodological Adjustment Note for Instructor

> Initially, we proposed a classification approach to identify whether a significant food-price spike would occur in the following month. However, during implementation, we decided to focus on forecasting the actual percentage change in food prices instead. One reason was that defining a single price-spike threshold across different commodities and markets could be misleading because normal price fluctuations vary considerably between them. We therefore focused on predicting the next month's percentage change, allowing us to measure the magnitude and direction of price movements rather than simply classify them as spikes or non-spikes.
>
> This led us to use regression models instead of classification models. We wanted to clarify whether this methodological adjustment is acceptable for the project.

*(Tracked openly in GitHub Issue #4; never claim instructor approval until confirmed.)*
