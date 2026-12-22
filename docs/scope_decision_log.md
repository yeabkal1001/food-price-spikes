# Scope Decision Log

**Updated:** 22 December 2026  
**Authors:** Yeabsira Kayel, Enaya Hussien, Saliha Abdo, Feven Workayehu, Hosana Endalkachew  
**Status:** Switched back to Dec 7 Binary Spike Classification on Global WFP Data (2015-2026)

## Why We Reversed the Dec 15 Regression Pivot

On Dec 21 (`17:30-17:45` slot), we tried connecting to Prof. Tehut's Google Meet office hours using both the original link and the backup email link, but both stayed stuck on `"Connecting."`. We sent two follow-up emails asking to reschedule and did not hear back before Sprint 2 began.

During our Dec 22 group check-in (GitHub Issues `#4` and `#10`), we realized continuing with `%`-change regression carried real risk:
- **Class Scope Risk:** Regression evaluation (`MAE`, `RMSE`, `MASE`) was only mentioned briefly on lecture slides and never coded in our practical Olist notebooks, whereas **Notebook `04`** explicitly teaches **Binary Classification** (`DummyClassifier`, `LogisticRegression`, `DecisionTreeClassifier`, confusion matrix, Precision/Recall/F1/ROC-AUC, threshold scans).
- **Ethiopia Data Sparsity:** Checking Ethiopia-only monthly pairs showed only `41,650` adjacent examples with heavy macro noise—not enough clean signal to reliably beat a naive baseline.

## Final Agreed Direction

1. **Return to Original Dec 7 Topic:** Binary next-month food price spike classification (`is_spike = 1` if `next_pct_change >= +10.0%`).
2. **Upgrade Dataset (`archive (1)`):** Use the Kaggle **Global WFP Food Prices Database (`2015-2026`)** (`12` annual CSVs, `3,668,967` rows across `96` countries) so models train and validate on consistent historical staple series while demonstrating lazy multi-file integration (`Polars scan_csv` + DuckDB).
3. **Fix the Dispersion Problem via Scope (`cereals and tubers`, `pulses and nuts`, `oil and fats`):** Exclude perishable `vegetables and fruits` (`14.30` pp IQR) and focus on **Core Dietary Staples** (`3.04-6.07` pp IQR) so a `+10%` monthly spike threshold has consistent economic meaning.
