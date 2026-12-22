# Literature Review Notes (Binary Price-Spike Classification)

**Prepared by:** Enaya Hussien & Yeabsira Kayel (Updated 22 Dec 2026)

## 1. Existing Global Price-Monitoring Frameworks
- **WFP ALPS (Alert for Price Spikes):** Used by WFP VAM to compare current local food prices against historical seasonal trends and flag stress/alert/crisis phases. Limitation: ALPS is descriptive/reactive—it fires *after* a price spike has already appeared.
- **FAO FPMA (Food Price Monitoring and Analysis):** Tracks monthly retail and wholesale prices of core staples (maize, wheat, rice, sorghum, pulses) to issue early warnings.
- **Gap We Target:** Instead of flagging anomalies after they hit household budgets, anticipatory monitoring asks whether past market trajectories can classify spike risk **one month ahead (`t -> t+1`)**.

## 2. Practical ML Lessons from Literature & Class (`NB04`)
- **Imbalanced Evaluation Metrics:** Because genuine `>= +10%` monthly spikes occur in roughly `10%-13%` of staple market-months, overall accuracy rewards predicting `"always normal"`. Evaluation must track **Precision, Recall, F1, ROC-AUC, PR-AUC (Average Precision)**, and business probability threshold curves.
- **Currency & Time Hygiene:** Random splitting leaks future shocks backward into training, while multi-country pooling without currency partitioning turns local currency redenominations into fake spikes.
- **Price-Only Boundary:** Market price series capture local momentum, seasonal calendars, and spatial diffusion across neighboring markets, but exogenous shocks (droughts/NDVI, conflict, sudden FX devaluations) cap achievable precision without external feeds.
