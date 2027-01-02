# Predicting Monthly Food Price Spikes in Global Markets Using Machine Learning

**Subtitle:** A Classification Analysis of Historical World Food Programme Price Data (2015-2026)  
**Course:** Knowledge Discovery and Data Mining (KDD) - Final Project Report  
**Institution:** BITS College  
**Submitted to:** Instructors Tehut & Tibebu  
**Date:** January 2, 2027  

**Group Participants:**
- Yeabsira Kayel (0170/24) - Team Lead, Integration, Documentation, QA
- Saliha Abdo (0159/24) - Source Data Exploration & Audit
- Feven Workayehu (0126/24) - DuckDB Star Schema & Warehouse
- Hosana Endalkachew (0130/24) - EDA & Data Preparation
- Enaya Hussien (0118/24) - Modeling, Validation & Evaluation

**Code Files:** `WFP_Global_Food_Price_Spikes_KDD.ipynb`, `WFP_Global_Food_Price_Spikes_Colab_Clean.ipynb`, `src/`, `tests/test_pipeline.py`

---

## Abstract

Sudden month-to-month jumps in everyday food prices quickly hurt household budgets, especially in lower-income countries where food takes up most of a family's monthly income. While international agencies already track food prices, most public alert systems only raise a flag after prices have already climbed above normal seasonal levels. In this project, we follow our Knowledge Discovery in Databases (KDD) class workflow to test whether past food price movements can warn us one month ahead when a market's retail staple price is likely to rise by 10% or more.

We worked with 12 yearly files from the World Food Programme (WFP) Global Food Prices dataset covering 2015 to 2026 (3,668,967 records across 96 countries, 4,629 markets, and 872 items). After checking the raw files for errors and building a DuckDB star schema that separates measurement units and local currencies, we focused on core staple foods: cereals and tubers, pulses and nuts, and cooking oils. Fresh fruits and vegetables were excluded because their prices swing sharply during every harvest season. Keeping only back-to-back monthly records without guessing across missing months left 929,708 clean examples across 86 countries.

Because genuine monthly spikes occur in only 11.74% of observations (and 9.87% in our 2025-2026 test period), standard accuracy alone creates a false impression of success. To stay realistic and avoid leaking future data backward, we trained on 2015-2022 records (618,298 rows), tuned our settings on 2023-2024 (198,267 rows), and tested once on 2025-2026 (113,143 rows). We handled the uneven class balance by penalizing missed spikes more heavily during training (balanced class weights), checking Precision-Recall scores alongside ROC-AUC, choosing probability cutoffs on validation years, and ranking the riskiest 10% of markets each month. On the unseen test period, a simple baseline hits 90.1% accuracy only by guessing "no spike" every time and catching zero crises. By comparison, Logistic Regression reaches 0.767 ROC-AUC, a depth-8 Decision Tree reaches 0.784, and Random Forest reaches 0.805 ROC-AUC (0.331 PR-AUC), catching 57.2% of future spikes at its tuned cutoff and finding 34.6% real spikes in its top 10% monthly watchlist (3.5 times better than random checks).

---

## 1. Introduction and Literature Review

### 1.1 Why Predicting Food Price Spikes Matters

When basic foods like maize, rice, wheat, beans, or cooking oil suddenly jump 10% or more in a single month, lower-income households feel the impact right away. Families cannot pause eating until markets calm down, so sharp monthly jumps force them to buy cheaper items, cut meal sizes, or borrow money. For food-security agencies, ministries, and relief planners, knowing which markets look most likely to spike next month gives staff extra time to call traders, check local stocks, or adjust support before high prices hit families.

Working with real market price logs is rarely straightforward. Some markets report prices reliably every month for over ten years, while others pause during emergencies, quote items in different pack weights (like 1 kg vs. 100 kg sacks), or switch currency. Putting raw CSV files straight into a classifier without careful checking turns simple unit changes or currency shifts into fake price crises. Following the full KDD workflow from raw file checks and database design through clean feature creation and time-ordered evaluation ensures our findings come from real market movements.

### 1.2 How Our Project Topic Evolved

When we submitted our project proposal on December 7, we planned to predict food price spikes using only the Ethiopia WFP dataset (66,125 rows). Once we explored those files in detail, we ran into two practical hurdles: wholesale and retail series covered different years, and keeping clean food units and back-to-back months left only 41,650 consecutive Ethiopian pairs spread thinly across many items.

We briefly looked at predicting exact percentage changes instead of yes/no spikes, or modeling only white maize. Checking our course material showed two problems with switching: continuous regression scoring (MAE and RMSE) was only covered briefly in slides and never practiced in class notebooks, and focusing solely on white maize ignored 88 other foods we had planned to study. Instead of changing our original classification goal, we kept binary spike prediction and moved to the 12-file Global WFP Food Prices archive (2015-2026, 3,668,967 rows across 96 countries, including 25,163 Ethiopian core staple observations) while focusing the +10% rule on core staple foods.

### 1.3 What Related Systems and Studies Show

Two well-known food monitoring programs explain why forward warning adds value. First, WFP's Alert for Price Spikes (ALPS) indicator tracks how current monthly prices compare with long-term seasonal norms and flags markets as Normal, Stress, Alert, or Crisis (WFP VAM & CERDI, 2014). Second, FAO's Food Price Monitoring and Analysis (FPMA) system publishes bulletins when domestic staple prices rise abnormally compared to earlier years. Both systems are widely used, yet both react after a price has already moved above normal ranges. Our project asks whether historical market records can warn analysts one month ahead.

Applied studies on developing-country food surveys point to three practical guidelines we built into our project. First, Andrée (2021) shows in a World Bank study that tree-based models can pick up local price pressure across incomplete local surveys even when official national inflation figures lag behind. Second, Saito and Rehmsmeier (2015) prove that when positive cases make up only about 10% of rows, raw accuracy hides errors and should be paired with Precision, Recall, F1-score, ROC-AUC, and Precision-Recall AUC (PR-AUC). Third, our course classification notebook (Notebook 04) and Kimball and Ross (2013) stress testing strictly forward in time without random shuffling, and separating measurement units and currencies cleanly. Researchers also note that past prices alone cannot foresee droughts, floods, or conflict shocks before they reach shops.

### 1.4 Research Questions

Our project investigates four main questions across the KDD workflow:

1. Can we combine 12 yearly global WFP price files (464.85 MB) into a clean DuckDB star schema that separates measurement units, survey flags, and local currencies without losing or duplicating rows?
2. How widely do typical monthly price changes and >= +10% spike rates vary across food categories, calendar seasons, and countries?
3. Using only past prices and market trends, can Logistic Regression, Decision Trees, and Random Forests beat a majority baseline on unseen 2025-2026 prices when spikes are rare (~10%)?
4. How can predicted probabilities be turned into simple monthly watchlists that help monitoring teams decide which markets to check first?

---

## 2. EDA and Data Preparation

### 2.1 Checking the 12 Raw CSV Files

The raw dataset comes from Kaggle's consolidated archive of WFP food prices and spans 12 yearly CSV files from 2015 to 2026 (464.85 MB total, 3,668,967 rows). Checking all headers first confirmed every file shares the exact same 17 columns (country code, date, region/district, market name and ID, map coordinates, food category, item name and ID, unit, price flag, price type, currency, local price, and USD price). File sizes grow from 16.21 MB in 2015 up to roughly 63 MB per year during 2021-2023, then shrink to 10.66 MB in partial 2026.

Because loading 465 MB all at once in Pandas uses substantial memory in Google Colab, we benchmarked lazy Polars scanning against column-pruned Pandas (matching Notebook 03). Both tools produced identical row counts across all 8 food categories, while Polars finished in 0.32 seconds locally vs. 5.69 seconds in Pandas (2.46s vs. 7.75s in Colab).

Loading the 12 files into DuckDB uncovered five important data realities before modeling began:

- Monthly dates and valid local prices: All 3,668,967 rows fall on the 15th of the month as a standard monthly timestamp, and every local price is strictly positive (from 0.01 up to 157.75 million, with zero blanks or negative values).
- Measurement unit belongs in the row key: Leaving unit out of the unique key causes 926 duplicate collisions among verified retail rows because some markets quote the same food in multiple pack weights. Keeping unit reduces duplicates to zero.
- Localized missing entries: Exactly 5,415 rows (0.15%) lack a USD price, and every single one comes from two regions with unconverted currencies: Somaliland (4,930 rows) and Transnistria in Moldova (485 rows). Another 15,538 rows lack coordinates and regions, mostly national-average summary records in Turkey, Nicaragua, Egypt, and Kyrgyzstan. We kept those gaps blank (`NULL`) instead of guessing locations.
- Currency changes in 7 countries: Honduras, Moldova, Malawi, Nicaragua, Panama, Somalia, and Zimbabwe report in more than one currency across the years (for instance, Zimbabwe switches from USD to ZWL). Measuring price jumps without separating by currency manufactures fake multi-hundred-percent spikes.
- Incomplete reporting after March 2026: Verified retail reporting drops from 32 countries in March 2026 down to 7 in April, and December 2026 contains only Syria (3,030 rows). We set a clean cut-off at March 15, 2026 so incomplete late entries do not skew testing.

### 2.2 Organizing Data into a DuckDB Star Schema

Following the four-step Kimball method taught in class, we organized raw rows into a six-table star schema in DuckDB: a date dimension (138 dates), a market dimension (4,629 distinct numeric market IDs across 96 countries, keyed by ID rather than market text since names like "National Average" repeat across regions), a commodity dimension (872 items), a unit dimension (170 measurement units), a price-type dimension grouping retail/wholesale tier, survey flag, and 83 currencies, and a central fact table storing all 3,668,967 records.

Automated checks passed every rule: zero duplicate dimension keys, zero unmatched foreign keys across all five dimension tables, formal primary keys added to all six tables, and an exact 3,668,967 row match with raw data. During our Google Colab run, standard floating-point sums showed a 1-cent rounding difference (45,602,947,940.28 vs. .29); casting amounts to fixed-point decimals eliminated that drift on both local Python and Colab (matching exact totals of 45,602,947,940.29 local and 36,227,557.16 USD). Safe warehouse queries counting rows and measuring median USD prices within 1 KG units showed global cereal staples rising from $0.66/kg in 2022 to $0.79/kg in 2025, with India (114,315), Benin (90,479), Mali (57,214), Chad (48,000), and Ethiopia (25,163 core staple rows across 104 markets) among active reporters.

### 2.3 Filtering to Core Dietary Staples and Category Volatility

Rather than modeling mixed data indiscriminately, we applied five clear filtering steps (Table 1 and Figure 1): keeping directly surveyed `actual` prices (dropping smoothed `aggregate` estimates), isolating consumer `Retail` markets, enforcing the March 15, 2026 cut-off, excluding non-food items like fuel and wages, and focusing on core dietary staples (cereals and tubers, pulses and nuts, and oils and fats).

| Stage | Filter Rule Applied | Rows Remaining | % of Raw |
|---|---|---:|---:|
| 0. Raw Warehouse | All 12 global annual CSVs (2015-2026) | 3,668,967 | 100.00% |
| 1. Survey Observations | Directly surveyed `actual` rows only | 2,505,975 | 68.30% |
| 2. Retail Level | Consumer-facing `Retail` prices only | 2,404,312 | 65.53% |
| 3. Reporting Cut-off | Dates on or before 2026-03-15 | 2,399,559 | 65.40% |
| 4. Food Only | Remove non-food records | 2,244,658 | 61.18% |
| 5. Core Dietary Staples | Cereals & tubers, pulses & nuts, oil & fats | 1,167,380 | 31.82% |

*Table 1: Data filtering steps*

![KDD Stage 1 Filter Cascade and Annual Coverage](../reports/figures/fig1_data_selection_and_coverage.png)

*Figure 1: Data selection and annual coverage*

Comparing monthly swings across all seven food groups shows why keeping every food together fails (Table 2 and Figure 2). Fresh vegetables and fruits have a middle-50% spread (IQR) of 14.30 percentage points and jump 10% or more in 22.29% of months simply because perishable produce swings every harvest season. Labeling vegetables under the same +10% rule marks ordinary harvests as emergencies. By contrast, cereals and tubers (4.56 points), pulses and nuts (6.07 points), and oils and fats (3.04 points) share tighter monthly movement while preserving 1,167,380 retail observations across 86 countries. We kept real extreme jumps over 100% intact rather than erasing them, keeping future tests realistic.

| Food Category | Back-to-Back Pairs | Middle 50% Spread (IQR pp) | Months >= +10% | Kept in Project? |
|---|---:|---:|---:|---|
| cereals and tubers | 631,786 | 4.56 | 12.35% | Yes |
| vegetables and fruits | 410,554 | 14.30 | 22.29% | No |
| meat, fish and eggs | 324,312 | 3.43 | 10.39% | No |
| pulses and nuts | 234,535 | 6.07 | 13.75% | Yes |
| miscellaneous food | 164,503 | 1.53 | 9.31% | No |
| oil and fats | 158,104 | 3.04 | 8.47% | Yes |
| milk and dairy | 69,699 | 1.25 | 7.65% | No |

*Table 2: Monthly spread by food category*

![Monthly Dispersion and Spike Frequency by Category](../reports/figures/fig2_category_dispersion_and_spike_rates.png)

*Figure 2: Category volatility and spike rates*

### 2.4 Building Clean Pairs, Past-Only Inputs, and Checking Class Balance

To assemble the 929,708 modeling examples across 86 countries, we grouped every market, food item, unit, and currency stream by date and paired each month only with the exact following calendar month. Whenever a survey missed a month, we never bridged across that gap. Every example covers 2015-02-15 through 2026-02-15 predicting the next calendar month up to 2026-03-15, and includes at least one verified month of prior price history.

Figures 3 and 4 show two clear traits of these 929,708 pairs. Figure 3 shows steady calendar seasonality (spiking around 13.5%-13.7% in March and April lean months and easing to 10.3%-10.6% in September and October) alongside wide country differences (over 20% in Zambia, Burundi, Chad, and Rwanda vs. near 5% in Kyrgyzstan and the Philippines). Figure 4 shows that 30.5% of back-to-back months have 0.0% price change because retail prices often hold steady from one month to the next, while 12.1% of raw staple pairs (11.74% of final modeling pairs) fall above the +10% spike threshold.

![Seasonality and Top Country Spike Rates](../reports/figures/fig3_seasonality_and_top_countries.png)

*Figure 3: Seasonality and top countries*

![Distribution of Consecutive Monthly Percentage Changes](../reports/figures/fig4_monthly_pct_change_distribution.png)

*Figure 4: Monthly percentage change distribution*

For predictors, we gave our classifiers 24 inputs calculated strictly from history known at or before the current month:

1. Own price history and stability: Current log local and USD prices, recent percentage moves over the past 1, 2, 3, 6, and 12 months, how far current prices sit above their 6-month average and 12-month range, how volatile prices were over the past 6 months, how often that item spiked previously, and series history length. Older missing lags (missing on up to 46.2% of rows at 12 months) stayed blank so median filling runs strictly inside training data.
2. Local-to-national price ratio (from our Oct 19 lecture): Current market price divided by the national average price for that exact item and unit in the same month, showing whether one town already trades above national peers.
3. Regional and market spillovers: Last month's average price change and spike rate across that province, across that country, across other staples sold inside the same market, and nationwide for that specific food.
4. Currency divergence and categories: Last month's gap between local-currency change and USD change, paired with the target calendar month, food category, and country code.

Checking the target column confirms noticeable class imbalance: 820,604 observations (88.26%) stay below +10%, whereas only 109,104 observations (11.74%) jump by +10% or more. Normal months outnumber spikes roughly 8 to 1 overall and roughly 9 to 1 in the recent test period.

---

## 3. Implementation and Results

### 3.1 Time-Ordered Splitting and Data Pipeline

Because inflation spreads across markets over time, shuffling rows randomly would leak future crises into training. We split the 929,708 examples strictly chronologically: Training uses 2015-2022 records (618,298 rows, 66.5% of data, 12.20% spikes), Validation uses 2023-2024 records (198,267 rows, 21.3%, 11.34% spikes), and the untouched Holdout Test set uses 2025-2026-03 records (113,143 rows, 12.2%, 9.87% spikes totaling 11,167 true surges vs. 101,976 stable months). Before training, median imputation for missing numbers, numeric scaling, and one-hot encoding for country, month, and category were wrapped inside a preprocessing pipeline fit strictly on the 2015-2022 training split.

### 3.2 Handling Class Imbalance

Food price spikes are much rarer than normal months (~12% overall and 9.87% in Holdout, narrowing to 6.2% on sharper >= +15% surges). Left uncorrected, standard classifiers learn to predict "no spike" nearly every time: a majority-class baseline reaches 90.1% Holdout accuracy simply by ignoring every real crisis (0% recall).

Rather than inventing synthetic observations, we handled class imbalance through four concrete choices in our notebook:

1. Balanced class weighting (`class_weight="balanced"`): Logistic Regression, Decision Tree, and Random Forest all use balanced class weights during training, giving missed spike months roughly four times more weight (around eight times the non-spike weight ratio). We used balanced weights instead of creating fake synthetic rows (like oversampling generators) because blending artificial rows across connected countries and months breaks real market timelines.
2. Metrics focused on rare events: Instead of relying on raw accuracy, we compare Precision-Recall AUC (PR-AUC, where random guessing scores only 0.099 on Holdout), ROC-AUC, Precision, Recall, F1-score, and full confusion matrices so false alarms and missed spikes remain transparent.
3. Validation cutoff tuning: Because balanced weighting pushes predicted spike scores higher, keeping the default 0.50 cutoff flags too many calm months. We scanned thresholds from 0.30 to 0.80 strictly on 2023-2024 Validation data to pick the highest F1 cutoff (0.60 for Logistic Regression and Random Forest; 0.65 for Decision Tree) before touching the 2025-2026 test set.
4. Monthly Top-K ranking: Because baseline spike rates vary dramatically across countries (0.7% in Indonesia vs. 22.2% in Chad), sorting predicted risk inside each calendar month to inspect the top 10%, 15%, or 20% riskiest markets creates balanced, practical watchlists.

### 3.3 Complexity Control and Model Comparison ("Best vs. What")

Following our course classification workflow, we compared four models: a Majority Baseline, balanced Logistic Regression, a depth-limited Decision Tree, and a 100-tree Random Forest. To keep cloud memory reliable in Google Colab, Random Forest trained on a repeatable 250,000-row sample (40.4%) of the 2015-2022 training data (depth 12 with at least 100 rows per leaf).

To prevent the Decision Tree from memorizing training noise, we scanned depths from 2 up to 12 on the 2023-2024 Validation set (Figure 5). Training scores kept rising up to depth 12 (0.8034), while Validation ROC-AUC peaked cleanly at depth 8 (0.7632) and slipped at depths 10 and 12. Setting depth to 8 stopped overfitting, with early splits checking 6-month volatility, national commodity acceleration, and local relative price ratios.

![Decision Tree Complexity Tuning on Validation](../reports/figures/fig5_decision_tree_depth_overfitting.png)

*Figure 5: Decision tree depth tuning*

Table 3 places all four models side-by-side on the untouched 2025-2026 Holdout set (113,143 observations, 9.87% real spikes), showing exactly how Random Forest compares with each simpler alternative:

| Model | Cutoff | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Overfit Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (always no spike) | 0.50 | 0.901 | 0.000 | 0.000 | 0.000 | 0.500 | 0.099 | 0.000 |
| Logistic Regression (balanced) | 0.60 | 0.774 | 0.237 | 0.584 | 0.337 | 0.767 | 0.263 | -0.013 |
| Decision Tree (depth 8, balanced) | 0.65 | 0.812 | 0.265 | 0.511 | 0.349 | 0.784 | 0.286 | -0.006 |
| Random Forest (100 trees, depth 12) [Local] | 0.60 | 0.804 | 0.269 | 0.572 | 0.366 | 0.805 | 0.331 | -0.012 |
| Random Forest (100 trees, depth 12) [Colab] | 0.60 | 0.810 | 0.273 | 0.558 | 0.367 | 0.805 | 0.331 | -0.010 |

*Table 3: Holdout model comparison*

Direct model comparisons clarify what each step adds. Compared against the Majority Baseline, Random Forest increases ROC-AUC by +0.305 (0.805 vs. 0.500), triples PR-AUC (0.331 vs. 0.099), and catches 6,391 upcoming spikes instead of zero (Figure 7). Compared against Logistic Regression, Random Forest adds +0.038 ROC-AUC, +0.068 PR-AUC, and +0.029 F1 because trees capture combined conditions like bumpy recent prices happening alongside rising national prices (while Logistic Regression holds slightly higher Recall at 0.584 with more false alarms). Compared against the single depth-8 Decision Tree, combining 100 trees adds +0.021 ROC-AUC, +0.045 PR-AUC, and +0.017 F1 without overfitting (negative gaps reflect heavier pandemic inflation in 2020-2022 training years than in 2025-2026), while the single tree remains simpler to read as text rules.

![Holdout ROC and Precision-Recall Curves](../reports/figures/fig6_roc_and_pr_curves.png)

*Figure 6: Holdout ROC and Precision-Recall curves*

![Confusion Matrices and Validation Threshold Trade-off](../reports/figures/fig7_confusion_matrices_and_thresholds.png)

*Figure 7: Confusion matrices and cutoff trade-offs*

Figure 7 (right) also highlights the practical threshold trade-off on Validation data. Using a loose 0.30 cutoff catches 95.1% of spikes while flagging almost 70% of markets (15.5% precision). At the F1-best 0.60 cutoff, it flags 19.9% of markets (0.292 validation precision, 0.512 recall). Raising the cutoff to 0.80 shrinks alerts to 1.8% of markets while lifting precision to 52.3%.

### 3.4 Watchlist Triage, Main Drivers, Country Performance, and Top Alerts

In daily work, surveillance teams usually have a set limit on how many markets they can inspect per month. Ranking Holdout risk scores within each month turns probabilities into simple capacity tiers (Table 4):

| Monthly Watchlist Capacity | Markets Flagged (15 Mos) | Precision | Lift Over 9.87% Base | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Top 10% Riskiest / Month | 11,307 | 0.346 (34.6%) | 3.51x | 0.350 (35.0%) | 0.348 |
| Top 15% Riskiest / Month | 16,963 | 0.301 (30.1%) | 3.05x | 0.457 (45.7%) | 0.362 |
| Top 20% Riskiest / Month | 22,623 | 0.271 (27.1%) | 2.75x | 0.550 (55.0%) | 0.363 |

*Table 4: Monthly top watchlist results*

Checking the main drivers behind Random Forest scores (Figure 8, left) aligns with clear market logic: 6-month price bumpiness (12.57%) and national price acceleration for that food (12.48%) lead all inputs, followed by that country's current monthly spike rate (9.28%), local-to-national price ratio (9.10%), 1-month speed (8.02%), and gap from the 6-month average (7.57%). Across food groups, Holdout ROC-AUC reaches 0.834 for oils, 0.805 for cereals and tubers, and 0.774 for pulses and nuts. Across major countries (Figure 8, right), ranking skill stays well above 0.500 everywhere, led by Ukraine (0.834), Philippines (0.814), Nepal (0.803), Indonesia (0.801), and Zambia (0.790), with Ethiopia at 0.651.

![Feature Importances and Country Holdout Performance](../reports/figures/fig8_feature_importance_and_region_perf.png)

*Figure 8: Feature importances and country ROC-AUC*

Testing stricter >= +15% severe shocks (6.2% Holdout rate) raised Random Forest ROC-AUC further to 0.827 (0.828 in Colab) and PR-AUC to 0.283 (4.6 times baseline). Checking the 10 highest-confidence Holdout alerts (probabilities 0.898 to 0.903) showed all 10 actually spiked next month locally (such as Beans in Kitwe, Zambia +12.5%; Groundnuts in Bégoua, CAR +1,096.1%; White Maize in Massenya, Chad +159.1%; and Vegetable Oil in Mechara +108.3% and Bedessa +66.7%, Ethiopia), while 9 out of 10 spiked in our Colab verification run.

---

## 4. Insights and Recommendations

1. Treat risk scores as a monthly check-in shortlist rather than an automatic aid trigger. Flagging the top 10% riskiest markets catches 34.6% true >= +10% jumps next month (3.5 times better than chance), leaving roughly two false alarms per true surge. This precision level works well for prioritizing phone checks and local market reviews a month ahead of reactive ALPS or FPMA alerts.
2. Match the alert threshold to team capacity and risk appetite. Small teams with limited field budgets should monitor the Top 10% monthly watchlist (roughly 754 market-items per month globally, capturing 35% of spikes at 34.6% precision). Larger early-warning teams wanting broader safety coverage can run at the 0.60 cutoff (catching 57.2% of spikes at 26.9% precision).
3. Watch local market signals alongside national commodity moves. Because national commodity speed and local-to-national price ratios rank almost alongside own volatility, local prices rarely climb in isolation in high-recall countries like Chad (80.4% recall), Central African Republic (84.4% recall), and Zambia (0.790 AUC).
4. Always keep units, flags, and currencies isolated in market databases. Filtering out smoothed aggregate averages, keeping measurement units inside primary keys (preventing 926 collisions), and separating lag calculations by currency stops recording shifts from creating false inflation alarms.

---

## 5. Limitations and Next Steps

1. Price history alone misses sudden outside surprises. Holdout precision settles around 26.9% (0.60 cutoff) to 34.6% (Top 10%) because weather disasters (droughts, floods), conflict shocks, export bans, and abrupt exchange-rate drops sit outside WFP price tables before they happen. Performance also weakens in markets undergoing shifting macro regimes like Ethiopia (0.651 ROC-AUC) or very low spike frequency like Indonesia (0.7% rate, 2.8% recall at global threshold 0.60).
2. Changing country coverage and the 2026 reporting drop. Active countries move from roughly 80 in 2016-2017 down toward 48-54 later and fall steeply after March 2026. Production systems need automated monthly reporting-count checks before issuing alerts.
3. Subsampling and uncalibrated scores on Random Forest. Random Forest trained on a 250,000-row sample (40.4%) of training rows so Google Colab would stay within RAM limits, and balanced class weights raise probability outputs upward so they rank relative danger well rather than representing exact percentage odds. Training on all 618,298 rows and calibrating probabilities on validation data are straightforward upgrades.
4. Next steps: Because our DuckDB star schema stores valid dates alongside market latitude and longitude coordinates, future versions can join satellite rainfall and vegetation stress data, conflict incident counts, WFP fuel series, and parallel currency rates directly to catch external shocks early.

---

## References

1. World Food Programme (WFP). *Global Food Prices Database (2015-2026)*. Humanitarian Data Exchange / Kaggle: `https://www.kaggle.com/datasets/abhishekgupta56447/global-food-prices-database-wfp`.
2. World Food Programme (WFP VAM) & CERDI. (2014). *Calculation and Use of the Alert for Price Spikes (ALPS) Indicator*. WFP Technical Guidance Note.
3. Food and Agriculture Organization (FAO). *Food Price Monitoring and Analysis (FPMA) Tool*. FAO GIEWS: `https://www.fao.org/giews/food-prices/tool/public/`.
4. Andrée, B. P. J. (2021). *Estimating Food Price Inflation from Partial Surveys*. World Bank Policy Research Working Paper No. 9886: `https://doi.org/10.1596/1813-9450-9886`.
5. Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*, 10(3), e0118432: `https://doi.org/10.1371/journal.pone.0118432`.
6. Kimball, R., & Ross, M. (2013). *The Data Warehouse Toolkit: The Complete Guide to Dimensional Modeling* (3rd ed.). Wiley.
7. BITS College KDD Course Notebooks and Lecture Notes (Notebooks 01 to 04, Oct 12 and Oct 19 sessions).
