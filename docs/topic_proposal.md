# Data Project Topic Submission

## 1. Group Participants

- **Team Leader:** Yeabsira Kayel (0170/24)
- **Team Members:**
  - Saliha Abdo (0159/24)
  - Feven Workayehu (0126/24)
  - Hosana Endalkachew (0130/24)
  - Enaya Hussien (0118/24)

## 2. Selected Dataset

- **Dataset:** WFP Food Prices for Ethiopia
- **Source:** World Food Programme (WFP), Humanitarian Data Exchange (HDX)
- **Link:** <https://data.humdata.org/dataset/wfp-food-prices-for-ethiopia>
- **Coverage:** 15 January 2000 – 15 September 2026
- **Files:** `wfp_food_prices_eth.csv`; `wfp_markets_eth.csv`

The downloaded price file contains 66,125 observations covering 129 markets and 96 commodities. It includes dates, locations, commodity categories, measurement units, retail and wholesale price types, and prices in Ethiopian Birr (ETB). The accompanying file contains market information and coordinates.

## 3. Proposed Project Topic

**Predicting Food Price Spikes in Ethiopian Markets Using Machine Learning: A Classification Analysis of Historical WFP Food Price Data (2000–2026).**

## 4. Business Context and Questions

Food-price fluctuations affect household purchasing power, traders and market stability in Ethiopia. Historical price data may help identify commodities and markets experiencing unusually large increases. We will investigate whether past price movements can help identify a significant price increase in the following month.

Our questions are:
1. How have food prices changed across Ethiopian markets over time?
2. Which commodities and markets show the greatest price volatility?
3. Can historical price movements help indicate a significant price increase in the following month?
4. How accurately can classification models identify potential price spikes?

## 5. High-Level Analysis Approach

We will use DuckDB to explore the files, assess data quality and build a star schema with date, market, commodity and price-type dimensions and a price fact table. Pandas and Polars will support data cleaning, preparation and exploratory analysis of price trends, distributions and missing observations.

After selecting sufficiently complete market-commodity series, we will define a price spike using a percentage-change threshold informed by the analysis. We will create features from past observations only and classify whether a significant increase occurs in the following month. We will compare Logistic Regression and Decision Tree models with a baseline classifier. Older observations will be used for training and newer observations for testing to reflect future prediction and avoid data leakage. Evaluation will use precision, recall, F1-score, ROC-AUC, accuracy and confusion matrices.

## 6. Expected Value

The project aims to identify volatile commodities and markets and assess whether classification models can provide useful warning signals for food-market monitoring. Findings may support further analysis by market researchers, food-security organizations and policymakers. The project will also apply data preparation, data warehousing, exploratory analysis and introductory machine learning to an issue relevant to Ethiopia.
