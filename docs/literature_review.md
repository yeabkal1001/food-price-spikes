# Literature Review & Methodological Context

**Authors:** Enaya Hussien, Yeabsira Kayel  
**Date:** 15 December 2026

## 1. Operational Food-Price Monitoring Context

- **World Food Programme (WFP) via Humanitarian Data Exchange (HDX).** *Ethiopia – Food Prices.* <https://data.humdata.org/dataset/wfp-food-prices-for-ethiopia>. Provides subnational monthly market observations (`day = 15` in the supplied snapshot) across Ethiopian markets, commodities, and price types. Our analysis treats nominal ETB prices as exploratory market-monitoring signals rather than causal explanations or direct household affordability/food-security measures.
- **Food and Agriculture Organization (FAO).** *Food Price Monitoring and Analysis (FPMA) Tool — About the FPMA Tool.* <https://www.fao.org/giews/food-prices/price-tool/en/>. Organizes market surveillance around monthly percentage-change tracking across commodities, markets, and seasonal windows. This supports reporting disaggregated error diagnostics across commodities and markets rather than relying solely on a single pooled summary.

## 2. Empirical Seasonality and ML Price Forecasting Studies

- **Wassie, S. B., Kusakari, H., & Sumimoto, M. (2019).** "Seasonality of Staple Food Prices in Ethiopia: Does Warehouse Service Matter?" *Japanese Journal of Agricultural Economics*, 21, 63–81. <https://doi.org/10.18480/jjae.21.0_63>. Documents recurring within-year seasonal patterns in Ethiopian staple grain markets, motivating the inclusion of known target calendar month (`target_month_name`) and historical lagged percentage changes (`1m`, `3m`, `12m`) as candidate predictors—while still testing empirically whether they beat persistence.
- **Andrée, B. P. J. (2021).** *Estimating Food Price Inflation from Partial Surveys.* World Bank Policy Research Working Paper 9886. <https://doi.org/10.1596/1813-9450-9886>. Demonstrates machine learning methods for estimating subnational food-price inflation under incomplete survey coverage. Although its spatial imputation/nowcasting target differs from our strictly chronological next-month forecasting task, it highlights why sparse observation coverage and geographic heterogeneity must be surfaced explicitly.

## 3. Scale-Aware Forecast Evaluation

- **Hyndman, R. J., & Koehler, A. B. (2006).** "Another Look at Measures of Forecast Accuracy." *International Journal of Forecasting*, 22(4), 679–688. <https://doi.org/10.1016/j.ijforecast.2006.03.001>. Explains why percentage errors and unscaled averages can distort comparisons across series with widely varying price scales and introduces **Mean Absolute Scaled Error (MASE)**, scaling forecast errors against the series' in-sample naive one-step error. Following our pivot to multi-commodity regression, we will report percentage-point MAE and RMSE alongside training-only price-level MASE on reconstructed ETB forecasts.

## 4. Contextual Macroeconomic Event Marker

- **National Bank of Ethiopia (NBE).** (29 July 2024). *The National Bank of Ethiopia Announces a Reform of the Foreign Exchange Regime with Immediate Effect.* <https://nbe.gov.et/wp-content/uploads/2024/07/FXD012024-FOREIGN-EXCHANGE-PR-English.pdf>. Marks a major macroeconomic transition in Ethiopia during our observation span. Any pre- vs. post-August 2024 price-change comparison in our EDA is strictly descriptive context—we do **not** claim causal attribution without exogenous FX, supply, harvest, or CPI variables.
