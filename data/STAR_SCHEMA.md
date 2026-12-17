# DuckDB Star Schema Specification

**Owner:** Feven Workayehu (0126/24)  
**Database path (local, gitignored):** `outputs/wfp_food_prices.duckdb`

## Kimball 4-Step Design Sequence

1. **Business process:** Subnational food-market price observations in Ethiopia (`WFP`).
2. **Declared fact grain:** One source observation per `(date, market_id, commodity_id, unit, pricetype)`. All `66,125` raw price observations are preserved without baking modeling filters into the warehouse.
3. **Dimensions:**
   - `dw.dim_date` (`date_key` PK `YYYYMMDD` integer) — complete daily calendar from `2000-01-15` to `2026-09-15` (`9,741` days) with `year`, `quarter`, `month`, `month_name`, `day`, `weekday`, `weekday_name`, `is_weekend`.
   - `dw.dim_market` (`market_key` PK, `market_id` BK) — `327` markets preferring `wfp_markets_eth.csv` metadata and filling gaps only from observed price rows; missing attributes for Market `3060` (Bichena) remain `NULL`.
   - `dw.dim_commodity` (`commodity_key` PK, `commodity_id` BK) — `96` commodities with `commodity` and `category`.
   - `dw.dim_unit` (`unit_key` PK, `unit` BK) — `7` units (`100 KG`, `Day`, `Head`, `KG`, `L`, `USD/LCU`, `Unit`) added beyond our initial 4-dim sketch so incompatible price scales are never mixed silently.
   - `dw.dim_price_type` (`price_type_key` PK, `pricetype` BK) — `Retail` and `Wholesale`.
4. **Fact table (`dw.fact_prices`):**
   - Surrogate PK: `fact_price_key`
   - Dimension FKs: `date_key`, `market_key`, `commodity_key`, `unit_key`, `price_type_key`
   - Degenerate / retained attributes: `market_id`, `commodity_id`, `unit`, `pricetype`, `priceflag`, `currency`
   - Measures: `price`, `usdprice`

```text
raw.wfp_food_prices     raw.wfp_markets
          │                    │
          └──────────┬─────────┘
                     ▼
               dw.fact_prices
   ┌──────────┬──────────┬───────────┬──────────┐
   ▼          ▼          ▼           ▼          ▼
dim_date  dim_market dim_commodity dim_unit dim_price_type
```
