# Global WFP Star Schema (`dw` schema)

**Author:** Feven Workayehu (Updated 24 Dec 2026)

1. **Business Process:** Global monthly food price surveillance (`2015-2026`).
2. **Grain:** One observation per `(date, market_id, commodity_id, unit, pricetype)` (`3,668,967` rows, `0` duplicates).
3. **Dimensions:**
   - `dw.dim_date` (`date_key` `YYYYMMDD`, `full_date`, `calendar_year`, `calendar_quarter`, `calendar_month`, `month_name`)
   - `dw.dim_market` (`market_key` MD5, `market_id`, `countryiso3`, `admin1`, `admin2`, `market`, `latitude`, `longitude`)
   - `dw.dim_commodity` (`commodity_key` MD5, `commodity_id`, `category`, `commodity`)
   - `dw.dim_unit` (`unit_key` MD5, `unit`) — isolates `170` incompatible measurement units
   - `dw.dim_price_type` (`price_type_key` MD5, `pricetype`, `priceflag`, `currency`) — isolates `actual` vs `aggregate` and `83` currencies
4. **Fact Table:** `dw.fact_prices` storing the 5 dimension keys + `price`, `usdprice`.
