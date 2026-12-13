# Dataset Provenance and Input Inventory

## Source Dataset

- **Dataset:** WFP Food Prices for Ethiopia
- **Publisher / Distribution:** World Food Programme (WFP) via Humanitarian Data Exchange (HDX)
- **URL:** <https://data.humdata.org/dataset/wfp-food-prices-for-ethiopia>
- **License Note:** Dataset-level HDX metadata lists `CC BY-IGO`. Resource-specific license terms have not yet been verified for external redistribution, so raw CSVs are kept local in `data/raw/` and excluded via `.gitignore`.

## Local Snapshot Files (SHA-256 Verified)

| File | Rows × Cols | SHA-256 |
|---|---:|---|
| `data/raw/wfp_food_prices_eth.csv` | 66,125 × 16 | `22df31f0f8feeb960baff7aa8addb97c349fe20568f997e12ae660780ae4fc5f` |
| `data/raw/wfp_markets_eth.csv` | 327 × 7 | `29fa06eb154939881f9e84990fbad54b15bebd75b55b36c62bcb68393e39880e` |

## Snapshot & Coverage Notes

- **Date discrepancy:** The local `wfp_food_prices_eth.csv` snapshot spans `2000-01-15` through `2026-09-15` (every record dated on the 15th of the month), whereas the HDX metadata view lists coverage through `2026-07-15`. We record both dates rather than assuming why they differ.
- **Comparison note:** We also checked the older `FEWS_NET_Staple_Food_Price_Data.csv` snapshot present in our course workspace (`2019-12-18` to `2024-09-18`, 106,163 rows with 25,969 missing `value` rows); WFP provides longer history, zero missing `price` entries, and 96 commodities across 129 observed markets, confirming our choice of WFP for the project.

## Column Inventory

### `wfp_food_prices_eth.csv`
`date`, `admin1`, `admin2`, `market`, `market_id`, `latitude`, `longitude`, `category`, `commodity`, `commodity_id`, `unit`, `priceflag`, `pricetype`, `currency`, `price`, `usdprice`

### `wfp_markets_eth.csv`
`market_id`, `market`, `countryiso3`, `admin1`, `admin2`, `latitude`, `longitude`
