"""Source data exploration and quality audit for WFP Ethiopia food prices."""

import hashlib
from pathlib import Path
import duckdb
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
TABLE_DIR = ROOT_DIR / "outputs" / "tables"
PRICE_FILE = RAW_DIR / "wfp_food_prices_eth.csv"
MARKET_FILE = RAW_DIR / "wfp_markets_eth.csv"

EXPECTED_SHA256 = {
    "wfp_food_prices_eth.csv": "22df31f0f8feeb960baff7aa8addb97c349fe20568f997e12ae660780ae4fc5f",
    "wfp_markets_eth.csv": "29fa06eb154939881f9e84990fbad54b15bebd75b55b36c62bcb68393e39880e",
}

EXPECTED_PRICE_COLUMNS = {
    "date", "admin1", "admin2", "market", "market_id", "latitude", "longitude",
    "category", "commodity", "commodity_id", "unit", "priceflag", "pricetype",
    "currency", "price", "usdprice",
}
EXPECTED_MARKET_COLUMNS = {
    "market_id", "market", "countryiso3", "admin1", "admin2", "latitude", "longitude",
}
FACT_GRAIN = ["date", "market_id", "commodity_id", "unit", "pricetype"]


def verify_sha256(file_path: Path, expected_hex: str) -> str:
    """Compute SHA-256 checksum and assert it matches the verified snapshot."""
    digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
    if digest != expected_hex:
        raise ValueError(
            f"SHA-256 mismatch for {file_path.name}: got {digest}, expected {expected_hex}"
        )
    return digest


def load_raw_tables(
    price_path: Path = PRICE_FILE,
    market_path: Path = MARKET_FILE,
    check_hashes: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both WFP CSV inputs, verify SHA-256 digests, and validate schemas."""
    if not price_path.exists() or not market_path.exists():
        raise FileNotFoundError(
            f"Place WFP CSV files under {RAW_DIR} before running source_audit."
        )

    if check_hashes:
        verify_sha256(price_path, EXPECTED_SHA256["wfp_food_prices_eth.csv"])
        verify_sha256(market_path, EXPECTED_SHA256["wfp_markets_eth.csv"])

    prices = pd.read_csv(price_path, parse_dates=["date"])
    markets = pd.read_csv(market_path)

    missing_price_cols = EXPECTED_PRICE_COLUMNS - set(prices.columns)
    missing_market_cols = EXPECTED_MARKET_COLUMNS - set(markets.columns)
    if missing_price_cols:
        raise ValueError(f"Missing price columns: {sorted(missing_price_cols)}")
    if missing_market_cols:
        raise ValueError(f"Missing market columns: {sorted(missing_market_cols)}")

    return prices, markets


def run_source_audit(
    prices: pd.DataFrame,
    markets: pd.DataFrame,
    table_dir: Path = TABLE_DIR,
) -> dict[str, pd.DataFrame]:
    """Profile source tables, verify grain/key invariants, and write audit CSVs."""
    table_dir.mkdir(parents=True, exist_ok=True)

    prices = prices.copy()
    prices["date"] = pd.to_datetime(prices["date"], errors="raise")

    assert prices["date"].notna().all()
    assert prices["date"].dt.day.eq(15).all(), "Expected monthly snapshot dates on day 15."
    assert prices["market_id"].notna().all() and prices["commodity_id"].notna().all()
    assert markets["market_id"].notna().all() and markets["market_id"].is_unique
    assert prices["price"].notna().all(), "Unexpected null prices in raw snapshot."

    source_duplicate_rows = int(prices.duplicated(FACT_GRAIN, keep=False).sum())
    assert source_duplicate_rows == 0, f"Duplicate rows at FACT_GRAIN: {source_duplicate_rows}"

    commodity_mapping = prices.groupby("commodity_id").agg(
        names=("commodity", "nunique"),
        categories=("category", "nunique"),
    )
    assert commodity_mapping[["names", "categories"]].max().max() == 1, (
        "commodity_id does not map uniquely to (commodity, category)."
    )

    unmatched_market_ids = sorted(set(prices["market_id"]) - set(markets["market_id"]))
    assert not unmatched_market_ids, f"Unmatched market IDs: {unmatched_market_ids[:10]}"

    con = duckdb.connect(":memory:")
    con.register("prices_tbl", prices)
    con.register("markets_tbl", markets)
    anti_orphans = con.execute(
        "SELECT COUNT(*) FROM prices_tbl p ANTI JOIN markets_tbl m USING (market_id)"
    ).fetchone()[0]
    con.close()
    assert anti_orphans == 0

    price_missingness = prices.isna().sum().rename("missing_count").to_frame()
    price_missingness["missing_percent"] = 100.0 * price_missingness["missing_count"] / len(prices)

    market_missingness = markets.isna().sum().rename("missing_count").to_frame()
    market_missingness["missing_percent"] = 100.0 * market_missingness["missing_count"] / len(markets)

    missing_market_attributes = markets.loc[
        markets[["admin1", "admin2", "latitude", "longitude"]].isna().any(axis=1),
        ["market_id", "market", "admin1", "admin2", "latitude", "longitude"],
    ].copy()

    price_type_timing = (
        prices.groupby("pricetype")
        .agg(observations=("date", "size"), first_date=("date", "min"), last_date=("date", "max"))
        .reset_index()
    )

    priceflag_counts = (
        prices.groupby(["priceflag", "pricetype"])
        .size()
        .rename("observations")
        .reset_index()
        .sort_values("observations", ascending=False)
    )

    food_mask = prices["category"].str.casefold().ne("non-food")
    actual_mask = prices["priceflag"].eq("actual")
    retail_mask = prices["pricetype"].eq("Retail")

    source_profile = pd.DataFrame(
        [
            ("price_rows", len(prices)),
            ("price_columns", prices.shape[1]),
            ("market_reference_rows", len(markets)),
            ("price_markets", prices["market_id"].nunique()),
            ("commodities_all_categories", prices["commodity"].nunique()),
            ("food_commodities", prices.loc[food_mask, "commodity"].nunique()),
            ("actual_rows", int(actual_mask.sum())),
            ("actual_food_rows", int((actual_mask & food_mask).sum())),
            ("actual_food_retail_rows", int((actual_mask & food_mask & retail_mask).sum())),
            ("date_min", prices["date"].min().date().isoformat()),
            ("date_max", prices["date"].max().date().isoformat()),
            ("source_grain_duplicate_rows", source_duplicate_rows),
            ("unmatched_market_ids", len(unmatched_market_ids)),
            ("nonpositive_prices", int(prices["price"].le(0).sum())),
            ("priceflag_actual_aggregate_rows", int(prices["priceflag"].eq("actual,aggregate").sum())),
        ],
        columns=["measure", "value"],
    )

    price_missingness.to_csv(table_dir / "price_missingness.csv")
    market_missingness.to_csv(table_dir / "market_missingness.csv")
    missing_market_attributes.to_csv(table_dir / "markets_with_missing_location.csv", index=False)
    price_type_timing.to_csv(table_dir / "price_type_timing.csv", index=False)
    priceflag_counts.to_csv(table_dir / "priceflag_counts.csv", index=False)
    source_profile.to_csv(table_dir / "source_profile.csv", index=False)

    return {
        "source_profile": source_profile,
        "price_missingness": price_missingness,
        "market_missingness": market_missingness,
        "missing_market_attributes": missing_market_attributes,
        "price_type_timing": price_type_timing,
        "priceflag_counts": priceflag_counts,
    }


def main() -> None:
    prices, markets = load_raw_tables()
    results = run_source_audit(prices, markets)
    print("SOURCE PROFILE")
    print(results["source_profile"].to_string(index=False))
    print("\nPRICE TYPE TIMING")
    print(results["price_type_timing"].to_string(index=False))
    print("\nPRICE FLAGS BY TYPE")
    print(results["priceflag_counts"].to_string(index=False))
    print("\nAudit CSVs written to:", TABLE_DIR)


if __name__ == "__main__":
    main()
