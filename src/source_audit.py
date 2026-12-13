"""Source data exploration and quality audit for WFP Ethiopia food prices."""

from pathlib import Path
import duckdb
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PRICE_FILE = RAW_DIR / "wfp_food_prices_eth.csv"
MARKET_FILE = RAW_DIR / "wfp_markets_eth.csv"

EXPECTED_PRICE_COLUMNS = {
    "date", "admin1", "admin2", "market", "market_id", "latitude", "longitude",
    "category", "commodity", "commodity_id", "unit", "priceflag", "pricetype",
    "currency", "price", "usdprice",
}
EXPECTED_MARKET_COLUMNS = {
    "market_id", "market", "countryiso3", "admin1", "admin2", "latitude", "longitude",
}


def load_raw_tables(
    price_path: Path = PRICE_FILE,
    market_path: Path = MARKET_FILE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both WFP CSV inputs and verify expected schemas."""
    if not price_path.exists() or not market_path.exists():
        raise FileNotFoundError(
            f"Place WFP CSV files under {RAW_DIR} before running source_audit."
        )

    prices = pd.read_csv(price_path, parse_dates=["date"])
    markets = pd.read_csv(market_path)

    missing_price_cols = EXPECTED_PRICE_COLUMNS - set(prices.columns)
    missing_market_cols = EXPECTED_MARKET_COLUMNS - set(markets.columns)
    if missing_price_cols:
        raise ValueError(f"Missing price columns: {sorted(missing_price_cols)}")
    if missing_market_cols:
        raise ValueError(f"Missing market columns: {sorted(missing_market_cols)}")

    return prices, markets


def inspect_with_duckdb(
    price_path: Path = PRICE_FILE,
    market_path: Path = MARKET_FILE,
) -> dict[str, pd.DataFrame]:
    """Run DuckDB DESCRIBE and anti-join checks directly on the raw CSVs."""
    con = duckdb.connect(":memory:")
    con.execute(
        "CREATE TEMP TABLE tmp_prices AS SELECT * FROM read_csv_auto(?)",
        [str(price_path)],
    )
    con.execute(
        "CREATE TEMP TABLE tmp_markets AS SELECT * FROM read_csv_auto(?)",
        [str(market_path)],
    )
    describe_prices = con.execute("DESCRIBE tmp_prices").df()
    orphan_markets = con.execute(
        """
        SELECT DISTINCT p.market_id, p.market
        FROM tmp_prices AS p
        ANTI JOIN tmp_markets AS m USING (market_id)
        """
    ).df()
    con.close()
    return {
        "describe_prices": describe_prices,
        "orphan_markets": orphan_markets,
    }


def main() -> None:
    prices, markets = load_raw_tables()
    duck_checks = inspect_with_duckdb()

    print(f"Prices shape: {prices.shape} | Markets shape: {markets.shape}")
    print(f"Date span: {prices['date'].min().date()} to {prices['date'].max().date()}")
    print("Observed units:", sorted(prices["unit"].unique().tolist()))
    print("Categories:", sorted(prices["category"].unique().tolist()))
    print("Price flags:\n", prices["priceflag"].value_counts(dropna=False))
    print("Price types:\n", prices["pricetype"].value_counts(dropna=False))
    print("Unmatched market_ids via DuckDB ANTI JOIN:", len(duck_checks["orphan_markets"]))

    missing_geo = markets.loc[
        markets[["admin1", "admin2", "latitude", "longitude"]].isna().any(axis=1),
        ["market_id", "market", "admin1", "admin2", "latitude", "longitude"],
    ]
    print("Markets with incomplete location metadata:\n", missing_geo)


if __name__ == "__main__":
    main()
