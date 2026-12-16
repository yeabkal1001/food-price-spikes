"""Build DuckDB raw schema and five dimensional tables for WFP Ethiopia prices."""

from pathlib import Path
import duckdb
import pandas as pd

from src.source_audit import ROOT_DIR, load_raw_tables


DATABASE_PATH = ROOT_DIR / "outputs" / "wfp_food_prices.duckdb"


def _first_present(series: pd.Series):
    values = series.dropna()
    return values.iloc[0] if len(values) else pd.NA


def prepare_dimension_sources(
    prices: pd.DataFrame,
    markets: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Prepare deterministic dimension source DataFrames from raw inputs."""
    observed_market_attrs = prices.groupby("market_id", as_index=False).agg(
        market_price=("market", _first_present),
        admin1_price=("admin1", _first_present),
        admin2_price=("admin2", _first_present),
        latitude_price=("latitude", _first_present),
        longitude_price=("longitude", _first_present),
    )
    market_dim = markets.merge(
        observed_market_attrs, on="market_id", how="left", validate="one_to_one"
    )
    for col in ("market", "admin1", "admin2", "latitude", "longitude"):
        market_dim[col] = market_dim[col].combine_first(market_dim[f"{col}_price"])
    market_dim = market_dim[
        ["market_id", "market", "countryiso3", "admin1", "admin2", "latitude", "longitude"]
    ].copy()

    commodity_dim = prices.groupby("commodity_id", as_index=False).agg(
        commodity=("commodity", _first_present),
        category=("category", _first_present),
    )
    unit_dim = pd.DataFrame({"unit": sorted(prices["unit"].dropna().unique())})
    price_type_dim = pd.DataFrame({"pricetype": sorted(prices["pricetype"].dropna().unique())})

    dates = pd.date_range(prices["date"].min().normalize(), prices["date"].max().normalize(), freq="D")
    date_dim = pd.DataFrame({"full_date": dates})
    date_dim["date_key"] = date_dim["full_date"].dt.strftime("%Y%m%d").astype("int64")
    date_dim["year"] = date_dim["full_date"].dt.year
    date_dim["quarter"] = date_dim["full_date"].dt.quarter
    date_dim["month"] = date_dim["full_date"].dt.month
    date_dim["month_name"] = date_dim["full_date"].dt.month_name()
    date_dim["day"] = date_dim["full_date"].dt.day
    date_dim["weekday"] = date_dim["full_date"].dt.weekday
    date_dim["weekday_name"] = date_dim["full_date"].dt.day_name()
    date_dim["is_weekend"] = date_dim["full_date"].dt.weekday.ge(5)

    return {
        "dim_date": date_dim,
        "dim_market": market_dim,
        "dim_commodity": commodity_dim,
        "dim_unit": unit_dim,
        "dim_price_type": price_type_dim,
    }


def build_raw_and_dimensions(
    prices: pd.DataFrame,
    markets: pd.DataFrame,
    db_path: Path = DATABASE_PATH,
) -> duckdb.DuckDBPyConnection:
    """Create raw tables and five dimensional tables in DuckDB."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    dims = prepare_dimension_sources(prices, markets)
    con = duckdb.connect(str(db_path))
    con.execute("CREATE SCHEMA raw")
    con.execute("CREATE SCHEMA dw")

    con.register("price_source_df", prices)
    con.register("market_source_df", markets)
    con.register("date_source_df", dims["dim_date"])
    con.register("market_dim_df", dims["dim_market"])
    con.register("commodity_dim_df", dims["dim_commodity"])
    con.register("unit_dim_df", dims["dim_unit"])
    con.register("price_type_dim_df", dims["dim_price_type"])

    con.execute("CREATE TABLE raw.wfp_food_prices AS SELECT * FROM price_source_df")
    con.execute("CREATE TABLE raw.wfp_markets AS SELECT * FROM market_source_df")
    con.execute("CREATE TABLE dw.dim_date AS SELECT * FROM date_source_df")
    con.execute(
        """
        CREATE TABLE dw.dim_market AS
        SELECT ROW_NUMBER() OVER (ORDER BY market_id)::INTEGER AS market_key, *
        FROM market_dim_df
        """
    )
    con.execute(
        """
        CREATE TABLE dw.dim_commodity AS
        SELECT ROW_NUMBER() OVER (ORDER BY commodity_id)::INTEGER AS commodity_key, *
        FROM commodity_dim_df
        """
    )
    con.execute(
        """
        CREATE TABLE dw.dim_unit AS
        SELECT ROW_NUMBER() OVER (ORDER BY unit)::INTEGER AS unit_key, *
        FROM unit_dim_df
        """
    )
    con.execute(
        """
        CREATE TABLE dw.dim_price_type AS
        SELECT ROW_NUMBER() OVER (ORDER BY pricetype)::INTEGER AS price_type_key, *
        FROM price_type_dim_df
        """
    )
    return con


def main() -> None:
    prices, markets = load_raw_tables()
    con = build_raw_and_dimensions(prices, markets)
    print(
        con.execute(
            """
            SELECT table_schema, table_name
            FROM information_schema.tables
            WHERE table_schema IN ('raw', 'dw')
            ORDER BY table_schema, table_name
            """
        ).df()
    )
    con.close()


if __name__ == "__main__":
    main()
