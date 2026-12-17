"""Build DuckDB raw schema, 5-dimension star schema, PK constraints, and OLAP queries."""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

from src.source_audit import ROOT_DIR, TABLE_DIR, load_raw_tables


DATABASE_PATH = ROOT_DIR / "outputs" / "wfp_food_prices.duckdb"


def _first_present(series: pd.Series):
    values = series.dropna()
    return values.iloc[0] if len(values) else pd.NA


def prepare_dimension_sources(
    prices: pd.DataFrame,
    markets: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Prepare deterministic dimension DataFrames preferring reference-file metadata."""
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


def build_star_schema(
    prices: pd.DataFrame,
    markets: pd.DataFrame,
    db_path: Path = DATABASE_PATH,
    table_dir: Path = TABLE_DIR,
) -> tuple[duckdb.DuckDBPyConnection, pd.DataFrame]:
    """Build raw + dw star schema, declare 6 primary keys, and run integrity checks."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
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
    con.execute(
        """
        CREATE TABLE dw.fact_prices AS
        SELECT
            ROW_NUMBER() OVER (
                ORDER BY r.date, r.market_id, r.commodity_id, r.unit, r.pricetype
            )::BIGINT AS fact_price_key,
            d.date_key, m.market_key, c.commodity_key, u.unit_key, pt.price_type_key,
            r.market_id, r.commodity_id, r.unit, r.pricetype,
            r.priceflag, r.currency, r.price, r.usdprice
        FROM raw.wfp_food_prices AS r
        JOIN dw.dim_date AS d ON CAST(r.date AS DATE) = CAST(d.full_date AS DATE)
        JOIN dw.dim_market AS m ON r.market_id = m.market_id
        JOIN dw.dim_commodity AS c ON r.commodity_id = c.commodity_id
        JOIN dw.dim_unit AS u ON r.unit = u.unit
        JOIN dw.dim_price_type AS pt ON r.pricetype = pt.pricetype
        """
    )

    expected_pks = {
        "dim_date": ["date_key"],
        "dim_market": ["market_key"],
        "dim_commodity": ["commodity_key"],
        "dim_unit": ["unit_key"],
        "dim_price_type": ["price_type_key"],
        "fact_prices": ["fact_price_key"],
    }
    for table_name, cols in expected_pks.items():
        con.execute(f"ALTER TABLE dw.{table_name} ADD PRIMARY KEY ({cols[0]})")

    declared_pks = dict(
        con.execute(
            """
            SELECT table_name, constraint_column_names
            FROM duckdb_constraints()
            WHERE schema_name = 'dw' AND constraint_type = 'PRIMARY KEY'
            """
        ).fetchall()
    )
    assert declared_pks == expected_pks, f"PK mismatch: {declared_pks}"

    raw_rows = con.execute("SELECT COUNT(*) FROM raw.wfp_food_prices").fetchone()[0]
    fact_rows = con.execute("SELECT COUNT(*) FROM dw.fact_prices").fetchone()[0]
    assert raw_rows == len(prices) == fact_rows

    raw_sum_price, raw_sum_usd = con.execute(
        "SELECT SUM(price), SUM(usdprice) FROM raw.wfp_food_prices"
    ).fetchone()
    fact_sum_price, fact_sum_usd = con.execute(
        "SELECT SUM(price), SUM(usdprice) FROM dw.fact_prices"
    ).fetchone()
    assert np.isclose(raw_sum_price, fact_sum_price, rtol=1e-12, atol=1e-8)
    assert np.isclose(raw_sum_usd, fact_sum_usd, rtol=1e-12, atol=1e-8)

    fact_grain_dups = con.execute(
        """
        SELECT COUNT(*) FROM (
            SELECT date_key, market_key, commodity_key, unit_key, price_type_key
            FROM dw.fact_prices
            GROUP BY ALL HAVING COUNT(*) > 1
        )
        """
    ).fetchone()[0]
    assert fact_grain_dups == 0

    for fk, dim, pk in [
        ("date_key", "dim_date", "date_key"),
        ("market_key", "dim_market", "market_key"),
        ("commodity_key", "dim_commodity", "commodity_key"),
        ("unit_key", "dim_unit", "unit_key"),
        ("price_type_key", "dim_price_type", "price_type_key"),
    ]:
        orphans = con.execute(
            f"SELECT COUNT(*) FROM dw.fact_prices f ANTI JOIN dw.{dim} d ON f.{fk} = d.{pk}"
        ).fetchone()[0]
        assert orphans == 0, f"Found {orphans} orphan keys for {fk}"

    unmatched_markets = con.execute(
        "SELECT COUNT(*) FROM raw.wfp_food_prices r ANTI JOIN raw.wfp_markets m USING (market_id)"
    ).fetchone()[0]

    validation = pd.DataFrame(
        [
            ("raw price rows", raw_rows),
            ("fact price rows", fact_rows),
            ("date dimension days", con.execute("SELECT COUNT(*) FROM dw.dim_date").fetchone()[0]),
            ("market dimension rows", con.execute("SELECT COUNT(*) FROM dw.dim_market").fetchone()[0]),
            ("commodity dimension rows", con.execute("SELECT COUNT(*) FROM dw.dim_commodity").fetchone()[0]),
            ("unit dimension rows", con.execute("SELECT COUNT(*) FROM dw.dim_unit").fetchone()[0]),
            ("price type dimension rows", con.execute("SELECT COUNT(*) FROM dw.dim_price_type").fetchone()[0]),
            ("fact grain duplicate groups", fact_grain_dups),
            ("declared primary key constraints", len(declared_pks)),
            ("unmatched price market IDs", unmatched_markets),
            ("sum(price) reconciliation", float(fact_sum_price - raw_sum_price)),
            ("sum(usdprice) reconciliation", float(fact_sum_usd - raw_sum_usd)),
        ],
        columns=["check", "value"],
    )
    validation.to_csv(table_dir / "warehouse_validation.csv", index=False)
    return con, validation


def run_olap_examples(con: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    """Run descriptive OLAP queries counting observations without pooling cross-unit prices."""
    roll_up = con.execute(
        """
        SELECT d.year, c.category, COUNT(*) AS observations
        FROM dw.fact_prices f
        JOIN dw.dim_date d USING (date_key)
        JOIN dw.dim_commodity c USING (commodity_key)
        GROUP BY d.year, c.category
        ORDER BY d.year, c.category
        """
    ).df()
    slice_actual = con.execute(
        """
        SELECT d.year, COUNT(*) AS exact_actual_observations
        FROM dw.fact_prices f
        JOIN dw.dim_date d USING (date_key)
        WHERE f.priceflag = 'actual'
        GROUP BY d.year
        ORDER BY d.year
        """
    ).df()
    dice_retail_cereals = con.execute(
        """
        SELECT d.year, u.unit, COUNT(*) AS observations
        FROM dw.fact_prices f
        JOIN dw.dim_date d USING (date_key)
        JOIN dw.dim_commodity c USING (commodity_key)
        JOIN dw.dim_unit u USING (unit_key)
        WHERE f.priceflag = 'actual' AND f.pricetype = 'Retail'
          AND c.category = 'cereals and tubers' AND d.year BETWEEN 2020 AND 2022
        GROUP BY d.year, u.unit
        ORDER BY d.year, u.unit
        """
    ).df()
    drill_down_2024 = con.execute(
        """
        SELECT d.year, d.month, d.month_name, c.category, COUNT(*) AS observations
        FROM dw.fact_prices f
        JOIN dw.dim_date d USING (date_key)
        JOIN dw.dim_commodity c USING (commodity_key)
        WHERE d.year = 2024
        GROUP BY d.year, d.month, d.month_name, c.category
        ORDER BY d.month, c.category
        """
    ).df()
    return {
        "roll_up": roll_up,
        "slice_actual": slice_actual,
        "dice_retail_cereals": dice_retail_cereals,
        "drill_down_2024": drill_down_2024,
    }


def main() -> None:
    prices, markets = load_raw_tables()
    con, validation = build_star_schema(prices, markets)
    print("WAREHOUSE VALIDATION")
    print(validation.to_string(index=False))
    olap = run_olap_examples(con)
    print("\nOLAP DICE (actual retail cereals, 2020-2022):")
    print(olap["dice_retail_cereals"].to_string(index=False))
    con.close()


if __name__ == "__main__":
    main()
