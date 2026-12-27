from __future__ import annotations
from pathlib import Path
import duckdb


def build_global_warehouse(raw_dir: Path, db_path: Path) -> duckdb.DuckDBPyConnection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = duckdb.connect(str(db_path))
    glob_path = (raw_dir / "wfp_food_prices_global_*.csv").as_posix()

    con.execute("CREATE SCHEMA IF NOT EXISTS raw; CREATE SCHEMA IF NOT EXISTS dw;")
    con.execute(f"""
        CREATE OR REPLACE TABLE raw.wfp_prices AS
        SELECT CAST(countryiso3 AS VARCHAR) AS countryiso3, CAST(date AS DATE) AS date,
               CAST(admin1 AS VARCHAR) AS admin1,           CAST(admin2 AS VARCHAR) AS admin2,
               CAST(market AS VARCHAR) AS market,           CAST(market_id AS BIGINT) AS market_id,
               CAST(latitude AS DOUBLE) AS latitude,        CAST(longitude AS DOUBLE) AS longitude,
               CAST(category AS VARCHAR) AS category,       CAST(commodity AS VARCHAR) AS commodity,
               CAST(commodity_id AS BIGINT) AS commodity_id, CAST(unit AS VARCHAR) AS unit,
               CAST(priceflag AS VARCHAR) AS priceflag,     CAST(pricetype AS VARCHAR) AS pricetype,
               CAST(currency AS VARCHAR) AS currency,       CAST(price AS DOUBLE) AS price,
               CAST(usdprice AS DOUBLE) AS usdprice
        FROM read_csv('{glob_path}', header=true, auto_detect=true)
    """)

    con.execute("""
        CREATE OR REPLACE TABLE dw.dim_date AS
        SELECT DISTINCT CAST(strftime(date, '%Y%m%d') AS INTEGER) AS date_key,
               date AS full_date, year(date) AS calendar_year,
               quarter(date) AS calendar_quarter, month(date) AS calendar_month,
               strftime(date, '%B') AS month_name
        FROM raw.wfp_prices ORDER BY full_date
    """)
    con.execute("""
        CREATE OR REPLACE TABLE dw.dim_market AS
        SELECT md5(CAST(market_id AS VARCHAR)) AS market_key, market_id,
               any_value(countryiso3) AS countryiso3, any_value(admin1) AS admin1,
               any_value(admin2) AS admin2, any_value(market) AS market,
               any_value(latitude) AS latitude, any_value(longitude) AS longitude
        FROM raw.wfp_prices GROUP BY market_id
    """)
    con.execute("""
        CREATE OR REPLACE TABLE dw.dim_commodity AS
        SELECT md5(CAST(commodity_id AS VARCHAR)) AS commodity_key, commodity_id,
               any_value(category) AS category, any_value(commodity) AS commodity
        FROM raw.wfp_prices GROUP BY commodity_id
    """)
    con.execute("CREATE OR REPLACE TABLE dw.dim_unit AS SELECT DISTINCT md5(unit) AS unit_key, unit FROM raw.wfp_prices")
    con.execute("CREATE OR REPLACE TABLE dw.dim_price_type AS SELECT DISTINCT md5(pricetype || '|' || priceflag || '|' || currency) AS price_type_key, pricetype, priceflag, currency FROM raw.wfp_prices")
    con.execute("""
        CREATE OR REPLACE TABLE dw.fact_prices AS
        SELECT CAST(strftime(date, '%Y%m%d') AS INTEGER) AS date_key,
               md5(CAST(market_id AS VARCHAR)) AS market_key,
               md5(CAST(commodity_id AS VARCHAR)) AS commodity_key,
               md5(unit) AS unit_key,
               md5(pricetype || '|' || priceflag || '|' || currency) AS price_type_key,
               price, usdprice
        FROM raw.wfp_prices
    """)

    raw_n = con.execute("SELECT count(*) FROM raw.wfp_prices").fetchone()[0]
    fact_n = con.execute("SELECT count(*) FROM dw.fact_prices").fetchone()[0]
    assert raw_n == fact_n, f"Row count mismatch: {raw_n} vs {fact_n}"
    raw_sums = con.execute("SELECT round(sum(CAST(price AS DECIMAL(24, 4))), 2), round(sum(CAST(coalesce(usdprice, 0) AS DECIMAL(24, 4))), 2) FROM raw.wfp_prices").fetchone()
    dw_sums = con.execute("SELECT round(sum(CAST(price AS DECIMAL(24, 4))), 2), round(sum(CAST(coalesce(usdprice, 0) AS DECIMAL(24, 4))), 2) FROM dw.fact_prices").fetchone()
    assert raw_sums == dw_sums, f"Sum mismatch: {raw_sums} vs {dw_sums}"

    for tbl, pk in [
        ("dim_date", "date_key"), ("dim_market", "market_key"), ("dim_commodity", "commodity_key"),
        ("dim_unit", "unit_key"), ("dim_price_type", "price_type_key"),
        ("fact_prices", "date_key, market_key, commodity_key, unit_key, price_type_key"),
    ]:
        con.execute(f"ALTER TABLE dw.{tbl} ADD PRIMARY KEY ({pk})")
    return con
