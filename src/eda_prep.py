from __future__ import annotations
from pathlib import Path
import duckdb
import pandas as pd
import polars as pl


def compare_polars_pandas_categories(raw_dir: Path) -> tuple[pl.DataFrame, pd.DataFrame]:
    glob_path = (raw_dir / "wfp_food_prices_global_*.csv").as_posix()
    files = sorted(raw_dir.glob("wfp_food_prices_global_*.csv"))
    cat_pl = (
        pl.scan_csv(glob_path, try_parse_dates=True)
        .filter((pl.col("priceflag") == "actual") & (pl.col("pricetype") == "Retail") & (pl.col("date") <= pl.date(2026, 3, 15)))
        .group_by("category")
        .agg(pl.len().alias("n_obs"), pl.col("countryiso3").n_unique().alias("n_countries"))
        .sort("n_obs", descending=True)
        .collect()
    )
    frames = [pd.read_csv(f, usecols=["category", "countryiso3", "priceflag", "pricetype", "date"]) for f in files]
    all_pd = pd.concat(frames, ignore_index=True)
    cat_pd = (
        all_pd.loc[(all_pd["priceflag"] == "actual") & (all_pd["pricetype"] == "Retail") & (all_pd["date"] <= "2026-03-15")]
        .groupby("category", as_index=False)
        .agg(n_obs=("category", "size"), n_countries=("countryiso3", "nunique"))
        .sort_values("n_obs", ascending=False)
        .reset_index(drop=True)
    )
    assert cat_pd["n_obs"].tolist() == cat_pl["n_obs"].to_list()
    return cat_pl, cat_pd


def category_dispersion_iqr(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute("""
        WITH base AS (
            SELECT c.category, m.market_id, c.commodity_id, u.unit, pt.currency, d.full_date AS obs_date, f.price,
                   lag(d.full_date) OVER w AS prev_date, lag(f.price) OVER w AS prev_price
            FROM dw.fact_prices f
            JOIN dw.dim_date d USING (date_key) JOIN dw.dim_market m USING (market_key)
            JOIN dw.dim_commodity c USING (commodity_key) JOIN dw.dim_unit u USING (unit_key) JOIN dw.dim_price_type pt USING (price_type_key)
            WHERE pt.priceflag = 'actual' AND pt.pricetype = 'Retail'
              AND d.full_date <= DATE '2026-03-15' AND c.category != 'non-food' AND f.price > 0
            WINDOW w AS (PARTITION BY m.market_id, c.commodity_id, u.unit, pt.currency ORDER BY d.full_date)
        ),
        pairs AS (
            SELECT category, ((price - prev_price) / prev_price) * 100.0 AS pct_change
            FROM base WHERE prev_date IS NOT NULL AND date_diff('month', prev_date, obs_date) = 1 AND prev_price > 0
        )
        SELECT category, count(*) AS n_pairs,
               round(quantile_cont(pct_change, 0.75) - quantile_cont(pct_change, 0.25), 2) AS iqr_pp,
               round(100 * avg(CASE WHEN pct_change >= 10.0 THEN 1 ELSE 0 END), 2) AS spike_10_pct
        FROM pairs GROUP BY category ORDER BY n_pairs DESC
    """).fetchdf()
