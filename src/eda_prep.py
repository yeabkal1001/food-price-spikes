"""Exploratory data analysis and preparation checks using Pandas and Polars."""

from pathlib import Path
import pandas as pd
import polars as pl

from src.source_audit import PRICE_FILE, TABLE_DIR, load_raw_tables


def build_filter_reconciliation(prices: pd.DataFrame, table_dir: Path = TABLE_DIR) -> pd.DataFrame:
    """Count surviving rows at each explicit population-selection rule."""
    table_dir.mkdir(parents=True, exist_ok=True)
    food_mask = prices["category"].str.casefold().ne("non-food")
    actual_mask = prices["priceflag"].eq("actual")
    retail_mask = prices["pricetype"].eq("Retail")
    etb_mask = prices["currency"].eq("ETB")
    positive_mask = prices["price"].gt(0)

    reconciliation = pd.DataFrame(
        [
            ("All source price records", len(prices)),
            ("Exact actual flag", int(actual_mask.sum())),
            ("Actual food (non-food excluded)", int((actual_mask & food_mask).sum())),
            ("Actual food retail", int((actual_mask & food_mask & retail_mask).sum())),
            ("Actual food retail ETB", int((actual_mask & food_mask & retail_mask & etb_mask).sum())),
            (
                "Primary sample: positive price",
                int((actual_mask & food_mask & retail_mask & etb_mask & positive_mask).sum()),
            ),
        ],
        columns=["scope_step", "rows"],
    )
    reconciliation.to_csv(table_dir / "filter_reconciliation.csv", index=False)
    return reconciliation


def filter_primary_retail_food(prices: pd.DataFrame) -> pd.DataFrame:
    """Apply explicit primary-sample filters without bridging or dropping extremes."""
    mask = (
        prices["priceflag"].eq("actual")
        & prices["category"].str.casefold().ne("non-food")
        & prices["pricetype"].eq("Retail")
        & prices["currency"].eq("ETB")
        & prices["price"].gt(0)
    )
    return prices.loc[mask].copy()


def compare_pandas_polars_counts(
    prices_pd: pd.DataFrame,
    price_path: Path = PRICE_FILE,
    table_dir: Path = TABLE_DIR,
) -> pd.DataFrame:
    """Compare category x priceflag grouped counts across Pandas and Polars with explicit null buckets."""
    table_dir.mkdir(parents=True, exist_ok=True)
    prices_pl = pl.read_csv(price_path, try_parse_dates=True)
    assert prices_pl.height == len(prices_pd)
    assert prices_pl.get_column("market_id").n_unique() == prices_pd["market_id"].nunique()
    assert prices_pl.get_column("commodity_id").n_unique() == prices_pd["commodity_id"].nunique()

    polars_rows = (
        prices_pl.with_columns(
            [
                pl.col("category").cast(pl.String).fill_null("__MISSING__"),
                pl.col("priceflag").cast(pl.String).fill_null("__MISSING__"),
            ]
        )
        .group_by(["category", "priceflag"])
        .agg(pl.len().alias("records"))
        .sort(["category", "priceflag"])
        .to_dicts()
    )
    polars_df = pd.DataFrame(polars_rows).sort_values(["category", "priceflag"]).reset_index(drop=True)
    polars_df["records"] = polars_df["records"].astype("int64")

    pandas_df = (
        prices_pd.assign(
            category=prices_pd["category"].fillna("__MISSING__").astype(str),
            priceflag=prices_pd["priceflag"].fillna("__MISSING__").astype(str),
        )
        .groupby(["category", "priceflag"], dropna=False)
        .size()
        .rename("records")
        .reset_index()
        .sort_values(["category", "priceflag"])
        .reset_index(drop=True)
    )
    pandas_df["records"] = pandas_df["records"].astype("int64")

    merged = pandas_df.merge(
        polars_df,
        on=["category", "priceflag"],
        how="outer",
        suffixes=("_pandas", "_polars"),
        validate="one_to_one",
    )
    merged["counts_match"] = merged["records_pandas"].eq(merged["records_polars"])
    assert merged["counts_match"].all(), merged.loc[~merged["counts_match"]]
    merged.to_csv(table_dir / "polars_pandas_category_flag_counts.csv", index=False)
    return merged


def summarize_prices_by_unit(food: pd.DataFrame, table_dir: Path = TABLE_DIR) -> pd.DataFrame:
    """Summarize nominal ETB prices separately by unit so incompatible scales are never pooled."""
    table_dir.mkdir(parents=True, exist_ok=True)
    unit_profile = (
        food.groupby("unit")["price"]
        .agg(
            observations="count",
            mean="mean",
            median="median",
            std="std",
            minimum="min",
            q25=lambda s: s.quantile(0.25),
            q75=lambda s: s.quantile(0.75),
            maximum="max",
            skew="skew",
        )
        .reset_index()
        .sort_values("observations", ascending=False)
    )
    unit_profile.to_csv(table_dir / "price_summary_by_unit.csv", index=False)
    return unit_profile


def main() -> None:
    prices, _ = load_raw_tables()
    reconciliation = build_filter_reconciliation(prices)
    parity = compare_pandas_polars_counts(prices)
    food = filter_primary_retail_food(prices)
    unit_profile = summarize_prices_by_unit(food)
    print("FILTER RECONCILIATION")
    print(reconciliation.to_string(index=False))
    print("\nPOLARS VS PANDAS PARITY:")
    print(parity.to_string(index=False))
    print("\nPrice summary by unit rows:", len(unit_profile))


if __name__ == "__main__":
    main()
