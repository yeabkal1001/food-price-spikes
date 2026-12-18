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
    prices_pd: pd.DataFrame, price_path: Path = PRICE_FILE
) -> pd.DataFrame:
    """Compare category x priceflag grouped counts across Pandas and Polars."""
    prices_pl = pl.read_csv(price_path, try_parse_dates=True)
    assert prices_pl.height == len(prices_pd)

    pd_counts = (
        prices_pd.groupby(["category", "priceflag"])
        .size()
        .rename("records_pandas")
        .reset_index()
        .sort_values(["category", "priceflag"])
        .reset_index(drop=True)
    )
    pl_counts = (
        prices_pl.group_by(["category", "priceflag"])
        .agg(pl.len().alias("records_polars"))
        .sort(["category", "priceflag"])
        .to_pandas()
    )
    assert pd_counts["records_pandas"].tolist() == pl_counts["records_polars"].tolist()
    return pd_counts.assign(records_polars=pl_counts["records_polars"])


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
    print(f"\nPolars vs Pandas grouped groups checked: {len(parity)}")
    print("\nPrice summary by unit (rows):", len(unit_profile))


if __name__ == "__main__":
    main()
