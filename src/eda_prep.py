"""Initial exploratory checks on units, categories, and price dispersion."""

from pathlib import Path
import pandas as pd

from src.source_audit import TABLE_DIR, load_raw_tables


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
    food = filter_primary_retail_food(prices)
    unit_profile = summarize_prices_by_unit(food)
    print(f"Filtered exact-actual retail food rows: {len(food):,}")
    print("\nPrice summary by measurement unit (ETB; never pool across units):")
    print(unit_profile.to_string(index=False))

    # Quick check of adjacent-month % change spread by food category for Issue #3
    ordered = food.sort_values(["market_id", "commodity_id", "unit", "date"]).copy()
    ordered["month"] = ordered["date"].dt.to_period("M")
    ordered["prev_month"] = ordered.groupby(["market_id", "commodity_id", "unit"])["month"].shift(1)
    ordered["prev_price"] = ordered.groupby(["market_id", "commodity_id", "unit"])["price"].shift(1)
    adj = ordered.loc[ordered["month"] == ordered["prev_month"] + 1].copy()
    adj["pct_change"] = 100.0 * (adj["price"] / adj["prev_price"] - 1.0)
    cat_vol = (
        adj.groupby("category")["pct_change"]
        .agg(pairs="count", median_pct="median", iqr_pct=lambda s: s.quantile(0.75) - s.quantile(0.25), pct_ge_10=lambda s: 100.0 * s.ge(10).mean())
        .reset_index()
        .sort_values("pairs", ascending=False)
    )
    print("\nAdjacent-month percentage-change spread by category:")
    print(cat_vol.to_string(index=False))


if __name__ == "__main__":
    main()
