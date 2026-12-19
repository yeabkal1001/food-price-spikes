"""Exploratory data analysis, population reconciliation, and jump audit."""

import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from src.source_audit import PRICE_FILE, ROOT_DIR, TABLE_DIR, load_raw_tables
from src.warehouse import prepare_dimension_sources


FIGURE_DIR = ROOT_DIR / "outputs" / "figures"
SERIES_KEYS = ["market_id", "commodity_id", "unit", "currency", "pricetype"]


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


def prepare_primary_retail_food(prices: pd.DataFrame, markets: pd.DataFrame) -> pd.DataFrame:
    """Filter to exact-actual food retail ETB positive rows and attach market metadata."""
    mask = (
        prices["priceflag"].eq("actual")
        & prices["category"].str.casefold().ne("non-food")
        & prices["pricetype"].eq("Retail")
        & prices["currency"].eq("ETB")
        & prices["price"].gt(0)
    )
    food = prices.loc[mask].copy()
    dims = prepare_dimension_sources(prices, markets)
    market_meta = dims["dim_market"][["market_id", "market", "admin1"]].rename(
        columns={"market": "market_ref", "admin1": "region_ref"}
    )
    food = food.merge(market_meta, on="market_id", how="left", validate="many_to_one")
    food["market_name"] = food["market"].combine_first(food["market_ref"])
    food["region"] = food["admin1"].combine_first(food["region_ref"])
    food["month"] = food["date"].dt.to_period("M")
    assert food.groupby(SERIES_KEYS + ["month"]).size().max() == 1
    return food.sort_values(SERIES_KEYS + ["month"]).reset_index(drop=True)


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


def compute_observed_adjacent_changes(food: pd.DataFrame) -> pd.DataFrame:
    """Join exact consecutive calendar months (t -> t+1) without bridging gaps."""
    base = food.sort_values(SERIES_KEYS + ["month"]).copy()
    current = base.copy()
    current["origin_month"] = current["month"]
    current["target_month"] = current["month"] + 1
    nxt = base[SERIES_KEYS + ["month", "price"]].rename(
        columns={"month": "target_month", "price": "next_price"}
    )
    pairs = current.merge(nxt, on=SERIES_KEYS + ["target_month"], how="inner", validate="one_to_one")
    pairs["observed_pct_change"] = 100.0 * (pairs["next_price"] / pairs["price"] - 1.0)
    pairs["target_calendar_month"] = pairs["target_month"].map(lambda p: p.month)
    return pairs


def audit_large_changes(
    food: pd.DataFrame,
    pairs: pd.DataFrame,
    table_dir: Path = TABLE_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flag >100% monthly movements with neighbor & peer context; retain all rows."""
    table_dir.mkdir(parents=True, exist_ok=True)
    abs_chg = pairs["observed_pct_change"].abs()

    counts_rows = [
        {
            "group": "All adjacent-month pairs",
            "examples": int(len(pairs)),
            "absolute_change_over_100_pct": int(abs_chg.gt(100).sum()),
            "absolute_change_over_500_pct": int(abs_chg.gt(500).sum()),
        }
    ]
    for cat, grp in pairs.groupby("category", sort=True):
        c_abs = grp["observed_pct_change"].abs()
        counts_rows.append(
            {
                "group": cat,
                "examples": int(len(grp)),
                "absolute_change_over_100_pct": int(c_abs.gt(100).sum()),
                "absolute_change_over_500_pct": int(c_abs.gt(500).sum()),
            }
        )
    counts_df = pd.DataFrame(counts_rows)

    top20 = pairs.assign(abs_pct_change=abs_chg).loc[lambda d: d["abs_pct_change"].gt(100)].nlargest(
        20, "abs_pct_change"
    ).copy()
    history = food[SERIES_KEYS + ["month", "price", "usdprice"]].copy()
    top20 = top20.merge(
        history[SERIES_KEYS + ["month", "usdprice"]].rename(
            columns={"month": "origin_month", "usdprice": "origin_usdprice"}
        ),
        on=SERIES_KEYS + ["origin_month"],
        how="left",
        validate="one_to_one",
    ).merge(
        history[SERIES_KEYS + ["month", "usdprice"]].rename(
            columns={"month": "target_month", "usdprice": "next_usdprice"}
        ),
        on=SERIES_KEYS + ["target_month"],
        how="left",
        validate="one_to_one",
    )
    top20["previous_month"] = top20["origin_month"] - 1
    top20 = top20.merge(
        history[SERIES_KEYS + ["month", "price"]].rename(
            columns={"month": "previous_month", "price": "previous_price"}
        ),
        on=SERIES_KEYS + ["previous_month"],
        how="left",
        validate="one_to_one",
    )
    top20["following_month"] = top20["target_month"] + 1
    top20 = top20.merge(
        history[SERIES_KEYS + ["month", "price"]].rename(
            columns={"month": "following_month", "price": "following_price"}
        ),
        on=SERIES_KEYS + ["following_month"],
        how="left",
        validate="one_to_one",
    )

    peer_rows = []
    for r in top20.itertuples(index=False):
        peers = food.loc[
            food["commodity_id"].eq(r.commodity_id)
            & food["unit"].eq(r.unit)
            & food["currency"].eq(r.currency)
            & food["pricetype"].eq(r.pricetype)
            & food["month"].eq(r.target_month)
            & food["market_id"].ne(r.market_id),
            "price",
        ]
        peer_rows.append(
            {
                "other_markets_observed": int(len(peers)),
                "other_market_median_next_price": float(peers.median()) if len(peers) else np.nan,
            }
        )
    top20 = pd.concat([top20.reset_index(drop=True), pd.DataFrame(peer_rows)], axis=1)
    top20["origin_etb_per_usd_as_reported"] = top20["price"] / top20["origin_usdprice"].replace(0, np.nan)
    top20["next_etb_per_usd_as_reported"] = top20["next_price"] / top20["next_usdprice"].replace(0, np.nan)
    top20 = top20[
        [
            "date", "target_month", "market_id", "market_name", "region", "commodity_id", "commodity",
            "category", "unit", "currency", "priceflag", "pricetype", "previous_price", "price",
            "next_price", "following_price", "observed_pct_change", "abs_pct_change",
            "origin_usdprice", "next_usdprice", "other_markets_observed",
            "other_market_median_next_price", "origin_etb_per_usd_as_reported",
            "next_etb_per_usd_as_reported",
        ]
    ].sort_values("abs_pct_change", ascending=False)

    counts_df.to_csv(table_dir / "large_change_counts_for_review.csv", index=False)
    top20.to_csv(table_dir / "large_monthly_changes_for_review.csv", index=False)
    return counts_df, top20


def generate_eda_outputs(
    food: pd.DataFrame,
    unit_profile: pd.DataFrame,
    pairs: pd.DataFrame,
    figure_dir: Path = FIGURE_DIR,
    table_dir: Path = TABLE_DIR,
) -> None:
    """Generate unit-aware EDA plots and monthly/2024 descriptive summaries."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.figsize": (10, 5), "axes.grid": True, "grid.alpha": 0.25})

    full_month_axis = pd.period_range(food["month"].min(), food["month"].max(), freq="M")

    # 1. Monthly coverage by category
    monthly_coverage = food.groupby(["month", "category"]).size().unstack(fill_value=0).sort_index()
    fig, ax = plt.subplots(figsize=(12, 5))
    monthly_coverage.index = monthly_coverage.index.to_timestamp()
    monthly_coverage.plot.area(ax=ax, alpha=0.85, linewidth=0)
    ax.set_title("Actual retail food-price observation coverage by category")
    ax.set_ylabel("Observed records (not price levels)")
    ax.set_xlabel("Observation month")
    fig.tight_layout()
    fig.savefig(figure_dir / "eda_monthly_coverage_by_category.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. Price distributions separated by unit
    units = unit_profile["unit"].tolist()
    ncols = 3
    nrows = math.ceil(len(units) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4 * nrows), squeeze=False)
    for ax, unit in zip(axes.ravel(), units):
        vals = food.loc[food["unit"].eq(unit), "price"].dropna()
        ax.boxplot(vals, showfliers=False, vert=True)
        ax.set_yscale("log")
        ax.set_title(f"{unit}: n={len(vals):,}")
        ax.set_ylabel("Nominal ETB price (log scale)")
        ax.set_xticks([])
    for ax in axes.ravel()[len(units) :]:
        ax.axis("off")
    fig.suptitle("Retail food-price distributions, separated by unit", y=1.01)
    fig.tight_layout()
    fig.savefig(figure_dir / "eda_price_distributions_by_unit.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. Within-series rebased category trends
    food = food.sort_values(SERIES_KEYS + ["month"]).copy()
    food["series_index_100"] = food.groupby(SERIES_KEYS, sort=False)["price"].transform(
        lambda x: 100.0 * x / x.iloc[0]
    )
    cat_idx = (
        food.groupby(["month", "category"])["series_index_100"]
        .median()
        .unstack("category")
        .sort_index()
        .reindex(full_month_axis)
    )
    fig, ax = plt.subplots(figsize=(12, 5))
    cat_idx.index = cat_idx.index.to_timestamp()
    cat_idx.plot(ax=ax, linewidth=1.5)
    ax.set_title("Median within-series price index by food category (each series starts at 100)")
    ax.set_ylabel("Index (series-specific base = 100)")
    ax.set_xlabel("Observation month")
    fig.tight_layout()
    fig.savefig(figure_dir / "eda_rebased_category_trends.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 4. Top commodity trends (rebased within series, unit explicit)
    top_combos = (
        food.groupby(["commodity_id", "commodity", "unit"])
        .size()
        .sort_values(ascending=False)
        .head(5)
        .index
    )
    fig, ax = plt.subplots(figsize=(12, 5))
    for cid, cname, uname in top_combos:
        sub = food.loc[food["commodity_id"].eq(cid) & food["unit"].eq(uname)]
        idx = sub.groupby("month")["series_index_100"].median().sort_index().reindex(full_month_axis)
        ax.plot(idx.index.to_timestamp(), idx, label=f"{cname} ({uname})")
    ax.set_title("Observed commodity-level trends (median market series rebased to 100)")
    ax.set_ylabel("Within-series price index (not pooled ETB)")
    ax.set_xlabel("Observation month")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(figure_dir / "eda_top_commodity_trends.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 5. Same commodity and unit across widest-coverage markets
    focus_id, focus_commodity, focus_unit = (
        food.groupby(["commodity_id", "commodity", "unit"])["market_id"]
        .nunique()
        .sort_values(ascending=False)
        .index[0]
    )
    focus = food.loc[food["commodity_id"].eq(focus_id) & food["unit"].eq(focus_unit)].copy()
    top_markets = focus.groupby(["market_id", "market_name"]).size().sort_values(ascending=False).head(6).index
    fig, ax = plt.subplots(figsize=(12, 5))
    for mid, mname in top_markets:
        part = focus.loc[focus["market_id"].eq(mid)].set_index("month")["price"].reindex(full_month_axis)
        ax.plot(full_month_axis.to_timestamp() + pd.Timedelta(days=14), part, label=f"{mname} ({mid})", alpha=0.85)
    ax.set_title(f"Nominal prices for the same commodity/unit across selected markets: {focus_commodity} ({focus_unit})")
    ax.set_ylabel(f"ETB per {focus_unit}")
    ax.set_xlabel("Observation date")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(figure_dir / "eda_same_commodity_market_trends.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 6. Missing-month coverage heatmap for top 12 series
    top_series = food.groupby(SERIES_KEYS).size().sort_values(ascending=False).head(12).index
    cov_sub = food.set_index(SERIES_KEYS).loc[top_series].reset_index()
    cov_sub["series_label"] = cov_sub.apply(lambda r: f"{r.market_name} | {r.commodity} | {r.unit}", axis=1)
    cov_sub["month_label"] = cov_sub["month"].astype(str)
    presence = cov_sub.pivot_table(
        index="series_label", columns="month_label", values="price", aggfunc="size", fill_value=0
    )
    month_axis = full_month_axis.astype(str)
    presence = presence.reindex(columns=month_axis, fill_value=0)
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.imshow(presence.to_numpy(), aspect="auto", interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    ax.set_yticks(range(len(presence.index)))
    ax.set_yticklabels(presence.index, fontsize=7)
    year_positions = [i for i, lbl in enumerate(month_axis) if lbl.endswith("-01")]
    ax.set_xticks(year_positions)
    ax.set_xticklabels([month_axis[i][:4] for i in year_positions])
    ax.set_title("Monthly observation coverage in 12 frequently observed market-commodity-unit series")
    ax.set_xlabel("Calendar year; colored cell = observed month, blank = missing month")
    fig.tight_layout()
    fig.savefig(figure_dir / "eda_missing_month_coverage.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 7. Observed monthly percentage-change distribution (1st-99th zoomed)
    low, high = pairs["observed_pct_change"].quantile([0.01, 0.99])
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(pairs["observed_pct_change"], bins=80, color="#5875a4", alpha=0.85)
    ax.set_xlim(low, high)
    ax.set_title("One-month percentage-change distribution (visual axis limited to 1st-99th percentiles)")
    ax.set_xlabel("Observed percentage change (%)")
    ax.set_ylabel("Calendar-adjacent pairs")
    fig.tight_layout()
    fig.savefig(figure_dir / "eda_monthly_pct_change_distribution.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 8. Seasonality by calendar month
    month_boxes = [
        pairs.loc[pairs["target_calendar_month"].eq(m), "observed_pct_change"] for m in range(1, 13)
    ]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.boxplot(month_boxes, showfliers=False)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels([pd.Timestamp(2000, m, 1).strftime("%b") for m in range(1, 13)])
    ax.set_title("One-month food retail price changes by target calendar month")
    ax.set_ylabel("Percentage change (%)")
    ax.set_xlabel("Target month-of-year")
    fig.tight_layout()
    fig.savefig(figure_dir / "eda_percent_change_seasonality.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 9. Monthly change timeline with descriptive Aug 2024 FX context
    monthly_stats = (
        pairs.groupby("target_month")["observed_pct_change"]
        .agg(
            observations="count",
            median_pct_change="median",
            mean_absolute_pct_change=lambda x: np.mean(np.abs(x)),
        )
        .reset_index()
    )
    monthly_stats["target_month_ts"] = monthly_stats["target_month"].map(lambda p: p.to_timestamp())
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(monthly_stats["target_month_ts"], monthly_stats["median_pct_change"], label="Median monthly change")
    ax.axvline(pd.Timestamp("2024-08-01"), color="darkred", linestyle="--", label="Aug 2024 (after 29 Jul FX reform)")
    ax.set_title("Median observed one-month percentage change over time")
    ax.set_ylabel("Median percentage change (%)")
    ax.set_xlabel("Target month")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "eda_monthly_change_context_2024.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    pre = pairs.loc[pairs["target_month"] < pd.Period("2024-08", freq="M"), "observed_pct_change"]
    post = pairs.loc[pairs["target_month"] >= pd.Period("2024-08", freq="M"), "observed_pct_change"]
    reform_summary = pd.DataFrame(
        [
            ("Before Aug 2024", len(pre), float(pre.median()), float(np.mean(np.abs(pre)))),
            ("Aug 2024 onward", len(post), float(post.median()), float(np.mean(np.abs(post)))),
        ],
        columns=["period", "examples", "median_pct_change", "mean_absolute_pct_change"],
    )
    monthly_stats.to_csv(table_dir / "monthly_change_eda.csv", index=False)
    reform_summary.to_csv(table_dir / "august_2024_descriptive_summary.csv", index=False)


def main() -> None:
    prices, markets = load_raw_tables()
    build_filter_reconciliation(prices)
    compare_pandas_polars_counts(prices)
    food = prepare_primary_retail_food(prices, markets)
    unit_profile = summarize_prices_by_unit(food)
    pairs = compute_observed_adjacent_changes(food)
    counts_df, _ = audit_large_changes(food, pairs)
    generate_eda_outputs(food, unit_profile, pairs)
    print(f"Observed primary series: {food.groupby(SERIES_KEYS).ngroups:,}")
    print(f"Calendar-adjacent pairs: {len(pairs):,}")
    print("LARGE-CHANGE REVIEW COUNTS (RETAINED):")
    print(counts_df.to_string(index=False))


if __name__ == "__main__":
    main()
