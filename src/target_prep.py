"""Calendar-aligned target and past-only feature preparation (pre-modeling checkpoint)."""

from pathlib import Path
import numpy as np
import pandas as pd

from src.eda_prep import SERIES_KEYS, prepare_primary_retail_food
from src.source_audit import TABLE_DIR, load_raw_tables


NUMERIC_FEATURES = [
    "log_current_price",
    "pct_change_lag_1m",
    "pct_change_lag_3m",
    "pct_change_lag_12m",
    "recent_3m_volatility_pct",
]
CATEGORICAL_FEATURES = [
    "market_id_feature",
    "commodity",
    "category",
    "unit",
    "region",
    "target_month_name",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "target_pct_change"


def build_forecast_examples(observations: pd.DataFrame) -> pd.DataFrame:
    """Create calendar-adjacent t -> t+1 pairs and past-only lag features without bridging gaps."""
    required = set(SERIES_KEYS + ["date", "price", "market_name", "commodity", "category", "region"])
    missing_cols = required - set(observations.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    base = observations.copy()
    base["month"] = pd.to_datetime(base["date"]).dt.to_period("M")
    assert not base.duplicated(SERIES_KEYS + ["month"]).any(), (
        "Expected at most one observation per series-month."
    )
    base = base.sort_values(SERIES_KEYS + ["month"]).reset_index(drop=True)

    current = base.copy()
    current["origin_month"] = current["month"]
    current["target_month"] = current["month"] + 1
    next_prices = base[SERIES_KEYS + ["month", "price"]].rename(
        columns={"month": "target_month", "price": "next_price"}
    )
    examples = current.merge(
        next_prices, on=SERIES_KEYS + ["target_month"], how="inner", validate="one_to_one"
    )
    examples[TARGET] = 100.0 * (examples["next_price"] / examples["price"] - 1.0)
    examples["log_current_price"] = np.log(examples["price"])

    for lag in (1, 3, 12):
        lookup = base[SERIES_KEYS + ["month", "price"]].copy()
        lookup["origin_month"] = lookup["month"] + lag
        lookup = lookup.rename(columns={"price": f"price_lag_{lag}m"})
        examples = examples.merge(
            lookup[SERIES_KEYS + ["origin_month", f"price_lag_{lag}m"]],
            on=SERIES_KEYS + ["origin_month"],
            how="left",
            validate="one_to_one",
        )
        examples[f"pct_change_lag_{lag}m"] = 100.0 * (
            examples["price"] / examples[f"price_lag_{lag}m"] - 1.0
        )

    # Volatility over the latest 3 consecutive past 1-month returns observed by origin_month
    end = base[SERIES_KEYS + ["month", "price"]].rename(
        columns={"month": "end_month", "price": "end_price"}
    )
    start = base[SERIES_KEYS + ["month", "price"]].copy()
    start["end_month"] = start["month"] + 1
    start = start.rename(columns={"price": "start_price"})
    one_step = end.merge(
        start[SERIES_KEYS + ["end_month", "start_price"]],
        on=SERIES_KEYS + ["end_month"],
        how="inner",
        validate="one_to_one",
    )
    one_step["monthly_return_pct"] = 100.0 * (one_step["end_price"] / one_step["start_price"] - 1.0)

    for offset in (0, 1, 2):
        lookup = one_step[SERIES_KEYS + ["end_month", "monthly_return_pct"]].copy()
        lookup["origin_month"] = lookup["end_month"] + offset
        lookup = lookup.rename(columns={"monthly_return_pct": f"return_{offset}m_ago"})
        examples = examples.merge(
            lookup[SERIES_KEYS + ["origin_month", f"return_{offset}m_ago"]],
            on=SERIES_KEYS + ["origin_month"],
            how="left",
            validate="one_to_one",
        )

    recent_returns = examples[["return_0m_ago", "return_1m_ago", "return_2m_ago"]]
    all_three_known = recent_returns.notna().all(axis=1)
    examples["recent_3m_volatility_pct"] = np.nan
    examples.loc[all_three_known, "recent_3m_volatility_pct"] = recent_returns.loc[
        all_three_known
    ].std(axis=1, ddof=0)

    examples["market_id_feature"] = examples["market_id"].astype("string")
    examples["target_month_name"] = examples["target_month"].map(lambda p: p.strftime("%B"))

    assert examples["target_month"].eq(examples["origin_month"] + 1).all()
    assert np.isfinite(examples[TARGET]).all()
    return examples


def audit_feature_missingness(
    forecast_examples: pd.DataFrame, table_dir: Path = TABLE_DIR
) -> pd.DataFrame:
    """Audit lag feature missingness before Sprint-2 in-fold training imputation."""
    table_dir.mkdir(parents=True, exist_ok=True)
    missingness = (
        forecast_examples[FEATURES]
        .isna()
        .sum()
        .rename("missing_feature_values")
        .to_frame()
    )
    missingness["missing_percent"] = (
        100.0 * missingness["missing_feature_values"] / len(forecast_examples)
    )
    missingness.to_csv(table_dir / "feature_missingness.csv")
    return missingness


def main() -> None:
    prices, markets = load_raw_tables()
    food = prepare_primary_retail_food(prices, markets)
    examples = build_forecast_examples(food)
    missingness = audit_feature_missingness(examples)

    print(f"Observed series: {food.groupby(SERIES_KEYS).ngroups:,}")
    print(f"Forecastable series: {examples.groupby(SERIES_KEYS).ngroups:,}")
    print(f"Calendar-adjacent examples prepared: {len(examples):,}")
    print(f"Origin span: {examples['origin_month'].min()} to {examples['origin_month'].max()}")
    print("\nFEATURE MISSINGNESS (left as NaN until Sprint-2 training-fold imputation):")
    print(missingness.to_string())


if __name__ == "__main__":
    main()
