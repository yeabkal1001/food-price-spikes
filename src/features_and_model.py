from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

STAPLE_CATEGORIES = ("cereals and tubers", "pulses and nuts", "oil and fats")

NUMERIC_FEATURES = [
    "log_price", "log_usdprice", "lag1_pct", "lag2_pct", "lag3_pct", "lag6_pct", "lag12_pct",
    "ratio_ma6", "cv6", "z12_price", "pos_in_12m_range",
    "past_spike_rate", "country_same_month_lag1_pct", "country_same_month_spike_rate",
    "admin1_lag1_pct", "admin1_spike_rate", "market_basket_lag1_pct", "national_comm_lag1_pct",
    "relative_price_index", "fx_wedge_1m", "hist_obs",
]
CATEGORICAL_FEATURES = ["target_month", "category", "countryiso3"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


def compute_watchlist_metrics(scored_df: pd.DataFrame, top_k: float) -> dict:
    rank_pct = scored_df.groupby("target_date")["P(spike)"].rank(pct=True, ascending=False)
    flagged = (rank_pct <= top_k).astype(int)
    tp = int(((flagged == 1) & (scored_df["really_spike"] == 1)).sum())
    fp = int(((flagged == 1) & (scored_df["really_spike"] == 0)).sum())
    fn = int(((flagged == 0) & (scored_df["really_spike"] == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {"capacity": f"Top {int(top_k*100)}%", "flagged": int(flagged.sum()), "precision": round(prec, 3), "recall": round(rec, 3)}
