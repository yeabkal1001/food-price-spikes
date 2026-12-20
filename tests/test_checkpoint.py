"""Focused verification tests for the mid-project checkpoint (~55-60%)."""

import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from src.source_audit import ROOT_DIR, load_raw_tables, run_source_audit
from src.warehouse import build_star_schema
from src.eda_prep import (
    build_filter_reconciliation,
    compare_pandas_polars_counts,
    prepare_primary_retail_food,
)
from src.target_prep import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    build_forecast_examples,
)


class CheckpointPipelineTests(unittest.TestCase):
    """Verify source integrity, DuckDB star schema, EDA parity, and leakage guards."""

    def test_source_audit_and_filter_reconciliation(self) -> None:
        prices, markets = load_raw_tables(check_hashes=True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            audit = run_source_audit(prices, markets, table_dir=tmp_path)
            profile = dict(
                zip(audit["source_profile"]["measure"], audit["source_profile"]["value"])
            )
            self.assertEqual(int(profile["price_rows"]), 66125)
            self.assertEqual(int(profile["market_reference_rows"]), 327)
            self.assertEqual(int(profile["source_grain_duplicate_rows"]), 0)
            self.assertEqual(int(profile["unmatched_market_ids"]), 0)

            reconcile = build_filter_reconciliation(prices, table_dir=tmp_path)
            last_step = reconcile.iloc[-1]
            self.assertEqual(int(last_step["rows"]), 52245)

    def test_duckdb_star_schema_primary_keys_and_reconciliation(self) -> None:
        prices, markets = load_raw_tables(check_hashes=False)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            con, validation = build_star_schema(
                prices,
                markets,
                db_path=tmp_path / "test_wh.duckdb",
                table_dir=tmp_path,
            )
            try:
                checks = dict(zip(validation["check"], validation["value"]))
                self.assertEqual(int(checks["raw price rows"]), 66125)
                self.assertEqual(int(checks["fact price rows"]), 66125)
                self.assertEqual(int(checks["declared primary key constraints"]), 6)
                self.assertEqual(int(checks["fact grain duplicate groups"]), 0)
                self.assertEqual(int(checks["unmatched price market IDs"]), 0)
                self.assertAlmostEqual(float(checks["sum(price) reconciliation"]), 0.0, places=5)
                self.assertAlmostEqual(float(checks["sum(usdprice) reconciliation"]), 0.0, places=5)
            finally:
                con.close()

    def test_polars_pandas_parity(self) -> None:
        prices, _ = load_raw_tables(check_hashes=False)
        with tempfile.TemporaryDirectory() as tmp:
            parity = compare_pandas_polars_counts(prices, table_dir=Path(tmp))
            self.assertEqual(len(parity), 21)
            self.assertTrue(bool(parity["counts_match"].all()))

    def test_missing_month_gap_is_never_bridged(self) -> None:
        toy = pd.DataFrame(
            [
                {
                    "date": "2020-01-15", "market_id": 1, "commodity_id": 10,
                    "unit": "KG", "currency": "ETB", "pricetype": "Retail",
                    "price": 10.0, "market_name": "Toy", "commodity": "Toy food",
                    "category": "cereals and tubers", "region": "Toy region",
                },
                {
                    "date": "2020-02-15", "market_id": 1, "commodity_id": 10,
                    "unit": "KG", "currency": "ETB", "pricetype": "Retail",
                    "price": 11.0, "market_name": "Toy", "commodity": "Toy food",
                    "category": "cereals and tubers", "region": "Toy region",
                },
                {
                    "date": "2020-04-15", "market_id": 1, "commodity_id": 10,
                    "unit": "KG", "currency": "ETB", "pricetype": "Retail",
                    "price": 15.0, "market_name": "Toy", "commodity": "Toy food",
                    "category": "cereals and tubers", "region": "Toy region",
                },
            ]
        )
        toy["date"] = pd.to_datetime(toy["date"])
        examples = build_forecast_examples(toy)
        self.assertEqual(len(examples), 1)
        self.assertEqual(examples.iloc[0]["origin_month"], pd.Period("2020-01", freq="M"))
        self.assertEqual(examples.iloc[0]["target_month"], pd.Period("2020-02", freq="M"))

    def test_future_price_mutation_cannot_leak_into_origin_features(self) -> None:
        toy = pd.DataFrame(
            [
                {
                    "date": f"2020-0{m}-15", "market_id": 1, "commodity_id": 10,
                    "unit": "KG", "currency": "ETB", "pricetype": "Retail",
                    "price": 10.0 + m, "market_name": "Toy", "commodity": "Toy food",
                    "category": "cereals and tubers", "region": "Toy region",
                }
                for m in range(1, 6)
            ]
        )
        toy["date"] = pd.to_datetime(toy["date"])
        before = build_forecast_examples(toy)

        mutated = toy.copy()
        mutated.loc[mutated["date"].eq(pd.Timestamp("2020-04-15")), "price"] *= 1.5
        after = build_forecast_examples(mutated)

        origin = pd.Period("2020-03", freq="M")
        row_before = before.loc[before["origin_month"].eq(origin)].iloc[0]
        row_after = after.loc[after["origin_month"].eq(origin)].iloc[0]
        for col in NUMERIC_FEATURES + CATEGORICAL_FEATURES:
            a, b = row_before[col], row_after[col]
            if pd.isna(a) and pd.isna(b):
                continue
            if isinstance(a, (float, np.floating)):
                self.assertTrue(np.isclose(a, b), f"Future leakage detected in {col}")
            else:
                self.assertEqual(a, b, f"Future leakage detected in {col}")
        self.assertFalse(np.isclose(row_before[TARGET], row_after[TARGET]))

    def test_checkpoint_stops_before_modeling_deliverables(self) -> None:
        forbidden = [
            ROOT_DIR / "outputs" / "tables" / "holdout_model_metrics.csv",
            ROOT_DIR / "outputs" / "tables" / "holdout_predictions.csv",
            ROOT_DIR / "reports" / "final_report.md",
            ROOT_DIR / "presentation" / "final_presentation.pptx",
        ]
        for path in forbidden:
            self.assertFalse(path.exists(), f"Deferred deliverable should not exist at checkpoint: {path}")
        self.assertTrue(all(f not in FEATURES for f in ("next_price", "usdprice", "priceflag", TARGET)))


if __name__ == "__main__":
    unittest.main()
