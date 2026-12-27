import json
import unittest
from pathlib import Path
import pandas as pd
from src.features_and_model import FEATURES, compute_watchlist_metrics, make_preprocessor
from src.source_audit import EXPECTED_COLUMNS

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestGlobalSpikePipeline(unittest.TestCase):
    def test_notebook_cell_parity_and_clean_colab(self):
        kdd = json.loads((REPO_ROOT / "WFP_Global_Food_Price_Spikes_KDD.ipynb").read_text(encoding="utf-8"))
        colab = json.loads((REPO_ROOT / "WFP_Global_Food_Price_Spikes_Colab_Clean.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(len(kdd["cells"]), len(colab["cells"]))
        self.assertEqual(len(kdd["cells"]), 76)
        for mc, cc in zip(kdd["cells"], colab["cells"]):
            self.assertEqual(mc["source"], cc["source"])
            if cc["cell_type"] == "code":
                self.assertEqual(cc["outputs"], [])
                self.assertIsNone(cc["execution_count"])
                self.assertIsNotNone(mc["execution_count"])
                self.assertFalse(any(o.get("output_type") == "error" for o in mc.get("outputs", [])))

    def test_expected_schema_and_figures_present(self):
        self.assertEqual(len(EXPECTED_COLUMNS), 17)
        figs = sorted((REPO_ROOT / "reports" / "figures").glob("*.png"))
        self.assertEqual(len(figs), 8)

    def test_preprocessor_and_watchlist_logic(self):
        df = pd.DataFrame({
            **{c: [1.0, 2.0, None, 4.0] for c in FEATURES if c not in ("target_month", "category", "countryiso3")},
            "target_month": [1, 1, 2, 2],
            "category": ["cereals and tubers", "oil and fats", "pulses and nuts", "cereals and tubers"],
            "countryiso3": ["ETH", "KEN", "TCD", "CAF"],
            "target_date": ["2025-01-15", "2025-01-15", "2025-02-15", "2025-02-15"],
            "P(spike)": [0.9, 0.2, 0.8, 0.1],
            "really_spike": [1, 0, 1, 0],
        })
        mat = make_preprocessor().fit_transform(df[FEATURES])
        self.assertEqual(mat.shape[0], 4)
        top50 = compute_watchlist_metrics(df, 0.50)
        self.assertEqual(top50["precision"], 1.0)
        self.assertEqual(top50["recall"], 1.0)


if __name__ == "__main__":
    unittest.main()
