"""Check missing-score handling and the c = 0 case."""

import tempfile
import unittest
from pathlib import Path
import pandas as pd
import numpy as np
from complete_c import validate_b
from evaluate import auc


class BTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame(
            {
                "cell_id": ["a", "b"],
                "var_patient": [1, np.nan],
                "var_time": [2, np.nan],
                "var_specific": [1, np.nan],
                "share_patient": [0.25, np.nan],
                "share_time": [0.5, np.nan],
                "share_specific": [0.25, np.nan],
                "n_admissible_samples": [36, 1],
            }
        )

    def runframe(self, f):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "b.csv"
            f.to_csv(p, index=False)
            return validate_b(p, ["a", "b"])

    def test_missing_single_sample_is_retained(self):
        v = self.runframe(self.frame())
        self.assertTrue(
            v.loc["b", ["var_patient", "var_time", "var_specific"]].isna().all()
        )

    def test_partial_nan_rejected(self):
        f = self.frame()
        f.loc[1, "var_patient"] = 0
        with self.assertRaises(ValueError):
            self.runframe(f)

    def test_inconsistent_shares_rejected(self):
        f = self.frame()
        f.loc[0, "share_patient"] = 0.5
        with self.assertRaises(ValueError):
            self.runframe(f)

    def test_wrong_id_coverage_rejected(self):
        f = self.frame()
        f.loc[1, "cell_id"] = "other"
        with self.assertRaises(ValueError):
            self.runframe(f)

    def test_czero_structural_metrics(self):
        self.assertEqual(auc([0, 1, 0, 1], [0, 0, 0, 0]), 0.5)
        threshold = np.quantile(np.zeros(4), 0.95)
        self.assertEqual(np.mean(np.zeros(4) > threshold), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
