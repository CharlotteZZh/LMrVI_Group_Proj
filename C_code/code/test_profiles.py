"""Check the expression averaging convention used for updated predictions."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from complete_c import validate_b
from evaluate import pseudobulk


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.obs = pd.DataFrame(
            {
                "sample": ["sample_1"] * 10,
                "cell_type": ["B"] * 10,
                "donor": ["donor_1"] * 10,
                "day": ["D-1"] * 10,
                "day_num": [-1] * 10,
                "split": ["train"] * 10,
            }
        )
        self.counts = sparse.csr_matrix(np.tile([[9, 1], [1, 0]], (5, 1)))

    def test_each_cell_has_equal_weight(self):
        _, profile = pseudobulk(self.obs, self.counts)
        np.testing.assert_allclose(np.exp2(profile[0]) - 1, [950000, 50000])

    def test_pooled_counts_is_a_separate_convention(self):
        _, profile = pseudobulk(self.obs, self.counts, normalization="pooled_counts")
        np.testing.assert_allclose(
            np.exp2(profile[0]) - 1, 1e6 * np.array([50, 5]) / 55
        )

    def test_zero_panel_library_is_rejected(self):
        counts = self.counts.toarray()
        counts[0] = 0
        with self.assertRaises(ValueError):
            pseudobulk(self.obs, sparse.csr_matrix(counts))

    def test_updated_sample_count_column(self):
        frame = pd.DataFrame(
            {
                "cell_id": ["cell_1"],
                "n_admissible": [36],
                "var_patient": [1],
                "var_time": [2],
                "var_specific": [1],
                "share_patient": [0.25],
                "share_time": [0.5],
                "share_specific": [0.25],
            }
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scores.csv"
            frame.to_csv(path, index=False)
            checked = validate_b(path, ["cell_1"])
        self.assertEqual(checked.loc["cell_1", "n_admissible_samples"], 36)


if __name__ == "__main__":
    unittest.main()
