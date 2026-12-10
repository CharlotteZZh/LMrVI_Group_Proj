"""Check expression normalization and the two change metrics."""

import unittest
import numpy as np
import pandas as pd
from score_heldout import normalize_group, score_vectors


class HeldoutTests(unittest.TestCase):
    def test_scale_invariance(self):
        x = np.array([1.0, 2.0, 0.0, 7.0])
        np.testing.assert_allclose(normalize_group(x), normalize_group(x * 1000))
        np.testing.assert_allclose(np.sum(np.exp2(normalize_group(x)) - 1), 1e6)

    def test_invalid_expression_rejected(self):
        for x in [[0, 0], [-1, 2], [np.nan, 1]]:
            with self.assertRaises(ValueError):
                normalize_group(x)

    def frame(self):
        x = np.linspace(0, 8, 2000)
        change = np.sin(x)
        return pd.DataFrame(
            {
                "method": ["test"] * 2000,
                "sample": ["s"] * 2000,
                "cell_type": ["ct"] * 2000,
                "donor": ["d"] * 2000,
                "baseline": x,
                "observed": x + change,
                "predicted": x + change,
                "predicted_baseline": x,
            }
        )

    def test_perfect_prediction(self):
        r = score_vectors(self.frame()).iloc[0]
        self.assertAlmostEqual(r.level_r, 1)
        self.assertAlmostEqual(r.change_r, 1)
        self.assertAlmostEqual(r.change_rmse, 0)

    def test_native_change_is_not_anchored_change(self):
        x = self.frame()
        x.predicted_baseline = x.predicted
        r = score_vectors(x).iloc[0]
        self.assertTrue(np.isnan(r.change_r))
        self.assertAlmostEqual(r.anchored_change_r, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
