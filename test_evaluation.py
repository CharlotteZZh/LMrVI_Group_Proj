"""Check the scoring functions and mixed-model solver."""

import unittest
import numpy as np
import pandas as pd
from evaluate import auc, benchmark, prediction_scores, fit_ri


class EvaluationTests(unittest.TestCase):
    def test_auc_ties_and_direction(self):
        self.assertEqual(auc([0, 0, 1, 1], [0, 1, 2, 3]), 1)
        self.assertEqual(auc([0, 0, 1, 1], [3, 2, 1, 0]), 0)
        self.assertEqual(auc([0, 1], [1, 1]), 0.5)
        self.assertAlmostEqual(auc([0, 1, 0, 1], [0, 0, 1, 2], [1, 2, 1, 1]), 0.5)

    def test_threshold_is_null_raw_and_strict(self):
        ids = ["a", "b", "c", "d"]
        obs = pd.DataFrame(
            {
                "planted": ["patient", "time", "specific", "none"],
                "donor": ["d1", "d1", "d2", "d2"],
            },
            index=ids,
        )
        scores = pd.DataFrame(
            {
                "cell_id": ids,
                **{
                    "var_" + c: [10, 2, 3, 0.95]
                    for c in ["patient", "time", "specific"]
                },
            }
        )
        null = pd.DataFrame(
            {
                "cell_id": ids,
                **{"var_" + c: [0, 0, 0, 1] for c in ["patient", "time", "specific"]},
            }
        )
        b = benchmark(scores, null, obs, obs, "test", n_boot=10)
        self.assertTrue(np.allclose(b.null_threshold95, 0.85))
        self.assertTrue((b.fpr_untouched == 1).all())

    def test_prediction_metrics(self):
        obs = pd.DataFrame(
            {
                "sample": ["s"] * 3,
                "cell_type": ["t"] * 3,
                "gene_id": ["a", "b", "c"],
                "donor": ["d"] * 3,
                "observed": [2, 4, 6],
                "baseline": [1, 1, 1],
            }
        )
        p = obs[["sample", "cell_type", "gene_id"]].assign(predicted=[2, 4, 6])
        s = prediction_scores(p, obs).iloc[0]
        self.assertAlmostEqual(s.level_r, 1)
        self.assertAlmostEqual(s.change_r, 1)
        self.assertEqual(s.level_rmse, 0)
        p.predicted = [1, 1, 1]
        s = prediction_scores(p, obs).iloc[0]
        self.assertTrue(np.isnan(s.change_r))
        with self.assertRaises(ValueError):
            prediction_scores(p.iloc[:2], obs)

    def test_reml_against_statsmodels(self):
        import statsmodels.api as sm

        rng = np.random.default_rng(123)
        donors = np.repeat(np.arange(12), 4)
        days = np.tile(np.array(["V1", "V2", "V3", "V4"]), 12)
        F = (days[:, None] == np.unique(days)[None, :]).astype(float)
        y = (
            F @ np.array([1.0, 2.0, -1.0, 0.5])
            + rng.normal(0, 1.3, 12)[donors]
            + rng.normal(0, 0.4, 48)
        )
        fit = fit_ri(y[:, None], days, donors)
        other = sm.MixedLM(y, F, groups=donors).fit(
            reml=True, method="bfgs", disp=False
        )
        np.testing.assert_allclose(fit["beta"][:, 0], other.fe_params, atol=2e-4)
        np.testing.assert_allclose(
            fit["tau"][0], np.asarray(other.cov_re)[0, 0], rtol=1e-3
        )
        np.testing.assert_allclose(fit["sigma"][0], other.scale, rtol=1e-3)
        # Verify an unbalanced design as in the actual data.
        keep = np.ones(len(y), bool)
        keep[[1, 7, 12, 18, 32]] = False
        fit = fit_ri(y[keep, None], days[keep], donors[keep])
        other = sm.MixedLM(y[keep], F[keep], groups=donors[keep]).fit(
            reml=True, method="bfgs", disp=False
        )
        np.testing.assert_allclose(fit["beta"][:, 0], other.fe_params, atol=2e-4)
        np.testing.assert_allclose(
            fit["tau"][0], np.asarray(other.cov_re)[0, 0], rtol=1e-3
        )
        np.testing.assert_allclose(fit["sigma"][0], other.scale, rtol=1e-3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
