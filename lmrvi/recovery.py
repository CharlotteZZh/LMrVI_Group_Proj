"""Score the paired synthetic and null experiments with planted labels."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


COMPONENTS = ("patient", "time", "specific")
TRUTH_LABELS = ("none", *COMPONENTS)
SCORE_COLUMNS = [f"var_{name}" for name in COMPONENTS]


def _align_scores(scores: pd.DataFrame, cells: pd.Index, dataset: str) -> pd.DataFrame:
    required = {"cell_id", *SCORE_COLUMNS}
    if missing := required.difference(scores.columns):
        raise ValueError(f"{dataset} scores lack columns {sorted(missing)}")
    if scores["cell_id"].isna().any():
        raise ValueError(f"{dataset} scores contain missing cell IDs")
    by_cell = scores.set_index("cell_id", verify_integrity=True)
    by_cell.index = by_cell.index.astype(str)
    if not by_cell.index.is_unique or set(by_cell.index) != set(cells):
        raise ValueError(f"{dataset} scores must cover exactly the paired benchmark cell IDs")

    values = by_cell.loc[cells, SCORE_COLUMNS].apply(pd.to_numeric, errors="raise")
    values = values.astype(float)
    if np.isinf(values.to_numpy()).any() or (values < 0).any().any():
        raise ValueError(f"{dataset} component variances must be nonnegative and finite or NaN")
    return values


def score_recovery(
    synthetic_adata,
    synthetic_scores: pd.DataFrame,
    null_scores: pd.DataFrame,
) -> pd.DataFrame:
    """Return one row per component for a pair of decomposition score tables.

    Use the planted synthetic labels as truth and rank by raw variances. Each
    AUROC column compares its labeled group with all other scorable synthetic
    cells, so off-diagonal AUROCs reveal when a score ranks another group highly.
    V1 cells in an effect group are still members of that recovery group even
    if the simulated effect is zero at that visit. The paired null has no
    planted effects; all of its scored cells determine the component's 95th
    percentile. A synthetic cell labeled ``none`` is a false positive if its
    score is strictly above that threshold. Missing scores are excluded and
    counted explicitly rather than replaced with zero.
    """
    if "planted" not in synthetic_adata.obs:
        raise ValueError("The synthetic dataset must have obs['planted'] labels")
    truth = synthetic_adata.obs["planted"]
    if truth.isna().any():
        raise ValueError("Synthetic planted labels must be present for every cell")
    truth = truth.astype(str)
    if unknown := set(truth).difference(TRUTH_LABELS):
        raise ValueError(f"Unknown synthetic planted labels: {sorted(unknown)}")
    cells = pd.Index(synthetic_adata.obs_names.astype(str))
    if not cells.is_unique:
        raise ValueError("Synthetic benchmark cell IDs must be unique")
    truth.index = cells

    synthetic = _align_scores(synthetic_scores, cells, "Synthetic")
    null = _align_scores(null_scores, cells, "Null")
    rows = []
    for component in COMPONENTS:
        column = f"var_{component}"
        scored = synthetic[column].dropna()
        scored_truth = truth.loc[scored.index]
        null_scored = null[column].dropna()
        cutoff = float(null_scored.quantile(0.95)) if len(null_scored) else np.nan
        untouched = scored.loc[scored_truth.eq("none")]
        row = {
            "component": component,
            "null_q95": cutoff,
            "null_median": float(null_scored.median()) if len(null_scored) else np.nan,
            "untouched_false_positive_rate": (
                float(untouched.gt(cutoff).mean()) if len(untouched) and len(null_scored) else np.nan
            ),
            "null_false_positive_rate": (
                float(null_scored.gt(cutoff).mean()) if len(null_scored) else np.nan
            ),
            "n_null_total": len(null),
            "n_null_scored": len(null_scored),
            "n_synth_total": len(synthetic),
            "n_synth_scored": len(scored),
        }
        for label in TRUTH_LABELS:
            positives = scored_truth.eq(label)
            n_positives = int(positives.sum())
            row[f"n_{label}_total"] = int(truth.eq(label).sum())
            row[f"n_{label}_scored"] = n_positives
            if label != "none":
                row[f"auroc_{label}"] = (
                    float(roc_auc_score(positives, scored))
                    if 0 < n_positives < len(scored)
                    else np.nan
                )
        row["matched_auroc"] = row[f"auroc_{component}"]
        rows.append(row)
    return pd.DataFrame(rows)
