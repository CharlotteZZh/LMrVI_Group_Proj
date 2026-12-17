"""Final LMrVI: lambda = 1 plus temporal smoothness, averaged over 3 seeds, plus the evaluation inputs.

Usage (from the project root folder, with lmrvi-env active; run run_lmrvi_improved.py and
run_lmrvi_ordered.py first):
    python 2_lmrvi/scripts/run_lmrvi_improved_main.py

Follows the earlier final pipeline (training cells of data/main.h5ad only, 25 epochs,
batch 512, admissibility mask from a vanilla MrVI fitted on the same training cells,
predict_heldout() for the 4 test samples), with three changes:
  - lambda = 1 instead of 0.1, and 3 seeds (0-2) whose outputs are averaged;
  - visit order: a smoothness penalty (TEMPORAL = 1) on the shared visit effect b across
    visits, scaled by elapsed days (selected on the synthetic benchmark, run_lmrvi_ordered.py;
    TEMPORAL = 0 reproduces the earlier model without visit order);
  - centered scoring of c (see run_lmrvi_improved.py).

Writes (final, for the evaluation and the report):
  results/tables/lmrvi_split_main.csv          per-cell split, real data (Decision 1 format)
  results/tables/lmrvi_split_synth.csv         the same for the fake data (3-seed average)
  results/tables/lmrvi_split_null.csv          the same for the null data
  results/tables/lmrvi_c0_split_synth.csv      c = 0 ablation, fake data
  results/tables/lmrvi_c0_split_null.csv       c = 0 ablation, null data
  results/tables/lmrvi_test_predictions.csv.gz held-out test profiles (3-seed average)
  results/tables/lmrvi_celltype_summary_main.csv
  results/figures/lmrvi_umap_shares_main.png   on the same UMAP layout as MrVI (umap_main.csv)
  results/figures/lmrvi_celltype_shares_main.png
Fits and per-seed files stay in 2_lmrvi/outputs/improved/ (local only).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
for p in (ROOT, ROOT / "scripts", PROJECT / "1_data_and_mrvi"):
    sys.path.insert(0, str(p))
for name, value in {"JAX_PLATFORMS": "cpu", "NUMBA_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1"}.items():
    os.environ.setdefault(name, value)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lmrvi.data import reference_admissibility_mask  # noqa: E402
from lmrvi.experiments import fit_model  # noqa: E402
from lmrvi.validation import read_main_splits  # noqa: E402
from run_lmrvi_final_predictions import predict_test_targets, read_sample_metadata  # noqa: E402
from run_lmrvi_improved import SEEDS, centered_scores  # noqa: E402

IMPROVED = ROOT / "outputs" / "improved"
OUT = IMPROVED / "main"
TABLES, FIGURES = PROJECT / "results" / "tables", PROJECT / "results" / "figures"
MAIN = PROJECT / "data" / "main.h5ad"
LAMBDA, EPOCHS, BATCH = 1.0, 25, 512
TEMPORAL = 1.0          # temporal smoothness of b across ordered visits
ORDERED = ROOT / "outputs" / "ordered"
MAIN_SEEDS = SEEDS      # 3 seeds, same as the fake data
VARS = ["var_patient", "var_time", "var_specific"]


def average(tables: list[pd.DataFrame], n_adm: pd.Series | None = None) -> pd.DataFrame:
    """Average each cell's raw variances over seeds; shares from the averaged variances."""
    v = sum(t.set_index("cell_id")[VARS] for t in tables) / len(tables)
    total = v.sum(axis=1).replace(0, np.nan)
    out = v.copy()
    for k in ("patient", "time", "specific"):
        out[f"share_{k}"] = v[f"var_{k}"] / total
    if n_adm is not None:
        out["n_admissible"] = n_adm.reindex(out.index).values
    return out.reset_index()


def export_fake_data() -> None:
    for ds in ("synth", "null"):
        mask = pd.read_pickle(IMPROVED / ds / "mrvi_mask.pkl")
        for variant, prefix in (("smooth1", "lmrvi"), ("smooth1_c0", "lmrvi_c0")):
            parts = [pd.read_csv(ORDERED / ds / f"{variant}_seed{s}" / "split_centered.csv", dtype={"cell_id": str})
                     for s in SEEDS]
            average(parts, mask.sum(axis=1)).to_csv(TABLES / f"{prefix}_split_{ds}.csv", index=False)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    export_fake_data()

    train, validation = read_main_splits(MAIN)
    del validation
    ref_run = OUT / "vanilla_reference"
    fit_model(train, ref_run, epochs=EPOCHS, seed=0, batch_size=BATCH, vanilla=True)
    samples = np.sort(train.obs["sample"].astype(str).unique())
    mask_x = reference_admissibility_mask(ref_run / f"epoch_{EPOCHS:03d}" / "model", train, samples,
                                          OUT / "vanilla_main_admissibility.nc", batch_size=1024)
    mask = pd.DataFrame(mask_x.transpose("cell_name", "sample").values.astype(bool),
                        index=mask_x["cell_name"].values.astype(str), columns=mask_x["sample"].values.astype(str))
    metadata = read_sample_metadata(MAIN)

    splits, preds = [], []
    for seed in MAIN_SEEDS:
        run_dir = OUT / f"lambda1_smooth{TEMPORAL:g}_seed{seed}"
        split_path, pred_path = run_dir / "split_centered.csv", run_dir / "test_predictions.csv.gz"
        if not (split_path.is_file() and pred_path.is_file()):
            model = fit_model(train, run_dir, epochs=EPOCHS, seed=seed, batch_size=BATCH,
                              specific_penalty=LAMBDA, baseline_day="D-1", temporal_penalty=TEMPORAL)
            if not split_path.is_file():
                centered_scores(model, mask).to_csv(split_path, index=False)
            if not pred_path.is_file():
                table, _, _ = predict_test_targets(model, metadata)
                table.to_csv(pred_path, index=False)
            del model
        splits.append(pd.read_csv(split_path, dtype={"cell_id": str}))
        preds.append(pd.read_csv(pred_path))
        print(f"done: main seed {seed}", flush=True)

    # Split table (Decision 1 format) and cell-type summary
    split = average(splits, mask.sum(axis=1))
    split.to_csv(TABLES / "lmrvi_split_main.csv", index=False)

    # Predictions: average expected expression over seeds, then recompute the change
    keys = ["sample", "cell_type", "gene"]
    first = preds[0].set_index(keys)
    for col in ("predicted_expression", "predicted_baseline"):
        first[col] = sum(p.set_index(keys)[col] for p in preds) / len(preds)
    first["predicted_change"] = first["predicted_expression"] - first["predicted_baseline"]
    first.reset_index().to_csv(TABLES / "lmrvi_test_predictions.csv.gz", index=False)

    # Maps on MrVI's UMAP layout, so the two methods can be compared panel by panel
    import mrvi_analysis as ma
    import matplotlib.pyplot as plt
    xy_all = pd.read_csv(TABLES / "umap_main.csv", index_col=0)
    s = split.set_index("cell_id").loc[xy_all.index.intersection(split["cell_id"])]
    xy = xy_all.loc[s.index].to_numpy()
    cell_type = train.obs["cell_type"].astype(str).reindex(s.index)
    ok = s["share_time"].notna().to_numpy()
    summary = s[ok].assign(cell_type=cell_type[ok].values).groupby("cell_type").agg(
        n_cells=("share_time", "size"), share_patient=("share_patient", "mean"),
        share_time=("share_time", "mean"), share_specific=("share_specific", "mean"),
        median_var_patient=("var_patient", "median"), median_var_time=("var_time", "median"),
        median_var_specific=("var_specific", "median"),
    ).sort_values("share_time", ascending=False)
    summary.round(4).to_csv(TABLES / "lmrvi_celltype_summary_main.csv")
    with plt.rc_context(ma.MAPS_STYLE):
        ma.plot_umaps(xy, s, cell_type, ok, "main", FIGURES / "lmrvi_umap_shares_main.png",
                      title="LMrVI learned split on main.h5ad (λ = 1, temporal smoothness 1, 3 seeds; each panel has its own colour scale)")
        ma.plot_celltypes(summary, FIGURES / "lmrvi_celltype_shares_main.png",
                          title=f"Mean LMrVI shares by cell type (types with ≥{ma.MIN_CELLS_TYPE} cells; sorted by time share)")
    print("mean shares:", s[["share_patient", "share_time", "share_specific"]].mean().round(3).to_dict())
    print(summary[summary["n_cells"] >= ma.MIN_CELLS_TYPE].round(3).to_string())


if __name__ == "__main__":
    main()
