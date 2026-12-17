"""Try two fixes for LMrVI's weak patient / specific recovery on the fake data.

Usage (from the project folder, with lmrvi-env active):
    python LMrVI_code/scripts/run_lmrvi_improved.py

Fix 1  lambda = 1 instead of 0.1 (same 25 epochs, batch 512 as the earlier final runs).
Fix 2  "centered" scoring of c, no retraining. For each cell, c's counterfactuals
       over the admissible samples are split, like a two-way ANOVA, into
         c = intercept + donor part + day part + interaction.
       The donor part is moved to the patient score and the day part to the time
       score; only the interaction counts as patient-specific change:
         var_patient  = Var(a + c_donor)
         var_time     = Var(b + c_day)
         var_specific = Var(c_interaction)
       (variance across admissible samples, ddof=0, summed over latent dims, as in
       decompose() in lmrvi/analysis.py).

Every model, including vanilla MrVI, uses the same admissibility mask (from our
vanilla MrVI models in results/models/) and score_recovery() in lmrvi/recovery.py, so all rows
of the output table are directly comparable. Seeds 0-2, scored one by one and as an
ensemble (each cell's variances averaged over the 3 seeds).

Writes LMrVI_code/outputs/improved/ (fits, split tables, metrics.csv).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # LMrVI_code/
PROJECT = ROOT.parent                                # 4480FinalProj/
sys.path.insert(0, str(ROOT))
for name, value in {"JAX_PLATFORMS": "cpu", "NUMBA_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1"}.items():
    os.environ.setdefault(name, value)

import anndata as ad  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lmrvi.data import prepare_training_data  # noqa: E402
from lmrvi.experiments import fit_model  # noqa: E402
from lmrvi.recovery import score_recovery  # noqa: E402

OUT = ROOT / "outputs" / "improved"
EPOCHS, BATCH = 25, 512
SEEDS = (0, 1, 2)
RUNS = [("full", 0.1, False), ("full", 1.0, False), ("c_zero", 1.0, True)]


def mrvi_mask(dataset: str):
    """Admissibility mask from our vanilla MrVI fit (cached as a pickle)."""
    path = OUT / dataset / "mrvi_mask.pkl"
    if path.is_file():
        return pd.read_pickle(path)
    from scvi.external import MRVI
    adata = ad.read_h5ad(PROJECT / "data" / f"{dataset}.h5ad")
    MRVI.setup_anndata(adata, layer="counts", sample_key="sample", batch_key="pool")
    model = MRVI.load(str(PROJECT / "results" / "models" / dataset), adata=adata)
    res = model.get_outlier_cell_sample_pairs(adata)
    mask = pd.DataFrame(res["is_admissible"].values.astype(bool), index=res["cell_name"].values.astype(str),
                        columns=np.asarray(res["sample"].values).astype(str))
    path.parent.mkdir(parents=True, exist_ok=True)
    mask.to_pickle(path)
    return mask


def centered_scores(model, mask: pd.DataFrame, batch_size: int = 128) -> pd.DataFrame:
    """Fix 2: move c's donor and day main effects into the patient and time scores."""
    samples = pd.Index(np.asarray(model.sample_order).astype(str))
    donors, days = np.asarray(model.sample_donor_codes_), np.asarray(model.sample_day_codes_)
    cells = pd.Index(model.adata.obs_names.astype(str))
    m = mask.loc[cells, samples].to_numpy(bool)
    u_all = np.asarray(model.get_latent_representation(batch_size=batch_size, use_mean=True, give_z=False))
    n_s = len(samples)
    out = np.full((len(cells), 3), np.nan)
    for start in range(0, len(cells), batch_size):
        u = u_all[start:start + batch_size]
        k = len(u)
        comp = model.get_components(np.repeat(u, n_s, axis=0), np.tile(donors, k), np.tile(days, k),
                                    sample_codes=np.tile(np.arange(n_s), k), include_specific=True)
        A, B, C = (np.asarray(comp[x], dtype=np.float64).reshape(k, n_s, -1) for x in ("a", "b", "c"))
        for i in range(k):
            keep = m[start + i]
            if keep.sum() < 2:
                continue
            d, t = donors[keep], days[keep]
            Xd = (d[:, None] == np.unique(d)[None, 1:]).astype(float)   # reference-coded dummies
            Xt = (t[:, None] == np.unique(t)[None, 1:]).astype(float)
            X = np.hstack([np.ones((keep.sum(), 1)), Xd, Xt])
            c = C[i, keep]
            beta = np.linalg.lstsq(X, c, rcond=None)[0]
            nd = Xd.shape[1]
            c_donor = Xd @ beta[1:1 + nd]
            c_day = Xt @ beta[1 + nd:]
            c_int = c - X @ beta
            out[start + i] = [(A[i, keep] + c_donor).var(0).sum(), (B[i, keep] + c_day).var(0).sum(),
                              c_int.var(0).sum()]
    return pd.DataFrame({"cell_id": cells, "var_patient": out[:, 0], "var_time": out[:, 1],
                         "var_specific": out[:, 2]})


def main() -> None:
    truth = ad.read_h5ad(PROJECT / "data" / "synth.h5ad", backed="r")
    rows = []
    # Vanilla MrVI reference: our existing split tables, same mask, same scorer.
    mrvi = {ds: pd.read_csv(PROJECT / "results" / "tables" / f"split_{ds}.csv") for ds in ("synth", "null")}
    rows.append(score_recovery(truth, mrvi["synth"], mrvi["null"]).assign(model="MrVI", scoring="type II", seed=0))

    masks = {ds: mrvi_mask(ds) for ds in ("synth", "null")}
    data = {ds: prepare_training_data(PROJECT / "data" / f"{ds}.h5ad", OUT / ds / "train.h5ad", baseline_day="V1")
            for ds in ("synth", "null")}
    kept = {}  # (name, scoring, dataset) -> list of per-seed tables, for the ensemble
    for seed in SEEDS:
        for variant, lam, no_c in RUNS:
            tables = {"original": {}, "centered": {}}
            for ds in ("synth", "null"):
                run_dir = OUT / ds / f"{variant}_lambda{lam:g}_seed{seed}"
                model = fit_model(data[ds], run_dir, epochs=EPOCHS, seed=seed, batch_size=BATCH,
                                  specific_penalty=lam, baseline_day="V1", disable_specific=no_c)
                for scoring, fn in (("original", lambda: model.decompose(admissibility_mask=masks[ds],
                                                                          mask_label="our vanilla MrVI mask")),
                                    ("centered", lambda: centered_scores(model, masks[ds]))):
                    path = run_dir / f"split_{scoring}.csv"
                    if not path.is_file():
                        fn().to_csv(path, index=False)
                    tables[scoring][ds] = pd.read_csv(path, dtype={"cell_id": str})
                    name_ = "LMrVI c=0" if no_c else f"LMrVI λ={lam:g}"
                    kept.setdefault((name_, scoring, ds), []).append(
                        tables[scoring][ds].set_index("cell_id")[["var_patient", "var_time", "var_specific"]])
                print(f"done: seed {seed} {variant} lambda {lam:g} {ds}", flush=True)
            name = "LMrVI c=0" if no_c else f"LMrVI λ={lam:g}"
            for scoring in ("original", "centered") if not no_c else ("original",):
                rows.append(score_recovery(truth, tables[scoring]["synth"], tables[scoring]["null"])
                            .assign(model=name, scoring=scoring, seed=seed))
    for (name, scoring, ds), parts in kept.items():
        if ds != "synth" or (name == "LMrVI c=0" and scoring == "centered"):
            continue
        avg = {d: (sum(kept[name, scoring, d]) / len(kept[name, scoring, d])).reset_index() for d in ("synth", "null")}
        rows.append(score_recovery(truth, avg["synth"], avg["null"]).assign(model=name, scoring=scoring, seed="avg"))
    metrics = pd.concat(rows, ignore_index=True)
    metrics["seed"] = metrics["seed"].astype(str)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    show = metrics.pivot_table(index=["model", "scoring", "seed"], columns="component",
                               values=["matched_auroc", "untouched_false_positive_rate"])
    print(show.round(3).to_string())


if __name__ == "__main__":
    main()
