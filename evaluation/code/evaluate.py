"""Pseudobulk baselines and MrVI evaluation for Aim 3."""

from pathlib import Path
import argparse
import json
import hashlib
import sys
import warnings
import numpy as np
import pandas as pd
import h5py
from scipy import sparse, linalg, optimize, stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COMPONENTS = ["patient", "time", "specific"]
MIN_CELLS = 10
SEED = 4480


def decode(a):
    a = np.asarray(a)
    return a.astype(str) if a.dtype.kind in "OSU" else a


def read_h5ad(path, counts=True):
    with h5py.File(path, "r") as handle:
        obs = {}
        for column, dataset in handle["obs"].items():
            if column == "_index":
                continue
            if isinstance(dataset, h5py.Group):
                categories = decode(dataset["categories"][:])
                codes = dataset["codes"][:]
                obs[column] = np.array([categories[i] if i >= 0 else "" for i in codes])
            else:
                obs[column] = decode(dataset[:])
        obs = pd.DataFrame(obs, index=decode(handle["obs/_index"][:]))
        obs.index.name = "cell_id"
        gene_ids = decode(handle["var/_index"][:])
        gene_names = decode(handle["var/name"][:])
        X = None
        if counts:
            counts_group = (
                handle["layers/counts"] if "layers/counts" in handle else handle["X"]
            )
            X = sparse.csr_matrix(
                (
                    counts_group["data"][:],
                    counts_group["indices"][:],
                    counts_group["indptr"][:],
                ),
                shape=tuple(counts_group.attrs["shape"]),
            )
        return obs, X, pd.DataFrame({"gene_id": gene_ids, "gene": gene_names})


def validate_split(df, ids=None):
    required_columns = ["cell_id"] + ["var_" + c for c in COMPONENTS]
    if not set(required_columns) <= set(df):
        raise ValueError(
            "Missing split columns: " + str(set(required_columns) - set(df))
        )
    if df.cell_id.duplicated().any():
        raise ValueError("Duplicate cell IDs")
    if ids is not None and set(df.cell_id) != set(ids):
        raise ValueError("Cell ID coverage mismatch")
    raw_scores = df[["var_" + c for c in COMPONENTS]].to_numpy(float)
    if np.any(np.isfinite(raw_scores) & (raw_scores < -1e-8)):
        raise ValueError("Negative raw component score")
    return df.set_index("cell_id")


def auc(y, s, w=None):
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    if w[y].sum() == 0 or w[~y].sum() == 0:
        return np.nan
    order = np.argsort(s, kind="stable")
    y = y[order]
    s = s[order]
    w = w[order]
    _, score_starts = np.unique(s, return_index=True)
    positive_weight = np.add.reduceat(w * y, score_starts)
    negative_weight = np.add.reduceat(w * (~y), score_starts)
    return float(
        np.sum(
            positive_weight
            * (np.cumsum(negative_weight) - negative_weight + negative_weight / 2)
        )
        / (positive_weight.sum() * negative_weight.sum())
    )


def benchmark(split, null, obs, nullobs, method, n_boot=300):
    split_scores = validate_split(split, obs.index).reindex(obs.index)
    null_scores = validate_split(null, nullobs.index).reindex(nullobs.index)
    rng = np.random.default_rng(SEED)
    donors = np.unique(obs.donor)
    donor_codes = pd.Categorical(obs.donor, categories=donors).codes
    bootstrap_weights = [
        np.bincount(rng.integers(0, len(donors), len(donors)), minlength=len(donors))[
            donor_codes
        ]
        for _ in range(n_boot)
    ]
    rows = []
    for component in COMPONENTS:
        scores = split_scores["var_" + component].to_numpy()
        null_values = null_scores["var_" + component].to_numpy()
        valid = np.isfinite(scores)
        positive = (obs.planted == component).to_numpy()
        untouched = (obs.planted == "none").to_numpy()
        if not np.isfinite(null_values).any():
            raise ValueError("No null scores")
        threshold = float(
            np.quantile(null_values[np.isfinite(null_values)], 0.95, method="linear")
        )
        bootstrap_aurocs = np.array(
            [
                auc(positive[valid], scores[valid], sample_weights[valid])
                for sample_weights in bootstrap_weights
            ]
        )
        bootstrap_aurocs = bootstrap_aurocs[np.isfinite(bootstrap_aurocs)]
        rows.append(
            dict(
                method=method,
                component=component,
                auroc=auc(positive[valid], scores[valid]),
                auroc_ci_low=(
                    np.quantile(bootstrap_aurocs, 0.025)
                    if len(bootstrap_aurocs)
                    else np.nan
                ),
                auroc_ci_high=(
                    np.quantile(bootstrap_aurocs, 0.975)
                    if len(bootstrap_aurocs)
                    else np.nan
                ),
                fpr_untouched=float(np.mean(scores[valid & untouched] > threshold)),
                null_threshold95=threshold,
                null_exceedance=float(
                    np.mean(null_values[np.isfinite(null_values)] > threshold)
                ),
                n_positive=int(np.sum(valid & positive)),
                n_negative=int(np.sum(valid & ~positive)),
                n_untouched=int(np.sum(valid & untouched)),
                n_scored=int(valid.sum()),
                n_total=len(obs),
                coverage=float(valid.mean()),
            )
        )
    return pd.DataFrame(rows)


def pseudobulk(obs, X, normalization="cell_mean"):
    metadata = []
    expression = []
    for (sample, cell_type), cell_indices in obs.groupby(
        ["sample", "cell_type"], sort=True
    ).indices.items():
        if len(cell_indices) < MIN_CELLS:
            continue
        cells = obs.iloc[cell_indices]
        assert (
            cells.donor.nunique() == cells.day.nunique() == cells.split.nunique() == 1
        )
        counts = np.asarray(X[cell_indices].sum(axis=0)).ravel().astype(float)
        if counts.sum() == 0:
            continue
        if normalization == "cell_mean":
            group_counts = X[cell_indices].astype(np.float64)
            totals = np.asarray(group_counts.sum(axis=1)).ravel()
            if np.any(totals <= 0):
                raise ValueError("A cell has zero counts on the modeled gene panel")
            profile = np.asarray(
                group_counts.multiply(1 / totals[:, None]).mean(axis=0)
            ).ravel()
        elif normalization == "pooled_counts":
            profile = counts / counts.sum()
        else:
            raise ValueError("Unknown expression normalization")
        expression.append(np.log2(1 + 1e6 * profile))
        metadata.append(
            dict(
                sample=sample,
                cell_type=cell_type,
                donor=cells.donor.iloc[0],
                day=cells.day.iloc[0],
                day_num=float(cells.day_num.iloc[0]),
                split=cells.split.iloc[0],
                n_cells=len(cell_indices),
                library_hvg=float(counts.sum()),
            )
        )
    return pd.DataFrame(metadata), np.asarray(expression)


def fit_ri(Y, days, donors):
    """Gene-wise Gaussian REML random-intercept model using exact error contrasts.
    day fixed, donor random. Includes tau^2=0 boundary; no donor-by-day random term.
    """
    dl = sorted(
        np.unique(days), key=lambda x: float(str(x).replace("D", "").replace("V", ""))
    )
    donors = np.asarray(donors)
    du = np.unique(donors)
    days = np.asarray(days)
    F = (days[:, None] == np.array(dl)[None, :]).astype(float)
    Z = (donors[:, None] == du[None, :]).astype(float)
    n, p = F.shape
    m = n - p
    if m < 3 or len(du) < 3:
        raise ValueError("Insufficient pseudobulks for REML")
    Q = linalg.qr(F, mode="full")[0][:, p:]
    eig, U = linalg.eigh(Q.T @ Z @ Z.T @ Q)
    eig = np.maximum(eig, 0)
    W = (U.T @ Q.T @ Y) ** 2

    def objective(logr, residual_squares):
        variance_ratio = np.exp(logr)
        den = 1 + variance_ratio * eig
        residual_variance = np.sum(residual_squares / den) / m
        return 0.5 * (m * np.log(max(residual_variance, 1e-20)) + np.log(den).sum())

    ratios = np.zeros(Y.shape[1])
    sigma = np.zeros_like(ratios)
    at_upper_bound = np.zeros_like(ratios, dtype=bool)
    for gene_index in range(Y.shape[1]):
        residual_squares = W[:, gene_index]
        if residual_squares.sum() < 1e-16:
            continue
        optimum = optimize.minimize_scalar(
            objective,
            args=(residual_squares,),
            bounds=(-16, 16),
            method="bounded",
            options={"xatol": 1e-5},
        )
        boundary_objective = 0.5 * m * np.log(max(residual_squares.sum() / m, 1e-20))
        if optimum.fun < boundary_objective - 1e-8:
            ratios[gene_index] = np.exp(optimum.x)
            at_upper_bound[gene_index] = optimum.x > 15.9
        sigma[gene_index] = (
            np.sum(residual_squares / (1 + ratios[gene_index] * eig)) / m
        )
    beta = np.empty((p, Y.shape[1]))
    random = np.empty((len(du), Y.shape[1]))
    ses = np.empty_like(beta)
    K = Z @ Z.T
    I = np.eye(n)
    for gene_index, variance_ratio in enumerate(ratios):
        # Z.T @ Z is diagonal, so use the Woodbury inverse.
        Vi = I - (Z * (variance_ratio / (1 + variance_ratio * Z.sum(axis=0)))) @ Z.T
        cov = np.linalg.inv(F.T @ Vi @ F)
        beta[:, gene_index] = cov @ (F.T @ Vi @ Y[:, gene_index])
        random[:, gene_index] = (
            variance_ratio * Z.T @ Vi @ (Y[:, gene_index] - F @ beta[:, gene_index])
        )
        ses[:, gene_index] = np.sqrt(np.maximum(sigma[gene_index] * np.diag(cov), 0))
    tau = ratios * sigma
    vt = np.var(F @ beta, axis=0, ddof=0)
    totals = np.array([tau.sum(), vt.sum(), sigma.sum()])
    return dict(
        days=dl,
        donors=du,
        beta=beta,
        random=random,
        sigma=sigma,
        tau=tau,
        ratios=ratios,
        scores=totals,
        shares=totals / totals.sum(),
        n=n,
        n_donors=len(du),
        n_boundary=int(at_upper_bound.sum()),
        F=F,
        Z=Z,
    )


def predict(fit, day, donor):
    if day not in fit["days"] or donor not in fit["donors"]:
        return None
    return (
        fit["beta"][fit["days"].index(day)]
        + fit["random"][list(fit["donors"]).index(donor)]
    )


def pearson(x, y):
    if (
        len(x) < 3
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or np.std(x) < 1e-12
        or np.std(y) < 1e-12
    ):
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def prediction_scores(predictions, observed):
    keys = ["sample", "cell_type", "gene_id"]
    if predictions.duplicated(keys).any() or observed.duplicated(keys).any():
        raise ValueError("Duplicate prediction keys")
    merged = observed.merge(predictions, on=keys, how="left", validate="one_to_one")
    rows = []
    for (sample, ct), group in merged.groupby(["sample", "cell_type"]):
        valid = (
            np.isfinite(group.predicted)
            & np.isfinite(group.observed)
            & np.isfinite(group.baseline)
        )
        if not valid.all():
            raise ValueError(f"Incomplete/nonfinite predictions for {sample}/{ct}")
        scored = group.loc[valid]
        rows.append(
            dict(
                sample=sample,
                donor=scored.donor.iloc[0],
                cell_type=ct,
                n_genes=len(scored),
                level_r=pearson(scored.predicted, scored.observed),
                change_r=pearson(
                    scored.predicted - scored.baseline,
                    scored.observed - scored.baseline,
                ),
                level_rmse=float(
                    np.sqrt(np.mean((scored.predicted - scored.observed) ** 2))
                ),
                change_rmse=float(
                    np.sqrt(
                        np.mean(
                            (
                                (scored.predicted - scored.baseline)
                                - (scored.observed - scored.baseline)
                            )
                            ** 2
                        )
                    )
                ),
            )
        )
    return pd.DataFrame(rows)


def main(data, out, results=None, normalization="cell_mean"):
    data = Path(data)
    out = Path(out)
    results = Path(results) if results is not None else data
    for sub in ["tables", "figures", "report"]:
        (out / sub).mkdir(parents=True, exist_ok=True)
    obs = {}
    bulk = {}
    genes = None
    audit = []
    for name in ["main", "synth", "null", "synth_half"]:
        o, X, g = read_h5ad(data / (name + ".h5ad"))
        obs[name] = o
        if genes is None:
            genes = g
        else:
            assert genes.equals(g)
        meta, Y = pseudobulk(o, X, normalization=normalization)
        bulk[name] = (meta, Y)
        meta.to_csv(out / "tables" / f"pseudobulk_metadata_{name}.csv", index=False)
        np.savez_compressed(
            out / "tables" / f"pseudobulk_{name}.npz",
            expression=Y,
            gene_id=g.gene_id.to_numpy(str),
            gene=g.gene.to_numpy(str),
        )
        audit.append(
            dict(
                dataset=name,
                n_cells=len(o),
                n_genes=X.shape[1],
                n_donors=o.donor.nunique(),
                n_samples=o["sample"].nunique(),
                n_pseudobulks=len(meta),
                split_counts=o.split.value_counts().to_dict(),
                planted=o.planted.value_counts().to_dict() if "planted" in o else {},
            )
        )
        print("Read", name, len(o), "cells", len(meta), "pseudobulks", flush=True)
    genes.to_csv(out / "tables/genes.csv", index=False)
    benchmarks = []
    splits = {}
    for name in ["main", "synth", "null"]:
        df = pd.read_csv(results / f"split_{name}.csv")
        v = validate_split(df, obs[name].index)
        assert np.isfinite(v[["var_" + c for c in COMPONENTS]].to_numpy()).all()
        if set("share_" + c for c in COMPONENTS) <= set(v):
            expected = v[["var_" + c for c in COMPONENTS]].to_numpy()
            expected = expected / expected.sum(axis=1, keepdims=True)
            assert np.allclose(
                expected,
                v[["share_" + c for c in COMPONENTS]],
                atol=1e-6,
                equal_nan=True,
            )
        splits[name] = df
    benchmarks.append(
        benchmark(splits["synth"], splits["null"], obs["synth"], obs["null"], "MrVI")
    )
    a = splits["main"].set_index("cell_id").join(obs["main"][["cell_type", "split"]])
    a.groupby("cell_type")[[f"share_{c}" for c in COMPONENTS]].agg(
        ["mean", "count"]
    ).to_csv(out / "tables/mrvi_real_celltype_summary.csv")
    a[[f"share_{c}" for c in COMPONENTS]].mean().to_csv(
        out / "tables/mrvi_real_overall.csv", header=["mean"]
    )
    fitted = {}
    summary = []
    effects = []
    mixed_splits = {}
    fit_audit = []
    for name in ["main", "synth", "null", "synth_half"]:
        meta, Y = bulk[name]
        scores = {}
        fitted[name] = {}
        for ct, idx0 in meta.groupby("cell_type").groups.items():
            ix = np.array(list(idx0))
            ix = ix[meta.iloc[ix].split.to_numpy() == "train"]
            m = meta.iloc[ix]
            if len(m) < 10 or m.donor.nunique() < 3 or m.day.nunique() < 2:
                continue
            fit = fit_ri(Y[ix], m.day.to_numpy(), m.donor.to_numpy())
            fitted[name][ct] = fit
            scores[ct] = fit["scores"]
            fit_audit.append(
                dict(
                    dataset=name,
                    cell_type=ct,
                    n_train_pseudobulks=len(m),
                    n_val_used=int((m.split == "val").sum()),
                    n_test_used=int((m.split == "test").sum()),
                    n_upper_boundary_genes=fit["n_boundary"],
                )
            )
            row = dict(
                dataset=name,
                cell_type=ct,
                n_train_pseudobulks=len(m),
                n_donors=fit["n_donors"],
                n_genes=Y.shape[1],
            )
            row.update({f"var_{c}": fit["scores"][j] for j, c in enumerate(COMPONENTS)})
            row.update(
                {f"share_{c}": fit["shares"][j] for j, c in enumerate(COMPONENTS)}
            )
            row["donor_icc"] = float(
                fit["tau"].sum() / (fit["tau"].sum() + fit["sigma"].sum())
            )
            summary.append(row)
            if name == "main":
                for j, day in enumerate(fit["days"]):
                    diff = fit["beta"][j] - fit["beta"][0]
                    for k, gene in genes.iterrows():
                        effects.append(
                            dict(
                                cell_type=ct,
                                day=day,
                                gene_id=gene.gene_id,
                                gene=gene.gene,
                                log2_effect_vs_baseline=float(diff[k]),
                                donor_variance=float(fit["tau"][k]),
                                residual_variance=float(fit["sigma"][k]),
                            )
                        )
            print("Fit", name, ct, "n=", len(m), flush=True)
        o = obs[name]
        df = pd.DataFrame({"cell_id": o.index})
        for j, c in enumerate(COMPONENTS):
            df["var_" + c] = [scores.get(ct, [np.nan] * 3)[j] for ct in o.cell_type]
        raw = df[[f"var_{c}" for c in COMPONENTS]].to_numpy()
        tot = raw.sum(axis=1)
        for j, c in enumerate(COMPONENTS):
            df["share_" + c] = raw[:, j] / tot
        df.to_csv(out / "tables" / f"mixed_split_{name}.csv", index=False)
        mixed_splits[name] = df
    pd.DataFrame(summary).to_csv(out / "tables/mixed_variance_summary.csv", index=False)
    pd.DataFrame(effects).to_csv(out / "tables/mixed_day_effects_main.csv", index=False)
    pd.DataFrame(fit_audit).to_csv(out / "tables/fit_leakage_audit.csv", index=False)
    benchmarks.append(
        benchmark(
            mixed_splits["synth"],
            mixed_splits["null"],
            obs["synth"],
            obs["null"],
            "Pseudobulk LMM",
        )
    )
    # Score both methods on the same supported cell types.
    covered = mixed_splits["synth"].set_index("cell_id").var_patient.notna()
    coverednull = mixed_splits["null"].set_index("cell_id").var_patient.notna()
    common = []
    for label, s, n in [
        ("MrVI", splits["synth"], splits["null"]),
        ("Pseudobulk LMM", mixed_splits["synth"], mixed_splits["null"]),
    ]:
        co = obs["synth"].loc[covered]
        no = obs["null"].loc[coverednull]
        common.append(
            benchmark(
                s[s.cell_id.isin(co.index)], n[n.cell_id.isin(no.index)], co, no, label
            )
        )
    pd.concat(common).to_csv(out / "tables/benchmark_common_coverage.csv", index=False)
    pd.concat(benchmarks).to_csv(out / "tables/benchmark_available.csv", index=False)
    # Half-strength LMM sensitivity only (no half-strength MrVI output supplied).
    benchmark(
        mixed_splits["synth_half"],
        mixed_splits["null"],
        obs["synth_half"],
        obs["null"],
        "Pseudobulk LMM half strength",
    ).to_csv(out / "tables/benchmark_half_strength.csv", index=False)
    # All fits above use training samples only.
    meta, Y = bulk["main"]
    predrows = []
    observations = []
    coverage = []
    for ix, row in meta[meta.split == "test"].iterrows():
        ct = row.cell_type
        tr = meta[(meta.split == "train") & (meta.cell_type == ct)]
        baseline_ix = tr.index[(tr.donor == row.donor) & (tr.day == "D-1")]
        donor_tr = tr[tr.donor == row.donor]
        day_tr = tr[tr.day == row.day]
        ready = bool(
            len(baseline_ix) and len(donor_tr) and len(day_tr) and ct in fitted["main"]
        )
        coverage.append(
            dict(
                sample=row["sample"],
                donor=row.donor,
                cell_type=ct,
                n_test_cells=row.n_cells,
                eligible_common=ready,
                has_baseline=bool(len(baseline_ix)),
                has_nearest=bool(len(donor_tr)),
                has_day_mean=bool(len(day_tr)),
                has_lmm=ct in fitted["main"],
            )
        )
        if not ready:
            continue
        baseline = Y[baseline_ix[0]]
        nearest = (
            donor_tr.assign(distance=abs(donor_tr.day_num - row.day_num))
            .sort_values(["distance", "day_num"])
            .iloc[0]
        )
        preds = {
            "Nearest visit": Y[nearest.name],
            "Same-day mean": Y[day_tr.index].mean(axis=0),
            "Pseudobulk LMM": predict(fitted["main"][ct], row.day, row.donor),
        }
        assert nearest.split == "train" and (day_tr.split == "train").all()
        for k, g in genes.iterrows():
            observations.append(
                dict(
                    sample=row["sample"],
                    donor=row.donor,
                    cell_type=ct,
                    gene_id=g.gene_id,
                    observed=Y[ix, k],
                    baseline=baseline[k],
                )
            )
        for method, p in preds.items():
            if p is None:
                raise ValueError("Unseen day/donor in prediction")
            for k, g in genes.iterrows():
                predrows.append(
                    dict(
                        method=method,
                        sample=row["sample"],
                        cell_type=ct,
                        gene_id=g.gene_id,
                        predicted=p[k],
                    )
                )
    observed = pd.DataFrame(observations)
    pred = pd.DataFrame(predrows)
    observed.to_csv(
        out / "tables/heldout_observed.csv.gz", index=False, compression="gzip"
    )
    pred.to_csv(
        out / "tables/heldout_predictions_baselines.csv.gz",
        index=False,
        compression="gzip",
    )
    pd.DataFrame(coverage).to_csv(out / "tables/heldout_coverage.csv", index=False)
    results = []
    for method, p in pred.groupby("method"):
        scores = prediction_scores(p.drop(columns="method"), observed)
        scores.insert(0, "method", method)
        results.append(scores)
    results = pd.concat(results)
    results.to_csv(out / "tables/heldout_scores_by_sample_celltype.csv", index=False)
    # Report each test donor separately.
    results.groupby(["method", "sample", "donor"])[
        ["level_r", "change_r", "level_rmse"]
    ].median().reset_index().to_csv(
        out / "tables/heldout_scores_by_donor.csv", index=False
    )
    (out / "tables/data_audit.json").write_text(json.dumps(audit, indent=2))
    (out / "tables/expression_convention.json").write_text(
        json.dumps(
            {
                "normalization": normalization,
                "transform": (
                    "log2(1 + 1e6 * mean_i(counts_i / panel_total_i))"
                    if normalization == "cell_mean"
                    else "log2(1 + 1e6 * pooled_counts / pooled_total)"
                ),
                "gene_panel": "supplied 2000 HVGs",
                "minimum_cells": MIN_CELLS,
                "reason": "Match the mean normalized expected counts in the updated LMrVI prediction code.",
            },
            indent=2,
        )
    )
    manifest = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in data.iterdir()
        if p.is_file()
    }
    (out / "tables/input_sha256.json").write_text(json.dumps(manifest, indent=2))
    import importlib.metadata

    versions = {
        x: importlib.metadata.version(x)
        for x in ["numpy", "pandas", "scipy", "h5py", "matplotlib", "statsmodels"]
    }
    (out / "tables/software_versions.json").write_text(
        json.dumps({"python": sys.version, "packages": versions}, indent=2)
    )
    make_figures(out)
    print("DONE", out, flush=True)


def make_figures(out):
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.bbox": "tight",
        }
    )
    b = pd.read_csv(out / "tables/benchmark_common_coverage.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    colors = ["#286090", "#d38b35"]
    for j, (method, g) in enumerate(b.groupby("method", sort=False)):
        g = g.set_index("component").loc[COMPONENTS]
        x = np.arange(3) + (j - 0.5) * 0.32
        axs[0].bar(x, g.auroc, 0.3, label=method, color=colors[j])
        axs[1].bar(x, g.fpr_untouched, 0.3, color=colors[j])
    for ax in axs:
        ax.set_xticks(np.arange(3), ["Patient", "Time", "Specific"])
        ax.set_ylim(0, 1)
    axs[0].axhline(0.5, color="gray", ls=":", lw=1)
    axs[0].set_ylabel("AUROC")
    axs[1].set_ylabel("FPR in untouched cells")
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Semi-synthetic benchmark | common cell coverage")
    fig.tight_layout()
    fig.savefig(out / "figures/benchmark.png")
    plt.close(fig)
    d = pd.read_csv(out / "tables/heldout_scores_by_donor.csv")
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    methods = list(d.method.unique())
    for ax, metric, title in zip(
        axs, ["level_r", "change_r"], ["Expression level", "Change from D-1"]
    ):
        for j, method in enumerate(methods):
            g = d[d.method == method]
            ax.scatter(j + np.linspace(-0.1, 0.1, len(g)), g[metric], s=35)
        ax.set_xticks(range(len(methods)), methods, rotation=18, ha="right")
        ax.set_ylim(-1, 1)
        ax.axhline(0, color="gray", lw=0.6)
        ax.set_ylabel("Median Pearson r across cell types")
        ax.set_title(title)
    fig.suptitle("Held-out prediction | each dot is one test donor")
    fig.tight_layout()
    fig.savefig(out / "figures/heldout.png")
    plt.close(fig)
    v = pd.read_csv(out / "tables/mixed_variance_summary.csv")
    v = v[v.dataset == "main"].sort_values("share_time")
    fig, ax = plt.subplots(figsize=(9, 6))
    left = np.zeros(len(v))
    for c, color in zip(COMPONENTS, ["#286090", "#d38b35", "#759567"]):
        ax.barh(v.cell_type, v["share_" + c], left=left, label=c, color=color)
        left += v["share_" + c]
    ax.set_xlabel("Fraction of summed gene-wise variance")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax.set_title(
        (
            "Training-only pseudobulk mixed model\nSpecific = residual proxy, not an "
            "identified interaction"
        )
    )
    fig.tight_layout()
    fig.savefig(out / "figures/mixed_real_shares.png")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default=str(Path(__file__).resolve().parents[1]))
    p.add_argument(
        "--results", help="Directory containing the supplied MrVI split tables"
    )
    p.add_argument(
        "--normalization", choices=["cell_mean", "pooled_counts"], default="cell_mean"
    )
    a = p.parse_args()
    main(a.data, a.out, results=a.results, normalization=a.normalization)
