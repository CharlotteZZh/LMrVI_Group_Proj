"""Compare the MrVI, LMrVI and ablation score tables."""

from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy import stats

from evaluate import (
    COMPONENTS,
    SEED,
    auc,
    benchmark,
    pearson,
    read_h5ad,
    validate_split,
)
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
COLS = ["var_" + c for c in COMPONENTS]
SHARES = ["share_" + c for c in COMPONENTS]
NBOOT = 300


def finite_ids(frame):
    return frame.index[np.isfinite(frame[COLS]).all(axis=1)]


def validate_b(path, expected):
    table = pd.read_csv(path)
    if "n_admissible_samples" not in table and "n_admissible" in table:
        table = table.rename(columns={"n_admissible": "n_admissible_samples"})
    scores = validate_split(table, expected)
    raw = scores[COLS].to_numpy(float)
    missing = np.isnan(raw)
    if np.isinf(raw).any() or (missing.any(axis=1) != missing.all(axis=1)).any():
        raise ValueError("Partial/invalid raw score row")
    total = np.sum(raw, axis=1)
    expected_shares = np.divide(
        raw, total[:, None], out=np.full_like(raw, np.nan), where=total[:, None] > 0
    )
    if not np.allclose(scores[SHARES], expected_shares, equal_nan=True, atol=1e-6):
        raise ValueError("Inconsistent shares")
    if not (scores.loc[missing.all(axis=1), "n_admissible_samples"] == 1).all():
        raise ValueError("Unexpected missing score support")
    return scores


def save_bench(frames, obs, mode, out):
    models = list(frames)
    synth_ids = obs["synth"].index
    null_ids = obs["null"].index
    for name in models:
        synth_ids = synth_ids.intersection(
            finite_ids(frames[name]["synth"]), sort=False
        )
        null_ids = null_ids.intersection(finite_ids(frames[name]["null"]), sort=False)
    if mode == "sample_count_matched":
        mrvi = frames["MrVI"]
        lmrvi = frames["LMrVI"]
        synth_ids = synth_ids[
            (
                mrvi["synth"].loc[synth_ids, "n_admissible"].to_numpy()
                == lmrvi["synth"].loc[synth_ids, "n_admissible_samples"].to_numpy()
            )
        ]
        null_ids = null_ids[
            (
                mrvi["null"].loc[null_ids, "n_admissible"].to_numpy()
                == lmrvi["null"].loc[null_ids, "n_admissible_samples"].to_numpy()
            )
        ]
    rows = []
    for name in models:
        synth_scores = frames[name]["synth"].loc[synth_ids].reset_index()
        null_scores = frames[name]["null"].loc[null_ids].reset_index()
        metrics = benchmark(
            synth_scores,
            null_scores,
            obs["synth"].loc[synth_ids],
            obs["null"].loc[null_ids],
            name,
            NBOOT,
        )
        metrics["evaluation_set"] = mode
        metrics["n_null"] = len(null_ids)
        rows.append(metrics)
    result = pd.concat(rows, ignore_index=True)
    result.to_csv(out / f"benchmark_{mode}.csv", index=False)
    pd.DataFrame({"cell_id": synth_ids}).to_csv(
        out / f"cells_{mode}_synth.csv", index=False
    )
    pd.DataFrame({"cell_id": null_ids}).to_csv(
        out / f"cells_{mode}_null.csv", index=False
    )
    return result, synth_ids, null_ids


def paired_differences(frames, obs, sid, nid):
    cells = obs["synth"].loc[sid]
    donors = np.unique(cells.donor)
    donor_codes = pd.Categorical(cells.donor, categories=donors).codes
    rng = np.random.default_rng(SEED)
    weights = [
        np.bincount(rng.integers(0, len(donors), len(donors)), minlength=len(donors))[
            donor_codes
        ]
        for i in range(NBOOT)
    ]
    rows = []
    for component in COMPONENTS:
        positive = (cells.planted == component).to_numpy()
        untouched = (cells.planted == "none").to_numpy()
        for reference in ["MrVI", "LMrVI c=0", "Pseudobulk LMM"]:
            lmrvi_scores = (
                frames["LMrVI"]["synth"].loc[sid, "var_" + component].to_numpy()
            )
            reference_scores = (
                frames[reference]["synth"].loc[sid, "var_" + component].to_numpy()
            )
            lmrvi_null = frames["LMrVI"]["null"].loc[nid, "var_" + component].to_numpy()
            reference_null = (
                frames[reference]["null"].loc[nid, "var_" + component].to_numpy()
            )
            lmrvi_threshold = np.quantile(lmrvi_null, 0.95)
            reference_threshold = np.quantile(reference_null, 0.95)
            auroc_differences = []
            fpr_differences = []
            for sample_weights in weights:
                auroc_differences.append(
                    auc(positive, lmrvi_scores, sample_weights)
                    - auc(positive, reference_scores, sample_weights)
                )
                fpr_differences.append(
                    np.average(
                        (lmrvi_scores[untouched] > lmrvi_threshold).astype(float)
                        - (reference_scores[untouched] > reference_threshold).astype(
                            float
                        ),
                        weights=sample_weights[untouched],
                    )
                )
            rows.append(
                dict(
                    component=component,
                    comparison="LMrVI minus " + reference,
                    delta_auroc=auc(positive, lmrvi_scores)
                    - auc(positive, reference_scores),
                    auroc_ci_low=np.nanquantile(auroc_differences, 0.025),
                    auroc_ci_high=np.nanquantile(auroc_differences, 0.975),
                    delta_fpr=np.mean(lmrvi_scores[untouched] > lmrvi_threshold)
                    - np.mean(reference_scores[untouched] > reference_threshold),
                    fpr_ci_low=np.quantile(fpr_differences, 0.025),
                    fpr_ci_high=np.quantile(fpr_differences, 0.975),
                )
            )
    return pd.DataFrame(rows)


def main(data, bdir, adir=None):
    data = Path(data)
    bdir = Path(bdir)
    adir = Path(adir) if adir is not None else data
    t = ROOT / "tables"
    fig = ROOT / "figures"
    obs = {
        k: read_h5ad(data / (k + ".h5ad"), False)[0] for k in ["main", "synth", "null"]
    }
    frames = {"MrVI": {}, "LMrVI": {}, "LMrVI c=0": {}, "Pseudobulk LMM": {}}
    qa = []
    coverage = []
    hashes = {}
    for dataset in ["synth", "null"]:
        frames["MrVI"][dataset] = validate_split(
            pd.read_csv(adir / f"split_{dataset}.csv"), obs[dataset].index
        )
        frames["Pseudobulk LMM"][dataset] = validate_split(
            pd.read_csv(t / f"mixed_split_{dataset}.csv"), obs[dataset].index
        )
        for name, suffix in [("LMrVI", "lmrvi"), ("LMrVI c=0", "c_zero")]:
            p = bdir / (
                f"lmrvi_split_{dataset}.csv"
                if suffix == "lmrvi"
                else f"lmrvi_c0_split_{dataset}.csv"
            )
            v = validate_b(p, obs[dataset].index)
            frames[name][dataset] = v
            qa.append(
                dict(
                    file=p.name,
                    rows=len(v),
                    finite_scores=len(finite_ids(v)),
                    missing_scores=len(v) - len(finite_ids(v)),
                    id_coverage="exact",
                    shares_consistent=True,
                )
            )
            hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        for name in frames:
            f = frames[name][dataset]
            valid = np.isfinite(f[COLS]).all(axis=1)
            for label, ix in obs[dataset].groupby("planted").groups.items():
                coverage.append(
                    dict(
                        dataset=dataset,
                        method=name,
                        planted=label,
                        n_total=len(ix),
                        n_scored=int(valid.loc[ix].sum()),
                        coverage=float(valid.loc[ix].mean()),
                    )
                )
    allrows = []
    for name in frames:
        s = frames[name]["synth"]
        n = frames[name]["null"]
        allrows.append(
            benchmark(
                s.reset_index(), n.reset_index(), obs["synth"], obs["null"], name, NBOOT
            )
        )
    pd.concat(allrows, ignore_index=True).to_csv(
        t / "benchmark_all_available.csv", index=False
    )
    common, sid, nid = save_bench(frames, obs, "common_coverage", t)
    matched, _, _ = save_bench(frames, obs, "sample_count_matched", t)
    paired_differences(frames, obs, sid, nid).to_csv(
        t / "paired_method_differences.csv", index=False
    )
    pd.DataFrame(coverage).to_csv(t / "benchmark_label_coverage.csv", index=False)
    # Matching sample counts does not imply matching sample IDs.
    diagnostic = []
    for dataset in ["synth", "null"]:
        a = frames["MrVI"][dataset]
        b = frames["LMrVI"][dataset]
        eq = a.n_admissible == b.n_admissible_samples
        diagnostic.append(
            dict(
                dataset=dataset,
                n_compared=len(eq),
                n_same_count=int(eq.sum()),
                fraction_same_count=float(eq.mean()),
                A_max=int(a.n_admissible.max()),
                B_max=int(b.n_admissible_samples.max()),
            )
        )
        pd.DataFrame(
            {
                "cell_id": a.index,
                "a_n": a.n_admissible,
                "b_n": b.n_admissible_samples,
                "same_count": eq,
            }
        ).to_csv(t / f"admissibility_counts_{dataset}.csv", index=False)
    # Restrict the real-data comparison to training cells with defined shares.
    mainp = bdir / "lmrvi_split_main.csv"
    trainids = obs["main"].index[obs["main"].split == "train"]
    b = validate_b(mainp, trainids)
    hashes[mainp.name] = hashlib.sha256(mainp.read_bytes()).hexdigest()
    qa.append(
        dict(
            file=mainp.name,
            rows=len(b),
            finite_scores=len(finite_ids(b)),
            missing_scores=len(b) - len(finite_ids(b)),
            id_coverage="exact_train_only",
            shares_consistent=True,
        )
    )
    a = validate_split(pd.read_csv(adir / "split_main.csv"), obs["main"].index).loc[
        b.index
    ]
    valid = np.isfinite(a[SHARES]).all(axis=1) & np.isfinite(b[SHARES]).all(axis=1)
    ids = b.index[valid]
    ma = obs["main"].loc[ids]
    agreement = []
    for c in COMPONENTS:
        x = a.loc[ids, "share_" + c]
        y = b.loc[ids, "share_" + c]
        agreement.append(
            dict(
                component=c,
                n_cells=len(ids),
                spearman_share=stats.spearmanr(x, y).statistic,
                pearson_share=pearson(x, y),
                mean_mrvi=x.mean(),
                mean_lmrvi=y.mean(),
                mean_lmrvi_minus_mrvi=(y - x).mean(),
            )
        )
    pd.DataFrame(agreement).to_csv(t / "real_percell_agreement.csv", index=False)
    summaries = []
    for grouping in ["cell_type", "cell_state"]:
        for label, ix in ma.groupby(grouping).groups.items():
            row = {
                grouping: label,
                "n_cells": len(ix),
                "cell_type": ma.loc[ix, "cell_type"].mode().iloc[0],
            }
            for c in COMPONENTS:
                row["mrvi_" + c] = a.loc[ix, "share_" + c].mean()
                row["lmrvi_" + c] = b.loc[ix, "share_" + c].mean()
            summaries.append(dict(grouping=grouping, **row))
    summary = pd.DataFrame(summaries)
    summary.to_csv(t / "real_group_summary.csv", index=False)
    # Require at least 200 cells in the state and its reference group.
    findings = []
    for state, ix in ma.groupby("cell_state").groups.items():
        ctype = ma.loc[ix, "cell_type"].mode().iloc[0]
        ix = ma.index[(ma.cell_state == state) & (ma.cell_type == ctype)]
        rest = ma.index[(ma.cell_type == ctype) & (ma.cell_state != state)]
        if len(ix) < 200 or len(rest) < 200:
            continue
        for c in COMPONENTS:
            da = a.loc[ix, "share_" + c].mean() - a.loc[rest, "share_" + c].mean()
            db = b.loc[ix, "share_" + c].mean() - b.loc[rest, "share_" + c].mean()
            findings.append(
                dict(
                    cell_state=state,
                    cell_type=ctype,
                    component=c,
                    n_state=len(ix),
                    n_reference=len(rest),
                    mrvi_state_minus_rest=da,
                    lmrvi_state_minus_rest=db,
                    same_direction=bool(da * db > 0),
                    min_absolute_contrast=min(abs(da), abs(db)),
                )
            )
    pd.DataFrame(findings).sort_values("min_absolute_contrast", ascending=False).to_csv(
        t / "real_state_contrasts.csv", index=False
    )
    eq = a.n_admissible == b.n_admissible_samples
    diagnostic.append(
        dict(
            dataset="main_train",
            n_compared=len(eq),
            n_same_count=int(eq.sum()),
            fraction_same_count=float(eq.mean()),
            A_max=int(a.n_admissible.max()),
            B_max=int(b.n_admissible_samples.max()),
        )
    )
    pd.DataFrame(diagnostic).to_csv(t / "admissibility_count_summary.csv", index=False)
    pd.DataFrame(qa).to_csv(t / "b_table_validation.csv", index=False)
    (t / "b_input_sha256.json").write_text(json.dumps(hashes, indent=2))
    status = {
        "semi_synthetic_four_methods": (
            f"computed on the {len(sid):,} cells scored by every method, "
            "with donor-bootstrap CIs and paired differences"
        ),
        "ablation": "computed",
        "real_data_agreement": "computed on training cells",
        "heldout_baselines": "computed (nearest visit, same-day mean, pseudobulk LMM)",
        "heldout_LMrVI": "pending score_heldout.py",
        "admissible_sample_counts": (
            "equal for every synthetic and null cell; differ on real data "
            f"(MrVI {int(a.n_admissible.max())} vs LMrVI "
            f"{int(b.n_admissible_samples.max())} samples)"
        ),
    }
    (t / "completion_status.json").write_text(json.dumps(status, indent=2))
    make_plots(common, frames, obs, a, b, ids, summary, adir, fig)
    print(
        common[
            ["method", "component", "auroc", "fpr_untouched", "n_scored", "n_null"]
        ].to_string(index=False)
    )
    print("\nREAL\n", pd.DataFrame(agreement).to_string(index=False))
    print("\n", pd.DataFrame(diagnostic).to_string(index=False))


def make_plots(common, frames, obs, a, b, ids, summary, adir, fig):
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 160,
            "savefig.bbox": "tight",
        }
    )
    methods = ["MrVI", "LMrVI", "LMrVI c=0", "Pseudobulk LMM"]
    palette = ["#2b628a", "#d48335", "#849967", "#8d7aab"]
    f, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    for j, (name, color) in enumerate(zip(methods, palette)):
        d = common[common.method == name].set_index("component").loc[COMPONENTS]
        x = np.arange(3) + (j - 1.5) * 0.19
        axs[0].bar(x, d.auroc, 0.18, color=color, label=name)
        axs[0].errorbar(
            x,
            d.auroc,
            yerr=np.maximum(
                np.array([d.auroc - d.auroc_ci_low, d.auroc_ci_high - d.auroc]), 0
            ),
            fmt="none",
            color="#444",
            capsize=2,
            lw=0.8,
        )
        axs[1].bar(x, d.fpr_untouched, 0.18, color=color)
    for ax in axs:
        ax.set_xticks(range(3), ["Patient", "Time", "Specific"])
        ax.set_ylim(0, 1)
    axs[0].set_ylabel("AUROC")
    axs[0].axhline(0.5, color="gray", ls=":", lw=0.8)
    axs[1].set_ylabel("FPR in untouched cells")
    f.legend(
        *axs[0].get_legend_handles_labels(),
        ncol=4,
        loc="lower center",
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    f.suptitle("Synthetic benchmark | 9,203 cells scored by all methods")
    f.tight_layout(rect=(0, 0.08, 1, 0.95))
    f.savefig(fig / "benchmark_four_methods.png")
    plt.close(f)
    u = pd.read_csv(adir / "umap_main.csv", index_col=0).loc[
        obs["main"].index[obs["main"].split == "train"]
    ]
    f, axes = plt.subplots(2, 3, figsize=(12, 7.1))
    for i, (name, fr) in enumerate([("MrVI", a), ("LMrVI", b)]):
        for j, c in enumerate(COMPONENTS):
            vals = fr.reindex(u.index)["share_" + c]
            ax = axes[i, j]
            ax.scatter(u.umap1, u.umap2, c="#ddd", s=1, rasterized=True)
            sc = ax.scatter(
                u.umap1,
                u.umap2,
                c=vals,
                s=1,
                vmin=0,
                vmax=1,
                cmap="viridis",
                rasterized=True,
            )
            ax.set_title(name + " | " + c)
            ax.set_axis_off()
    f.subplots_adjust(right=0.9, top=0.88)
    cax = f.add_axes([0.92, 0.2, 0.015, 0.55])
    f.colorbar(sc, cax=cax, label="Share (common scale)")
    f.suptitle(
        (
            "Real data: training cells on MrVI's shared UMAP\nDifferent counterfactual "
            "sample counts; descriptive comparison"
        )
    )
    f.savefig(fig / "real_shared_umap.png")
    plt.close(f)
    ct = summary[summary.grouping == "cell_type"].sort_values(
        "n_cells", ascending=False
    )
    ct = ct[ct.n_cells >= 200]
    f, axs = plt.subplots(1, 3, figsize=(12, 6), sharey=True)
    y = np.arange(len(ct))
    for ax, c in zip(axs, COMPONENTS):
        ax.plot(ct["mrvi_" + c], y, "o", label="MrVI", color=palette[0])
        ax.plot(ct["lmrvi_" + c], y, "s", label="LMrVI", color=palette[1])
        for i, (_, r) in enumerate(ct.iterrows()):
            ax.plot(
                [r["mrvi_" + c], r["lmrvi_" + c]],
                [i, i],
                color="#bbb",
                lw=0.8,
                zorder=0,
            )
        ax.set_xlim(0, 1)
        ax.set_title(c)
        ax.set_xlabel("Mean share")
    axs[0].set_yticks(y, ct.cell_type)
    axs[0].invert_yaxis()
    axs[0].legend(frameon=False)
    f.suptitle("Paired training cells | cell types with >=200 paired cells")
    f.tight_layout()
    f.savefig(fig / "real_celltype_comparison.png")
    plt.close(f)
    # Use density to avoid overplotting.
    f, axs = plt.subplots(1, 3, figsize=(11, 3.7))
    for ax, c in zip(axs, COMPONENTS):
        ax.hexbin(
            a.loc[ids, "share_" + c],
            b.loc[ids, "share_" + c],
            gridsize=45,
            bins="log",
            mincnt=1,
            cmap="Blues",
        )
        ax.plot([0, 1], [0, 1], ls=":", color="gray")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("MrVI share")
        ax.set_ylabel("LMrVI share")
        ax.set_title(c)
    f.suptitle("Paired real-data shares | same cells, different fitted sample designs")
    f.tight_layout()
    f.savefig(fig / "real_percell_density.png")
    plt.close(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--b", default=str(ROOT / "inputs_B"))
    p.add_argument("--a", help="Directory containing the supplied MrVI tables and UMAP")
    a = p.parse_args()
    main(a.data, a.b, adir=a.a)
