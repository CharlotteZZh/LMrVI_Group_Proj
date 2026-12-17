"""Score held-out expression levels and changes from baseline."""

from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from evaluate import pearson, read_h5ad
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
KEY = ["sample", "cell_type", "gene_id"]


def normalize_group(values):
    values = np.asarray(values, float)
    if not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
        raise ValueError(
            "Expression must be finite, nonnegative and have a positive group total"
        )
    return np.log2(1 + 1e6 * values / values.sum())


def score_vectors(frame):
    rows = []
    for (method, sample, cell_type), group in frame.groupby(
        ["method", "sample", "cell_type"]
    ):
        if (
            len(group) != 2000
            or not np.isfinite(
                group[["predicted", "predicted_baseline", "observed", "baseline"]]
            )
            .all()
            .all()
        ):
            raise ValueError("Incomplete scoring group")
        predicted_change = group.predicted - group.predicted_baseline
        observed_change = group.observed - group.baseline
        rows.append(
            dict(
                method=method,
                sample=sample,
                donor=group.donor.iloc[0],
                cell_type=cell_type,
                n_genes=len(group),
                level_r=pearson(group.predicted, group.observed),
                change_r=pearson(predicted_change, observed_change),
                anchored_change_r=pearson(
                    group.predicted - group.baseline, observed_change
                ),
                level_rmse=float(
                    np.sqrt(np.mean((group.predicted - group.observed) ** 2))
                ),
                change_rmse=float(
                    np.sqrt(np.mean((predicted_change - observed_change) ** 2))
                ),
                baseline_r=pearson(group.predicted_baseline, group.baseline),
            )
        )
    return pd.DataFrame(rows)


def main(data, prediction):
    data = Path(data)
    table_dir = ROOT / "tables"
    predictions = pd.read_csv(prediction)
    required = [
        "sample",
        "donor",
        "day",
        "cell_type",
        "gene",
        "predicted_expression",
        "predicted_baseline",
        "predicted_change",
        "n_baseline_cells",
        "library_size",
    ]
    if not set(required) <= set(predictions):
        raise ValueError("Missing LMrVI prediction fields")
    if predictions.duplicated(["sample", "cell_type", "gene"]).any():
        raise ValueError("Duplicate LMrVI prediction keys")
    numeric = required[5:]
    if not np.isfinite(predictions[numeric]).all().all():
        raise ValueError("Nonfinite prediction data")
    if not np.allclose(
        predictions.predicted_expression - predictions.predicted_baseline,
        predictions.predicted_change,
        atol=1e-8,
        rtol=1e-8,
    ):
        raise ValueError("LMrVI predicted_change inconsistent with level minus baseline")
    genes = pd.read_csv(table_dir / "genes.csv")
    if genes.gene.duplicated().any():
        raise ValueError("Gene symbols are ambiguous")
    mapping = genes.set_index("gene").gene_id
    if not set(predictions.gene) <= set(mapping.index):
        raise ValueError("Unknown predicted genes")
    predictions["gene_id"] = predictions.gene.map(mapping)
    obs, _, _ = read_h5ad(data / "main.h5ad", False)
    sampleinfo = obs.groupby("sample")[["donor", "day", "split"]].first()
    testset = set(sampleinfo.index[sampleinfo.split == "test"])
    if set(predictions["sample"]) != testset:
        raise ValueError(
            "Prediction samples differ from the four designated test samples"
        )
    audit = []
    converted = []
    for (sample, ct), group in predictions.groupby(["sample", "cell_type"], sort=True):
        if set(group.gene_id) != set(genes.gene_id) or len(group) != 2000:
            raise ValueError("Incomplete predicted gene panel")
        sample_info = sampleinfo.loc[sample]
        if (
            not (group.donor == sample_info.donor).all()
            or not (group.day == sample_info.day).all()
        ):
            raise ValueError("Incorrect donor/day metadata")
        baseline_count = int(
            (
                (obs.donor == sample_info.donor)
                & (obs.day == "D-1")
                & (obs.cell_type == ct)
                & (obs.split == "train")
            ).sum()
        )
        if (
            group.n_baseline_cells.nunique() != 1
            or int(group.n_baseline_cells.iloc[0]) != baseline_count
        ):
            raise ValueError("Baseline cell count differs from the input data")
        library_size = group.library_size.iloc[0]
        if library_size <= 0 or group.library_size.nunique() != 1:
            raise ValueError("Invalid library size")
        if not np.isclose(
            group.predicted_expression.sum(), library_size, rtol=1e-6
        ) or not np.isclose(group.predicted_baseline.sum(), library_size, rtol=1e-6):
            raise ValueError(
                "Predicted totals do not match declared linear library scale"
            )
        converted_group = group[["sample", "cell_type", "gene_id"]].copy()
        converted_group["predicted"] = normalize_group(group.predicted_expression)
        converted_group["predicted_baseline"] = normalize_group(
            group.predicted_baseline
        )
        converted.append(converted_group)
        audit.append(
            dict(
                sample=sample,
                donor=sample_info.donor,
                day=sample_info.day,
                cell_type=ct,
                n_genes=len(group),
                n_baseline_cells=baseline_count,
                declared_library=library_size,
                predicted_total=group.predicted_expression.sum(),
                predicted_baseline_total=group.predicted_baseline.sum(),
            )
        )
    converted = pd.concat(converted, ignore_index=True)
    observed = pd.read_csv(table_dir / "heldout_observed.csv.gz")
    # Score the predefined common test groups; retain the other groups in the audit.
    selected = observed.merge(converted, on=KEY, how="left", validate="one_to_one")
    if selected[["predicted", "predicted_baseline"]].isna().any().any():
        raise ValueError("Missing predictions on frozen common test strata")
    selected["method"] = "LMrVI"
    parts = [selected]
    pred = pd.read_csv(table_dir / "heldout_predictions_baselines.csv.gz")
    effects = pd.read_csv(table_dir / "mixed_day_effects_main.csv")
    effects = effects.rename(columns={"log2_effect_vs_baseline": "time_effect"})
    bulk_metadata = pd.read_csv(table_dir / "pseudobulk_metadata_main.csv")
    bulk_expression = np.load(table_dir / "pseudobulk_main.npz")["expression"]
    for method, part in pred.groupby("method"):
        comparison = observed.merge(
            part.drop(columns="method"), on=KEY, validate="one_to_one"
        )
        comparison["method"] = method
        if method == "Nearest visit":
            comparison["predicted_baseline"] = comparison.baseline
        elif method == "Pseudobulk LMM":
            comparison["day"] = comparison["sample"].map(sampleinfo.day)
            comparison = comparison.merge(
                effects[["cell_type", "day", "gene_id", "time_effect"]],
                on=["cell_type", "day", "gene_id"],
                how="left",
                validate="many_to_one",
            )
            if comparison.time_effect.isna().any():
                raise ValueError("Missing LMM day coefficients")
            comparison["predicted_baseline"] = (
                comparison.predicted - comparison.time_effect
            )
        elif method == "Same-day mean":
            base_rows = []
            for ct, ix in (
                bulk_metadata[
                    (bulk_metadata.split == "train") & (bulk_metadata.day == "D-1")
                ]
                .groupby("cell_type")
                .groups.items()
            ):
                baseline_mean = bulk_expression[list(ix)].mean(axis=0)
                base_rows.extend(
                    dict(
                        cell_type=ct,
                        gene_id=genes.iloc[gene_index].gene_id,
                        predicted_baseline=val,
                    )
                    for gene_index, val in enumerate(baseline_mean)
                )
            comparison = comparison.merge(
                pd.DataFrame(base_rows),
                on=["cell_type", "gene_id"],
                how="left",
                validate="many_to_one",
            )
        else:
            raise ValueError("Unknown baseline method")
        parts.append(comparison)
    full = pd.concat(parts, ignore_index=True)
    scores = score_vectors(full)
    scores.to_csv(table_dir / "heldout_four_method_scores.csv", index=False)
    metrics = [
        "level_r",
        "change_r",
        "anchored_change_r",
        "level_rmse",
        "change_rmse",
        "baseline_r",
    ]
    donor = (
        scores.groupby(["method", "sample", "donor"])[metrics].median().reset_index()
    )
    donor.to_csv(table_dir / "heldout_four_method_by_donor.csv", index=False)
    summary = scores.groupby("method")[metrics].agg(["median", "count"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(
        table_dir / "heldout_four_method_summary.csv", index=False
    )
    full[
        ["method"]
        + KEY
        + ["donor", "predicted", "predicted_baseline", "observed", "baseline"]
    ].to_csv(
        table_dir / "heldout_four_method_vectors.csv.gz",
        index=False,
        compression="gzip",
    )
    pd.DataFrame(audit).to_csv(table_dir / "b_prediction_validation.csv", index=False)
    # Keep the earlier level and anchored-change scores unchanged.
    old = pd.read_csv(table_dir / "heldout_scores_by_sample_celltype.csv")
    new = scores[scores.method != "LMrVI"]
    previous_comparison = old.merge(
        new,
        on=["method", "sample", "cell_type"],
        suffixes=("_old", "_new"),
        validate="one_to_one",
    )
    assert np.allclose(
        previous_comparison.level_r_old,
        previous_comparison.level_r_new,
        equal_nan=True,
        atol=1e-12,
    )
    assert np.allclose(
        previous_comparison.change_r_old,
        previous_comparison.anchored_change_r,
        equal_nan=True,
        atol=1e-12,
    )
    status = json.loads((table_dir / "completion_status.json").read_text())
    status["heldout_LMrVI"] = (
        "completed; 92 prediction groups validated, 40 common groups scored"
    )
    status["heldout_change_definition"] = (
        "primary: own predicted follow-up minus own predicted baseline; earlier "
        "observed-baseline-anchored metric retained separately"
    )
    (table_dir / "completion_status.json").write_text(json.dumps(status, indent=2))
    hashes = json.loads((table_dir / "b_input_sha256.json").read_text())
    hashes[Path(prediction).name] = hashlib.sha256(
        Path(prediction).read_bytes()
    ).hexdigest()
    (table_dir / "b_input_sha256.json").write_text(json.dumps(hashes, indent=2))
    make_heldout_plot(donor)
    make_baseline_plot(donor)
    print(donor.to_string(index=False))
    print(
        "Validated prediction groups:",
        len(audit),
        "common groups:",
        len(selected) // 2000,
    )


def make_heldout_plot(d):
    methods = ["Nearest visit", "Same-day mean", "Pseudobulk LMM", "LMrVI"]
    colors = ["#7a94a6", "#82976b", "#8e7ca5", "#cc8033"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    samples = sorted(d["sample"].unique())
    markers = ["o", "s", "^", "D"]
    for ax, metric, title in zip(
        axes,
        ["level_r", "change_r"],
        ["Expression level", "Native predicted change from D-1"],
    ):
        for method_index, (method, color) in enumerate(zip(methods, colors)):
            for sample_index, sample in enumerate(samples):
                correlation = d[(d.method == method) & (d["sample"] == sample)][
                    metric
                ].iloc[0]
                ax.scatter(
                    method_index + (sample_index - 1.5) * 0.07,
                    correlation,
                    color=color,
                    marker=markers[sample_index],
                    s=40,
                    label=sample if method_index == 0 else None,
                )
        ax.set_xticks(range(4), methods, rotation=18, ha="right")
        ax.set_ylim(-1, 1)
        ax.axhline(0, color="gray", lw=0.7)
        ax.set_ylabel("Median Pearson r across common cell types")
        ax.set_title(title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        [x.replace("participant_", "P") for x in labels],
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=8,
    )
    fig.suptitle("Held-out prediction | four test donors | identical 40 test strata")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(ROOT / "figures/heldout_four_methods.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_baseline_plot(donor_scores):
    methods = ["Nearest visit", "Pseudobulk LMM", "Same-day mean"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in zip(
        axes, ["level_r", "change_r"], ["Expression level", "Native change from D-1"]
    ):
        for j, method in enumerate(methods):
            group = donor_scores[donor_scores.method == method]
            ax.scatter(j + np.linspace(-0.1, 0.1, len(group)), group[metric], s=35)
        ax.set_xticks(range(len(methods)), methods, rotation=18, ha="right")
        ax.set_ylim(-1, 1)
        ax.axhline(0, color="gray", lw=0.6)
        ax.set_ylabel("Median Pearson r across common cell types")
        ax.set_title(title)
    fig.suptitle("Held-out prediction | each dot is one test donor")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/heldout.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument(
        "--predictions", default=str(ROOT / "inputs_B/lmrvi_test_predictions.csv.gz")
    )
    a = p.parse_args()
    main(a.data, a.predictions)
