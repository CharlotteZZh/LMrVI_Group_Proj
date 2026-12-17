"""Verify and package the LMrVI files needed for the evaluation."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]

README = """Evaluation handoff | Longitudinal MrVI

The full fits and c = 0 ablations use lambda = 0.1, 25 epochs, seed 0 and
batch size 512. The main fit is the selected training-only checkpoint.
Run settings, runtimes and GPU memory fields are recorded in the JSON files.

Split tables
  splits/main_lmrvi.csv has one row per main training cell.
  splits/synth_lmrvi.csv and splits/null_lmrvi.csv contain the full model scores.
  splits/synth_c_zero.csv and splits/null_c_zero.csv contain the ablation scores.

Use var_patient, var_time and var_specific to rank cells. The share columns
are for maps and summaries. Blank scores indicate insufficient admissible
comparisons. The c = 0 fit's specific variance is zero for every scored cell.

Admissibility masks
  The benchmark models share one vanilla MrVI mask per dataset, including
  the corresponding c = 0 fit. Reuse the exact mask in masks/ for any
  matched MrVI post-hoc scores for that dataset. By default the main mask
  comes from a local vanilla MrVI reference on the same training cells.
  Use the same vanilla-MrVI mask before computing per-cell agreement.
  If the scores already use a different mask, recompute one side so both
  methods use an identical labelled mask. See run_settings/main_run.json
  for the provenance of the packaged main mask.

Test predictions
  predictions/test_predictions.csv.gz is a gzip-compressed CSV containing
  one row per test sample, baseline-supported cell type and modeled gene.
  predicted_expression and predicted_baseline are expected expression,
  averaged across baseline cells in each type after scaling to 10,000
  counts across the 2,000 modeled genes. predicted_change is their
  difference. For observed profiles, normalize each cell to the same
  modeled gene panel and scale before averaging by cell type. For observed
  change subtract the donor's observed D-1 mean at the same scale.
  Use test_prediction_support.csv for baseline cell counts and coverage.
  The predictions use only sample IDs and fitted training-baseline cells.
  The evaluation scores them against the held-out expression.

Maps
  The three panels share one train-only UMAP and a 0 to 1 color scale.
  The coordinates and figure settings are provided in maps/.

SHA-256 checksums and measured runtimes are listed in manifest.json.
"""


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "outputs/lmrvi_final")
    args = parser.parse_args()
    base = args.results.resolve()
    main_dir = base / "main"
    benchmarks = base / "benchmarks"
    main_run_file = main_dir / "main_run.json"
    main_run = json.loads(main_run_file.read_text())
    main_mask = Path(main_run["mask_path"])
    members = {
        "maps/main_component_shares_umap.png": main_dir / "main_component_shares_umap.png",
        "maps/main_component_shares_umap.pdf": main_dir / "main_component_shares_umap.pdf",
        "maps/main_umap_coordinates.csv": main_dir / "main_umap_coordinates.csv",
        "maps/main_umap_settings.json": main_dir / "main_umap_settings.json",
        "masks/main_vanilla_admissibility.nc": main_mask,
        "predictions/test_predictions.csv.gz": main_dir / "test_predictions.csv.gz",
        "predictions/test_predictions.metadata.json": main_dir / "test_predictions.metadata.json",
        "predictions/test_prediction_support.csv": main_dir / "test_prediction_support.csv",
        "run_settings/benchmark_runs.json": benchmarks / "benchmark_runs.json",
        "run_settings/main_run.json": main_run_file,
        "run_settings/validation_selection.json": ROOT / "outputs/lmrvi_improvement/main_validation/selection.json",
        "benchmark_metrics.csv": benchmarks / "benchmark_metrics.csv",
    }
    reference_fit = main_dir / "vanilla_reference" / "fit_summary.json"
    if reference_fit.is_file():
        members["run_settings/main_vanilla_reference.json"] = reference_fit
    splits = {"main_lmrvi": main_dir / "main_split.csv"}
    for dataset in ("synth", "null"):
        members[f"masks/{dataset}_vanilla_admissibility.nc"] = benchmarks / dataset / "vanilla_admissibility.nc"
        for variant, name in (("full", "lmrvi"), ("c_zero", "c_zero")):
            splits[f"{dataset}_{name}"] = benchmarks / dataset / variant / "split.csv"
            members[f"run_settings/{dataset}_{name}_config.json"] = benchmarks / dataset / variant / "config.json"
    for label, source in splits.items():
        members[f"splits/{label}.csv"] = source
        members[f"splits/{label}.csv.metadata.json"] = source.with_suffix(".csv.metadata.json")
    for name, file in members.items():
        if not file.is_file() or file.stat().st_size == 0:
            raise FileNotFoundError(f"Missing handoff member {name}: {file}")

    import pandas as pd

    bench_runs = json.loads(members["run_settings/benchmark_runs.json"].read_text())
    pred = json.loads(members["predictions/test_predictions.metadata.json"].read_text())
    selection = json.loads(members["run_settings/validation_selection.json"].read_text())
    if (pred["target_counts_used"] or pred["test_scores_computed"] or len(pred["target_support"]) != 4
            or pred["selected_lambda"] != selection["selected_lambda"]
            or main_run["settings"]["specific_penalty"] != selection["selected_lambda"]
            or bench_runs["settings"]["lambda"] != selection["selected_lambda"]):
        raise ValueError("The predictions and runs must match the validation selection and test protocol.")
    if digest(members["masks/main_vanilla_admissibility.nc"]) != main_run["mask_sha256"]:
        raise ValueError("The main score table uses a different mask from the handoff.")

    n_split_rows = {}
    for label, file in splits.items():
        frame = pd.read_csv(file, dtype={"cell_id": str})
        if not frame["cell_id"].is_unique:
            raise ValueError(f"Duplicate cells in {label}")
        if label.endswith("c_zero"):
            if not frame.loc[frame["n_admissible_samples"].ge(2), "var_specific"].eq(0).all():
                raise ValueError(f"Scored cells have nonzero specific variance in {label}")
        n_split_rows[label] = len(frame)
    map_ids = pd.read_csv(members["maps/main_umap_coordinates.csv"], usecols=["cell_id"], dtype=str)
    main_ids = pd.read_csv(splits["main_lmrvi"], usecols=["cell_id"], dtype=str)
    if not map_ids["cell_id"].is_unique or set(map_ids["cell_id"]) != set(main_ids["cell_id"]):
        raise ValueError("The main maps and scores do not cover the same cells.")
    if n_split_rows["main_lmrvi"] != selection["n_train_cells"]:
        raise ValueError("The main split table must cover all main training cells.")
    for run in bench_runs["runs"]:
        dataset, variant = run["dataset"], run["variant"]
        label = f"{dataset}_{'lmrvi' if variant == 'full' else variant}"
        if (digest(members[f"masks/{dataset}_vanilla_admissibility.nc"]) != run["mask_sha256"]
                or n_split_rows[label] != run["n_training_cells"]):
            raise ValueError(f"The handoff mask or row count does not match {label}.")

    manifest = {
        "selected_lambda": selection["selected_lambda"],
        "epochs": selection["epochs"],
        "seed": selection["seed"],
        "batch_size": selection["batch_size"],
        "device": "CPU",
        "gpu_memory_mib": None,
        "training_seconds": {
            "main_lmrvi_existing_fit": main_run["training_seconds"],
            **{f"{r['dataset']}_{r['variant']}": r["training_seconds"] for r in bench_runs["runs"]},
            **({"main_vanilla_reference": json.loads(reference_fit.read_text())["training_seconds"]}
               if reference_fit.is_file() else {}),
        },
        "split_rows": n_split_rows,
        "test_prediction_rows": pred["n_prediction_rows"],
        "test_visits": [row["sample"] for row in pred["target_support"]],
        "files": {name: {"sha256": digest(file), "bytes": file.stat().st_size}
                  for name, file in members.items()},
    }
    destination = base / "evaluation_handoff.zip"
    with tempfile.TemporaryDirectory(dir=base) as staging:
        archive_path = Path(staging) / destination.name
        with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("README.txt", README)
            archive.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
            for name, file in members.items():
                archive.write(file, name)
        with ZipFile(archive_path) as archive:
            if archive.testzip() is not None or len(archive.namelist()) != len(members) + 2:
                raise ValueError("The handoff archive is incomplete or corrupt.")
        archive_path.replace(destination)
    print(f"Verified and packaged {len(splits)} split tables and four test visits: {destination}")


if __name__ == "__main__":
    main()
