"""Fit and score the selected LMrVI and its c=0 ablation on paired benchmarks."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for name, value in {
    "JAX_PLATFORMS": "cpu", "NUMBA_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}.items():
    os.environ.setdefault(name, value)

DATASETS = ("synth", "null")
VARIANTS = {"full": False, "c_zero": True}


def load_reference_mask(data, reference_root: Path, output_dir: Path):
    """Check the original reference provenance and reuse its exact boolean mask."""
    import xarray as xr

    from lmrvi.data import file_sha256, training_fingerprint

    source_mask = reference_root / "vanilla_admissibility.nc"
    reference_model = reference_root / "vanilla" / "epoch_025" / "model"
    with xr.open_dataset(source_mask, engine="scipy") as archive:
        expected = {
            "reference_model_sha256": file_sha256(reference_model / "model.pt"),
            "reference_adata_sha256": file_sha256(reference_model / "adata.h5ad"),
            "current_training_sha256": training_fingerprint(data),
        }
        for key, value in expected.items():
            if archive.attrs.get(key) != value:
                raise ValueError(f"The shared mask does not match {key}: {source_mask}")
        mask = archive["is_admissible"].load()

    output_mask = output_dir / source_mask.name
    source_digest = file_sha256(source_mask)
    if output_mask.is_file():
        if file_sha256(output_mask) != source_digest:
            raise ValueError(f"A different shared mask already exists at {output_mask}")
    else:
        shutil.copyfile(source_mask, output_mask)
    return mask, source_digest, source_mask


def main() -> None:
    """Train the four matching fits, write their split tables, and score recovery."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/lmrvi_final/benchmarks")
    parser.add_argument("--selection", type=Path, default=ROOT / "outputs/lmrvi_improvement/main_validation/selection.json")
    parser.add_argument("--reference-root", type=Path, default=ROOT / "outputs/lmrvi_improvement/recovery")
    parser.add_argument("--score-batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.score_batch_size < 1:
        parser.error("--score-batch-size must be positive")

    import anndata as ad
    import numpy as np
    import pandas as pd

    from lmrvi.data import file_sha256, prepare_training_data
    from lmrvi.experiments import fit_model
    from lmrvi.recovery import SCORE_COLUMNS, score_recovery

    output = args.output.resolve()
    selection_path = args.selection.resolve()
    selection = json.loads(selection_path.read_text())
    if selection["training_split"] != "train" or selection["evaluation_split"] != "val":
        raise ValueError("Expected lambda selection on the prespecified validation split.")
    penalty = float(selection["selected_lambda"])
    epochs = int(selection["epochs"])
    seed = int(selection["seed"])
    batch_size = int(selection["batch_size"])
    scores_by_run = {}
    run_details = []

    for dataset in DATASETS:
        dataset_dir = output / dataset
        data = prepare_training_data(ROOT / f"{dataset}.h5ad", dataset_dir / "train.h5ad", baseline_day="V1")
        mask, mask_sha, mask_source = load_reference_mask(data, args.reference_root / dataset, dataset_dir)
        for variant, disable_specific in VARIANTS.items():
            run_dir = dataset_dir / variant
            print(f"Fitting {dataset} / {variant} with lambda {penalty:g}", flush=True)
            model = fit_model(
                data, run_dir, epochs=epochs, seed=seed, batch_size=batch_size,
                specific_penalty=penalty, baseline_day="V1", disable_specific=disable_specific,
            )
            model_path = run_dir / f"epoch_{epochs:03d}" / "model"
            if bool(model.disable_specific_) != disable_specific:
                raise ValueError(f"Wrong ablation configuration for {dataset} / {variant}.")
            model_sha = file_sha256(model_path / "model.pt")
            provenance = f"Vanilla reference mask SHA-256 {mask_sha}; fitted model SHA-256 {model_sha}"
            split_path = run_dir / "split.csv"
            sidecar = split_path.with_suffix(".csv.metadata.json")
            started = perf_counter()
            if (split_path.is_file() and sidecar.is_file()
                    and json.loads(sidecar.read_text()).get("admissibility_label") == provenance):
                scores = pd.read_csv(split_path, dtype={"cell_id": str})
                scoring_seconds = None
            else:
                scores = model.decompose(
                    admissibility_mask=mask, mask_label=provenance,
                    batch_size=args.score_batch_size, output_path=split_path,
                )
                scoring_seconds = perf_counter() - started
            if not scores["cell_id"].is_unique or set(scores["cell_id"]) != set(data.obs_names):
                raise ValueError(f"Split table does not cover every cell in {dataset} exactly once.")
            scored = scores["n_admissible_samples"].ge(2)
            if not np.isfinite(scores.loc[scored, SCORE_COLUMNS].to_numpy()).all():
                raise ValueError(f"Expected finite variances for admissible cells in {dataset} / {variant}.")
            if disable_specific and not scores.loc[scored, "var_specific"].eq(0).all():
                raise ValueError(f"Expected exactly zero c variance in {dataset} ablation.")
            scores_by_run[dataset, variant] = scores
            fit_info = json.loads((run_dir / "fit_summary.json").read_text())
            config = json.loads((run_dir / "config.json").read_text())
            run_details.append({
                "dataset": dataset, "variant": variant, "lambda": penalty,
                "specific_disabled": disable_specific, "epochs": epochs, "seed": seed,
                "batch_size": batch_size, "score_batch_size": args.score_batch_size, "baseline_day": "V1",
                "accelerator": config["accelerator"], "gpu_peak_memory_mb": None,
                "gpu_peak_memory_note": "Not applicable for CPU training.",
                "training_seconds": fit_info["training_seconds"], "decomposition_seconds": scoring_seconds,
                "n_training_cells": len(scores), "n_scored_cells": int(scored.sum()),
                "fit_config": str((run_dir / "config.json").relative_to(output)),
                "checkpoint": str(model_path.relative_to(output)),
                "split_table": str(split_path.relative_to(output)),
                "mask_source": str(mask_source.resolve()), "mask_sha256": mask_sha,
            })
            print(f"Scored {dataset} / {variant}: {scored.sum():,} of {len(scores):,} cells.", flush=True)
            del model
            gc.collect()
        del data

    with_truth = ad.read_h5ad(output / "synth" / "train.h5ad", backed="r")
    try:
        metrics = pd.concat([
            score_recovery(with_truth, scores_by_run["synth", variant], scores_by_run["null", variant])
            .assign(variant=variant, lambda_value=penalty)
            for variant in VARIANTS
        ], ignore_index=True)
    finally:
        with_truth.file.close()
    metrics.to_csv(output / "benchmark_metrics.csv", index=False)
    (output / "benchmark_runs.json").write_text(json.dumps({
        "lambda_selection": str(selection_path),
        "settings": {"lambda": penalty, "epochs": epochs, "seed": seed, "batch_size": batch_size},
        "runs": run_details,
    }, indent=2) + "\n")
    print(metrics[["variant", "component", "matched_auroc", "untouched_false_positive_rate"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
