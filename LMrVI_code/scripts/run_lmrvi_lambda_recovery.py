"""Compare lambda and seed on the same synthetic and null recovery benchmarks."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for key, value in {
    "JAX_PLATFORMS": "cpu", "NUMBA_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}.items():
    os.environ.setdefault(key, value)

SETTINGS = {"epochs": 25, "batch_size": 512, "baseline_day": "V1"}
LAMBDAS = (0.1, 0.3, 1.0)
SEEDS = (0, 1)
DATASETS = ("synth", "null")
REFERENCE_ROOT = ROOT / "outputs" / "lmrvi_improvement" / "recovery"
FINAL_BENCHMARK_ROOT = ROOT / "outputs" / "lmrvi_final" / "benchmarks"


def run_dir(dataset_root, penalty, seed):
    return dataset_root / f"lambda_{penalty:g}_seed_{seed}"


def checkpoint_at(run_root):
    return run_root / f"epoch_{SETTINGS['epochs']:03d}" / "model"


def previous_run(dataset, penalty, seed):
    if seed == 0 and penalty == 0.1:
        location = FINAL_BENCHMARK_ROOT / dataset / "full"
        return location, location / "split.csv"
    if seed == 0 and penalty == 1.0:
        location = REFERENCE_ROOT / dataset
        return location / "lmrvi", location / f"scores_epoch_{SETTINGS['epochs']:03d}.csv"
    return None


def verify_config(config_path, expected_data, penalty, seed):
    from importlib.metadata import version

    config = json.loads(config_path.read_text())
    expected = {
        "training_fingerprint": expected_data, "model": "LMrVI", "accelerator": "cpu",
        "seed": seed, "batch_size": SETTINGS["batch_size"], "baseline_day": SETTINGS["baseline_day"],
        "specific_penalty": penalty, "scvi_tools": version("scvi-tools"), "jax": version("jax"),
    }
    if (any(config.get(key) != value for key, value in expected.items())
            or SETTINGS["epochs"] not in config["checkpoint_epochs"]
            or config.get("disable_specific", False)):
        raise ValueError(f"Run config does not match the comparison: {config_path}")
    return config


def verify_scores(path, mask, data, mask_hash, model_hash):
    import numpy as np
    import pandas as pd

    from lmrvi.recovery import SCORE_COLUMNS

    metadata = json.loads(path.with_suffix(".csv.metadata.json").read_text())
    label = metadata.get("admissibility_label", "")
    if (mask_hash not in label or model_hash not in label or metadata.get("min_admissible") != 2
            or metadata.get("admissibility_source") != "external_labelled_mask"
            or metadata.get("variance_ddof") != 0
            or set(metadata["sample_order"]) != set(mask["sample"].values)):
        raise ValueError(f"Score provenance does not match the shared mask and checkpoint: {path}")
    scores = pd.read_csv(path, dtype={"cell_id": str}).set_index("cell_id", verify_integrity=True)
    cells = data.obs_names.to_numpy()
    if set(scores.index) != set(cells):
        raise ValueError(f"Score table has different cell IDs from the matching dataset: {path}")
    scores = scores.loc[cells]
    counts = mask.sum("sample").sel(cell_name=cells).values
    if not np.array_equal(scores["n_admissible_samples"], counts):
        raise ValueError(f"Score support differs from the shared mask: {path}")
    scored = counts >= 2
    values = scores[SCORE_COLUMNS].to_numpy()
    if not np.isfinite(values[scored]).all() or (values[scored] < 0).any() or not np.isnan(values[~scored]).all():
        raise ValueError(f"Invalid component variances for the supported cells: {path}")
    return int(scored.sum())


def fit_dataset(dataset, output, score_batch_size):
    from lmrvi.data import file_sha256, prepare_training_data, training_fingerprint
    from lmrvi.experiments import fit_model
    from scripts.run_lmrvi_final_benchmarks import load_reference_mask

    dataset_root = output / dataset
    data = prepare_training_data(ROOT / f"{dataset}.h5ad", dataset_root / "train.h5ad", baseline_day=SETTINGS["baseline_day"])
    mask, mask_hash, _ = load_reference_mask(data, REFERENCE_ROOT / dataset, dataset_root)
    data_hash = training_fingerprint(data)
    runs = []
    for seed in SEEDS:
        for penalty in LAMBDAS:
            destination = run_dir(dataset_root, penalty, seed)
            destination.mkdir(parents=True, exist_ok=True)
            source = previous_run(dataset, penalty, seed)
            split = destination / "split.csv"
            if source is not None:
                source_dir, original_split = source
                source_config = source_dir / "config.json"
                config = verify_config(source_config, data_hash, penalty, seed)
                checkpoint = checkpoint_at(source_dir)
                model_hash = file_sha256(checkpoint / "model.pt")
                verify_scores(original_split, mask, data, mask_hash, model_hash)
                shutil.copyfile(original_split, split)
                shutil.copyfile(original_split.with_suffix(".csv.metadata.json"), split.with_suffix(".csv.metadata.json"))
                print(f"Reused validated {dataset} lambda={penalty:g} seed={seed} scores", flush=True)
            else:
                print(f"Fit {dataset} lambda={penalty:g} seed={seed}", flush=True)
                model = fit_model(data, destination, seed=seed, specific_penalty=penalty, **SETTINGS)
                source_config = destination / "config.json"
                config = verify_config(source_config, data_hash, penalty, seed)
                checkpoint = checkpoint_at(destination)
                model_hash = file_sha256(checkpoint / "model.pt")
                provenance = f"Vanilla reference mask SHA-256 {mask_hash}; fitted model SHA-256 {model_hash}"
                sidecar = split.with_suffix(".csv.metadata.json")
                if not (split.is_file() and sidecar.is_file()
                        and json.loads(sidecar.read_text()).get("admissibility_label") == provenance):
                    model.decompose(admissibility_mask=mask, mask_label=provenance, batch_size=score_batch_size, output_path=split)
                del model
                gc.collect()

            n_scored = verify_scores(split, mask, data, mask_hash, model_hash)
            runs.append({
                "dataset": dataset, "lambda": penalty, "seed": seed, **SETTINGS,
                "n_training_cells": data.n_obs, "n_scored_cells": n_scored,
                "mask_sha256": mask_hash, "model_sha256": model_hash,
                "reused_previous_run": source is not None,
                "split": str(split.relative_to(output)), "checkpoint": str(checkpoint),
                "source_config": str(source_config), "source_fit_epochs": config["epochs"],
            })
            print(f"Verified {n_scored:,} scored cells for {dataset} lambda={penalty:g} seed={seed}", flush=True)
    (dataset_root / "runs.json").write_text(json.dumps(runs, indent=2) + "\n")


def summarize(output):
    from types import SimpleNamespace

    import h5py
    import pandas as pd
    from anndata.io import read_elem

    from lmrvi.recovery import score_recovery

    manifests = {dataset: json.loads((output / dataset / "runs.json").read_text()) for dataset in DATASETS}
    records = {(dataset, row["lambda"], row["seed"]): row for dataset, runs in manifests.items() for row in runs}
    with h5py.File(output / "synth" / "train.h5ad", "r") as source:
        obs = read_elem(source["obs"])
    truth = SimpleNamespace(obs=obs, obs_names=obs.index)
    tables = []
    for seed in SEEDS:
        for penalty in LAMBDAS:
            synthetic, null = [
                pd.read_csv(output / records[dataset, penalty, seed]["split"], dtype={"cell_id": str})
                for dataset in DATASETS
            ]
            tables.append(score_recovery(truth, synthetic, null).assign(**{"lambda": penalty, "seed": seed}))
    metrics = pd.concat(tables, ignore_index=True)
    metrics.to_csv(output / "recovery_metrics.csv", index=False)
    print(metrics[["lambda", "seed", "component", "matched_auroc", "untouched_false_positive_rate"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    parser.add_argument("--stage", choices=("fit", "summarize", "all"), default="all")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "lmrvi_lambda_tuning" / "recovery")
    parser.add_argument("--score-batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.score_batch_size < 1:
        parser.error("--score-batch-size must be positive")
    output = args.output.resolve()
    if args.stage in ("fit", "all"):
        for dataset in DATASETS if args.dataset == "all" else (args.dataset,):
            fit_dataset(dataset, output, args.score_batch_size)
    if args.stage == "summarize" or (args.stage == "all" and args.dataset == "all"):
        summarize(output)


if __name__ == "__main__":
    main()
