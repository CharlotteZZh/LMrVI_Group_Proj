"""Export Person B's held-out profiles from the selected training checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem

from lmrvi import LMrVI
from lmrvi.data import file_sha256

LIBRARY_SIZE = 10_000
PREDICTION_BATCH_SIZE = 256


def read_sample_metadata(path: Path) -> pd.DataFrame:
    """Read sample identifiers and split only, without opening expression matrices."""
    columns = ("split", "sample", "donor", "day")
    with h5py.File(path, "r") as source:
        obs = source["obs"]
        index = read_elem(obs[obs.attrs["_index"]])
        values = {column: read_elem(obs[column]) for column in columns}
    metadata = pd.DataFrame(values, index=index)
    if not metadata.index.is_unique or metadata.isna().any().any():
        raise ValueError("Main data must have unique cell IDs and complete sample metadata.")
    return metadata.astype(str)


def load_selected_model(selection_path: Path, metadata: pd.DataFrame):
    selection = json.loads(selection_path.read_text())
    if selection["training_split"] != "train" or selection["evaluation_split"] != "val":
        raise ValueError("The chosen settings must come from training and validation only.")
    penalty = float(selection["selected_lambda"])
    epochs = int(selection["epochs"])
    seed = selection["seed"]
    batch_size = selection["batch_size"]
    run = selection_path.parent / f"lambda_{penalty:g}_epochs_{epochs}_seed_{seed}_batch_{batch_size}"
    checkpoint = run / f"epoch_{epochs:03d}" / "model"
    config = json.loads((run / "config.json").read_text())
    fit = json.loads((run / "fit_summary.json").read_text())
    expected = {
        "model": "LMrVI",
        "specific_penalty": penalty,
        "epochs": epochs,
        "seed": seed,
        "batch_size": batch_size,
        "baseline_day": "D-1",
        "n_train_cells": selection["n_train_cells"],
        "scvi_tools": version("scvi-tools"),
        "jax": version("jax"),
    }
    if any(config.get(key) != value for key, value in expected.items()) or fit["epochs_completed"] != epochs:
        raise ValueError("Checkpoint training configuration does not match the validation selection.")

    model = LMrVI.load(str(checkpoint), accelerator="cpu")
    train = metadata.loc[metadata["split"].eq("train")]
    registered = model.adata.obs
    if (len(train) != selection["n_train_cells"] or not registered.index.is_unique
            or set(train.index) != set(registered.index)):
        raise ValueError("Registered cells must exactly match the preassigned main-data training cells.")
    for column in train.columns:
        if not registered[column].astype(str).eq(train.loc[registered.index, column]).all():
            raise ValueError(f"Registered training {column} differs from the current main data.")
    if (not model.is_trained or model.specific_penalty_ != penalty or model.disable_specific_
            or model.baseline_day_ != "D-1" or not model.adata.var_names.is_unique):
        raise ValueError("The checkpoint must be the fitted full model at the validation-selected penalty.")
    return model, checkpoint, selection, config, fit


def predict_test_targets(model: LMrVI, metadata: pd.DataFrame):
    target_cols = ["sample", "donor", "day"]
    targets = metadata.loc[metadata["split"].eq("test"), target_cols].drop_duplicates().sort_values("sample")
    if len(targets) != 4 or not targets["sample"].is_unique or targets.duplicated(["donor", "day"]).any():
        raise ValueError("The main split must identify four distinct test samples and donor-day pairs.")
    if metadata.loc[metadata["sample"].isin(targets["sample"]), "split"].ne("test").any():
        raise ValueError("Every test sample must be wholly in the test split.")

    predictions, details = [], []
    for sample, donor, day in targets.itertuples(index=False, name=None):
        print(f"Predicting {sample} from its training baseline", flush=True)
        profile = model.predict_heldout(
            donor, day, library_size=LIBRARY_SIZE, batch_size=PREDICTION_BATCH_SIZE,
        )
        if profile.attrs.get("target_counts_used") is not False:
            raise ValueError(f"Held-out counts must stay out of predictions for {sample}.")
        details.append({"sample": sample, **profile.attrs})
        profile.insert(0, "sample", sample)
        predictions.append(profile)

    table = pd.concat(predictions, ignore_index=True)
    genes = ["predicted_expression", "predicted_baseline", "predicted_change"]
    if table.duplicated(["sample", "cell_type", "gene"]).any() or not np.isfinite(table[genes]).all().all():
        raise ValueError("Prediction profiles must be unique and finite.")
    if (table[genes[:2]] < 0).any().any():
        raise ValueError("Expected count profiles must be nonnegative.")
    np.testing.assert_allclose(table["predicted_change"], table["predicted_expression"] - table["predicted_baseline"])
    groups = table.groupby(["sample", "donor", "day", "cell_type"], sort=True)
    if not groups.size().eq(model.adata.n_vars).all() or not groups["n_baseline_cells"].nunique().eq(1).all():
        raise ValueError("Every cell type must have the full gene panel and a consistent baseline cell count.")
    if not table["n_baseline_cells"].gt(0).all() or not table["library_size"].eq(LIBRARY_SIZE).all():
        raise ValueError("Baseline support and library size must be positive and consistent.")
    if set(table["gene"]) != set(model.adata.var_names):
        raise ValueError("Prediction genes differ from the training gene panel.")
    np.testing.assert_allclose(groups[genes[:2]].sum().to_numpy(), LIBRARY_SIZE, rtol=1e-5)
    support = groups["n_baseline_cells"].first().reset_index()
    return table.sort_values(["sample", "cell_type", "gene"]), support, details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, default=ROOT / "main.h5ad", help="Main data with predefined sample splits.")
    parser.add_argument("--selection", type=Path, default=ROOT / "outputs/lmrvi_improvement/main_validation/selection.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/lmrvi_final/main")
    args = parser.parse_args()
    start = time.perf_counter()
    metadata = read_sample_metadata(args.main)
    model, checkpoint, selection, config, fit = load_selected_model(args.selection, metadata)
    table, support, details = predict_test_targets(model, metadata)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = support.groupby("sample")["n_baseline_cells"].agg(n_cell_types="size", n_baseline_cells="sum")
    manifest = {
        "selection_file": str(args.selection.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": file_sha256(checkpoint / "model.pt"),
        "selected_lambda": selection["selected_lambda"],
        "config": config,
        "fit": fit,
        "prediction_wall_seconds": time.perf_counter() - start,
        "prediction_accelerator": "cpu",
        "gpu_memory_bytes": None,
        "n_prediction_rows": len(table),
        "prediction_batch_size": PREDICTION_BATCH_SIZE,
        "test_metadata_used": ["split", "sample", "donor", "day"],
        "target_counts_used": False,
        "test_scores_computed": False,
        "target_support": summary.reset_index().to_dict(orient="records"),
        "targets": details,
    }
    with TemporaryDirectory(dir=args.output) as staging:
        files = Path(staging)
        table.to_csv(files / "test_predictions.csv.gz", index=False)
        support.to_csv(files / "test_prediction_support.csv", index=False)
        (files / "test_predictions.metadata.json").write_text(json.dumps(manifest, indent=2) + "\n")
        for name in ("test_predictions.csv.gz", "test_prediction_support.csv", "test_predictions.metadata.json"):
            (files / name).replace(args.output / name)
    print(f"Wrote {len(table):,} rows for {len(summary)} held-out visits to {args.output}")
    print(summary.to_string())


if __name__ == "__main__":
    main()
