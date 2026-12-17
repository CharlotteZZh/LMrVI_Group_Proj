"""Fit and score the paired LMrVI synthetic and null recovery runs."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("JAX_PLATFORMS", "cpu")

DATASETS = ("synth", "null")
EPOCHS = (25, 50)
BASELINE = "V1"
TRAIN_BATCH_SIZE = 512


def checkpoint(directory: Path, model: str, epoch: int) -> Path:
    return directory / model / f"epoch_{epoch:03d}" / "model"


def score_path(directory: Path, epoch: int) -> Path:
    return directory / f"scores_epoch_{epoch:03d}.csv"


def prepare_dataset(dataset: str, directory: Path):
    from lmrvi.data import prepare_training_data

    return prepare_training_data(
        ROOT / f"{dataset}.h5ad", directory / "train.h5ad", baseline_day=BASELINE
    )


def fit_dataset(adata, directory: Path) -> None:
    from lmrvi.experiments import fit_model

    fit_model(
        adata, directory / "lmrvi", epochs=max(EPOCHS), save_epochs=EPOCHS[:-1],
        batch_size=TRAIN_BATCH_SIZE, specific_penalty=1.0, baseline_day=BASELINE,
    )
    fit_model(
        adata, directory / "vanilla", epochs=min(EPOCHS),
        batch_size=TRAIN_BATCH_SIZE, vanilla=True, baseline_day=BASELINE,
    )


def validate_fit(adata, directory: Path, name: str, epochs: tuple[int, ...]) -> None:
    from lmrvi.data import training_fingerprint

    run = directory / name
    if not (run / "fit_summary.json").is_file():
        raise FileNotFoundError(f"Training must finish first: {run}")
    config = json.loads((run / "config.json").read_text())
    if config["training_fingerprint"] != training_fingerprint(adata):
        raise ValueError(f"The fitted data differ from the prepared data at {run}")
    for epoch in epochs:
        model_dir = checkpoint(directory, name, epoch)
        if not all((model_dir / file).is_file() for file in ("model.pt", "adata.h5ad")):
            raise FileNotFoundError(f"Incomplete checkpoint: {model_dir}")


def score_dataset(adata, directory: Path, *, batch_size: int) -> None:
    from lmrvi.data import file_sha256, reference_admissibility_mask
    from lmrvi.model import LMrVI

    validate_fit(adata, directory, "vanilla", (min(EPOCHS),))
    validate_fit(adata, directory, "lmrvi", EPOCHS)
    reference = checkpoint(directory, "vanilla", min(EPOCHS))
    mask_file = directory / "vanilla_admissibility.nc"
    sample_names = sorted(adata.obs["sample"].astype(str).unique())
    mask = reference_admissibility_mask(
        reference, adata, sample_names, mask_file, batch_size=128,
    )
    mask_sha = file_sha256(mask_file)

    for epoch in EPOCHS:
        model_dir = checkpoint(directory, "lmrvi", epoch)
        output = score_path(directory, epoch)
        metadata = output.with_suffix(".csv.metadata.json")
        model_sha = file_sha256(model_dir / "model.pt")
        source = f"{mask_file} (SHA-256 {mask_sha}); model SHA-256 {model_sha}"
        if output.is_file() and metadata.is_file():
            if json.loads(metadata.read_text()).get("admissibility_label") == source:
                print(f"Reusing {output}", flush=True)
                continue

        print(f"Scoring {directory.name} at epoch {epoch}", flush=True)
        model = LMrVI.load(str(model_dir), accelerator="cpu")
        scores = model.decompose(
            admissibility_mask=mask, mask_label=source, batch_size=batch_size,
            output_path=output,
        )
        n_scored = scores["var_patient"].notna().sum()
        print(f"Scored {n_scored:,}/{len(scores):,} cells at epoch {epoch}", flush=True)


def summarize(output: Path) -> None:
    import anndata as ad
    import pandas as pd

    from lmrvi.recovery import score_recovery

    truth = ad.read_h5ad(output / "synth" / "train.h5ad", backed="r")
    try:
        tables = []
        for epoch in EPOCHS:
            synthetic, null = [
                pd.read_csv(score_path(output / dataset, epoch), dtype={"cell_id": str})
                for dataset in DATASETS
            ]
            scores = score_recovery(truth, synthetic, null)
            scores.insert(0, "epoch", epoch)
            tables.append(scores)
    finally:
        truth.file.close()
    summary = pd.concat(tables, ignore_index=True)
    path = output / "recovery_summary.csv"
    summary.to_csv(path, index=False)
    columns = ["epoch", "component", "matched_auroc", "untouched_false_positive_rate"]
    print(summary[columns].to_string(index=False), flush=True)
    print(f"Saved {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    parser.add_argument("--stage", choices=("fit", "score", "all"), default="all")
    parser.add_argument("--score-batch-size", type=int, default=128)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/lmrvi_improvement/recovery")
    args = parser.parse_args()
    if args.score_batch_size < 1:
        parser.error("--score-batch-size must be positive")

    datasets = DATASETS if args.dataset == "all" else (args.dataset,)
    for dataset in datasets:
        directory = args.output / dataset
        adata = prepare_dataset(dataset, directory)
        if args.stage in ("fit", "all"):
            fit_dataset(adata, directory)
        if args.stage in ("score", "all"):
            score_dataset(adata, directory, batch_size=args.score_batch_size)

    if args.stage in ("score", "all") and all(
        score_path(args.output / dataset, epoch).is_file()
        for dataset in DATASETS for epoch in EPOCHS
    ):
        summarize(args.output)


if __name__ == "__main__":
    main()
