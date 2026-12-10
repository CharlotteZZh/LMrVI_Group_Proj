"""Export the selected LMrVI model's scores for all main training cells."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("JAX_PLATFORMS", "cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/lmrvi_final/main")
    parser.add_argument(
        "--reference-mask", type=Path,
        help="Use Person A's labelled vanilla-MrVI NetCDF mask, if supplied.",
    )
    parser.add_argument("--score-batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.score_batch_size < 1:
        parser.error("--score-batch-size must be positive.")

    import numpy as np
    import pandas as pd
    import xarray as xr

    from lmrvi import LMrVI
    from lmrvi.data import file_sha256, reference_admissibility_mask, training_fingerprint
    from lmrvi.experiments import fit_model
    from lmrvi.validation import read_main_splits

    validation_dir = ROOT / "outputs/lmrvi_improvement/main_validation"
    selected = json.loads((validation_dir / "selection.json").read_text())
    penalty, epochs = float(selected["selected_lambda"]), selected["epochs"]
    seed, batch_size = selected["seed"], selected["batch_size"]
    run_name = f"lambda_{penalty:g}_epochs_{epochs}_seed_{seed}_batch_{batch_size}"
    selected_run = validation_dir / run_name
    model_path = selected_run / f"epoch_{epochs:03d}" / "model"
    config = json.loads((selected_run / "config.json").read_text())
    if config["n_train_cells"] != selected["n_train_cells"] or config["specific_penalty"] != penalty:
        raise ValueError("The checkpoint and validation selection disagree.")

    started = time.perf_counter()
    train, validation = read_main_splits(ROOT / "main.h5ad")
    del validation
    fingerprint = training_fingerprint(train)
    if fingerprint != config["training_fingerprint"]:
        raise ValueError("The selected checkpoint was fitted on different training data.")
    args.output.mkdir(parents=True, exist_ok=True)
    samples = np.sort(train.obs["sample"].astype(str).unique())
    if args.reference_mask is None:
        ref_run = args.output / "vanilla_reference"
        reference_path = ref_run / f"epoch_{epochs:03d}" / "model"
        if not (ref_run / "fit_summary.json").is_file():
            reference = fit_model(
                train, ref_run, epochs=epochs, seed=seed, batch_size=batch_size, vanilla=True,
            )
            del reference
        ref_config = json.loads((ref_run / "config.json").read_text())
        if ref_config["model"] != "MRVI" or ref_config["training_fingerprint"] != fingerprint:
            raise ValueError("The vanilla reference was fitted on different training data.")
        mask_path = args.output / "vanilla_main_admissibility.nc"
        mask = reference_admissibility_mask(
            reference_path, train, samples, mask_path, batch_size=1024,
        )
        mask_source = "Local vanilla MrVI fit on the same main training cells"
    else:
        mask_path = args.reference_mask.resolve()
        with xr.open_dataset(mask_path) as dataset:
            mask = dataset["is_admissible"].load()
        mask_source = "Provided vanilla MrVI reference mask"
    del train

    score_path = args.output / "main_split.csv"
    score_metadata = score_path.with_suffix(".csv.metadata.json")
    model_sha = file_sha256(model_path / "model.pt")
    mask_sha = file_sha256(mask_path)
    score_key = f"vanilla mask SHA-256 {mask_sha}; LMrVI checkpoint SHA-256 {model_sha}"
    if (score_path.is_file() and score_metadata.is_file()
            and json.loads(score_metadata.read_text()).get("admissibility_label") == score_key):
        print(f"Reusing scores from {score_path}", flush=True)
        scores = pd.read_csv(score_path, dtype={"cell_id": str})
        summary = args.output / "main_run.json"
        if (summary.is_file()
                and json.loads(summary.read_text()).get("score_key") == score_key
                and len(scores) == config["n_train_cells"] and scores["cell_id"].is_unique):
            return
    else:
        model = LMrVI.load(str(model_path), accelerator="cpu")
        if (not model.adata.obs["split"].eq("train").all()
                or model.specific_penalty_ != penalty or model.disable_specific_):
            raise ValueError("The final checkpoint must be a full LMrVI model fitted on the training split.")
        print(f"Scoring {model.adata.n_obs:,} main training cells", flush=True)
        scores = model.decompose(
            admissibility_mask=mask, mask_label=score_key,
            batch_size=args.score_batch_size, output_path=score_path,
        )

    fraction = scores[["share_patient", "share_time", "share_specific"]].dropna()
    raw = scores[["var_patient", "var_time", "var_specific"]].dropna()
    if len(scores) != config["n_train_cells"] or not scores["cell_id"].is_unique:
        raise ValueError("Expected a unique score row for every main training cell.")
    if raw.empty or not np.isfinite(raw.to_numpy()).all() or (raw < 0).any().any():
        raise ValueError("The main score table contains invalid component variances.")
    if fraction.empty or not np.allclose(fraction.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Defined component shares must sum to one.")
    runtime = json.loads((selected_run / "fit_summary.json").read_text())
    summary = {
        "checkpoint": str(model_path.relative_to(ROOT)),
        "checkpoint_reused": True,
        "settings": config,
        "training_seconds": runtime["training_seconds"],
        "gpu_memory_mib": None,
        "device": "CPU",
        "elapsed_mask_and_scoring_seconds": time.perf_counter() - started,
        "n_rows": len(scores),
        "n_scored": len(raw),
        "n_with_shares": len(fraction),
        "mask_source": mask_source,
        "mask_path": str(mask_path),
        "mask_sha256": mask_sha,
        "score_key": score_key,
    }
    (args.output / "main_run.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {len(scores):,} score rows; {len(raw):,} have defined variances", flush=True)


if __name__ == "__main__":
    main()
