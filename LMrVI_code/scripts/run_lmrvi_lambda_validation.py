"""Compare three nearby LMrVI penalties across two matched validation seeds."""

import argparse
import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("JAX_PLATFORMS", "cpu")

PENALTIES = (0.1, 0.3, 1.0)
SEEDS = (0, 1)
EPOCHS = 25
BATCH_SIZE = 512
MIN_CELLS = 5
METRICS = [
    "level_pearson", "change_pearson", "persistence_level_pearson",
    "change_mae", "persistence_change_mae",
]


def reused_scores(path, expected_fingerprint, penalty, n_train):
    """Read compatible prior scores without writing to the earlier sweep."""
    import pandas as pd

    from lmrvi.data import file_sha256
    from lmrvi.experiments import _RUNNER_BEFORE_ABLATION, _RUNNER_BEFORE_HISTORY_FIX

    config = json.loads((path / "config.json").read_text())
    expected = {
        "model": "LMrVI", "training_fingerprint": expected_fingerprint,
        "scvi_tools": version("scvi-tools"), "jax": version("jax"),
        "accelerator": "cpu", "epochs": EPOCHS, "seed": 0, "batch_size": BATCH_SIZE,
        "specific_penalty": penalty, "baseline_day": "D-1", "n_train_cells": n_train,
    }
    summary = json.loads((path / "fit_summary.json").read_text())
    source = ROOT / "lmrvi"
    current_runner = file_sha256(source / "experiments.py")
    model_files = "".join(file_sha256(source / name) for name in ("model.py", "_module.py"))
    compatible_hashes = {
        hashlib.sha256((model_files + runner_hash).encode()).hexdigest()
        for runner_hash in (current_runner, _RUNNER_BEFORE_HISTORY_FIX, _RUNNER_BEFORE_ABLATION)
    }
    if (any(config.get(key) != value for key, value in expected.items())
            or config["implementation_sha256"] not in compatible_hashes
            or summary["epochs_completed"] != EPOCHS):
        raise ValueError(f"Prior fit differs from the matched sweep at {path}.")
    table = pd.read_csv(path / f"validation_cell_types_min{MIN_CELLS}.csv")
    if not table["lambda"].eq(penalty).all():
        raise ValueError(f"Prior validation table contains a different penalty at {path}.")
    return table.drop(columns="lambda")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/lmrvi_lambda_tuning/validation")
    args = parser.parse_args()

    import numpy as np
    import pandas as pd

    from lmrvi.data import training_fingerprint
    from lmrvi.experiments import fit_model
    from lmrvi.validation import evaluate_validation, read_main_splits

    args.output.mkdir(parents=True, exist_ok=True)
    train, validation = read_main_splits(ROOT / "main.h5ad")
    train_hash = training_fingerprint(train)
    print(f"Training cells: {train.n_obs:,}. Validation cells: {validation.n_obs:,}.", flush=True)
    previous_root = ROOT / "outputs/lmrvi_improvement/main_validation"
    all_scores = []
    provenance = []

    for seed in SEEDS:
        for penalty in PENALTIES:
            name = f"lambda_{penalty:g}_epochs_{EPOCHS}_seed_{seed}_batch_{BATCH_SIZE}"
            previous = previous_root / name
            from_previous = seed == 0 and penalty in (0.1, 1.0) and all(
                (previous / file).is_file()
                for file in ("config.json", "fit_summary.json", f"validation_cell_types_min{MIN_CELLS}.csv")
            )
            run_dir = previous if from_previous else args.output / name
            print(f"Seed {seed}, lambda {penalty:g}: {'reading prior scores' if from_previous else 'fit and score'}", flush=True)
            if from_previous:
                scores = reused_scores(run_dir, train_hash, penalty, train.n_obs)
            else:
                model = fit_model(train, run_dir, epochs=EPOCHS, seed=seed, batch_size=BATCH_SIZE,
                                  specific_penalty=penalty)
                scores = evaluate_validation(model, validation, min_cells=MIN_CELLS)
                scores.to_csv(run_dir / f"validation_cell_types_min{MIN_CELLS}.csv", index=False)
                del model
            scores.insert(0, "lambda", penalty)
            scores.insert(0, "seed", seed)
            all_scores.append(scores)
            provenance.append({"seed": seed, "lambda": penalty, "run_dir": str(run_dir),
                               "reused_prior_scores": from_previous})

            details = pd.concat(all_scores, ignore_index=True)
            visit_keys = ["seed", "lambda", "donor", "day"]
            visits = details.groupby(visit_keys)[METRICS].mean()
            visits["n_cell_types"] = details.groupby(visit_keys).size()
            visits = visits.reset_index()
            by_seed = visits.groupby(["seed", "lambda"], as_index=False)[METRICS].mean()
            for label, table in (("cell_types", details), ("visits", visits), ("by_seed", by_seed)):
                table.to_csv(args.output / f"{label}.csv", index=False)
            print(by_seed.to_string(index=False), flush=True)

    unit_keys = ["donor", "day", "cell_type"]
    if details.duplicated(["seed", "lambda", *unit_keys]).any():
        raise ValueError("Duplicate prediction scores would alter the comparison weights.")
    support = details.groupby(unit_keys).size()
    if not support.eq(len(SEEDS) * len(PENALTIES)).all() or not np.isfinite(details[METRICS]).all().all():
        raise ValueError("Cannot select lambda with unmatched support or non-finite scores.")
    counts = details.groupby(unit_keys)[["n_baseline_cells", "n_validation_cells"]]
    persistence = details.groupby(unit_keys)[["persistence_level_pearson", "persistence_change_mae"]]
    # The earlier sweep used a dot product; current Pearson uses elementwise
    # arithmetic, so allow for small rounding differences in saved float32 scores.
    if (not counts.nunique().eq(1).all().all()
            or not np.allclose(persistence.min(), persistence.max(), atol=5e-7, rtol=0)):
        raise ValueError("Candidate scores have differing observed cell counts or baseline metrics.")

    grouped = by_seed.groupby("lambda")
    results = grouped[METRICS].mean().add_prefix("mean_")
    for metric in ("level_pearson", "change_pearson"):
        results[f"sd_{metric}"] = grouped[metric].std()
    results["n_seeds"] = grouped.size()
    results = results.reset_index()
    results.to_csv(args.output / "summary.csv", index=False)
    selected = float(results.sort_values(["mean_level_pearson", "lambda"], ascending=[False, True]).iloc[0]["lambda"])
    settings = {
        "validation_winner": selected, "lambdas": PENALTIES, "seeds": SEEDS,
        "epochs": EPOCHS, "batch_size": BATCH_SIZE, "min_cells_each_visit": MIN_CELLS,
        "selection_metric": "Mean level Pearson with equal cell-type weights within visits, then equal visit and seed weights",
        "n_train_cells": train.n_obs, "n_validation_cells": validation.n_obs,
        "fits": provenance,
    }
    (args.output / "selection.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(results.to_string(index=False), flush=True)
    print(f"Validation winner: lambda={selected:g}.", flush=True)


if __name__ == "__main__":
    main()
