"""Fit LMrVI on main.h5ad training samples and choose lambda on validation visits."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("JAX_PLATFORMS", "cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-cells", type=int, default=5)
    parser.add_argument("--lambdas", nargs="+", type=float, default=[0.1, 1, 10])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/lmrvi_improvement/main_validation")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.min_cells) < 1:
        parser.error("epochs, batch size, and minimum cell count must be positive.")

    import json
    import numpy as np
    import pandas as pd

    from lmrvi.data import validate_training_data
    from lmrvi.experiments import fit_model
    from lmrvi.validation import evaluate_validation, read_main_splits

    penalties = sorted(set(args.lambdas))
    if not np.isfinite(penalties).all() or min(penalties) < 0:
        raise ValueError("Every candidate lambda must be finite and nonnegative.")
    args.output.mkdir(parents=True, exist_ok=True)
    train, validation = read_main_splits(ROOT / "main.h5ad")
    validate_training_data(train)
    print(f"Training cells: {train.n_obs:,}. Validation cells: {validation.n_obs:,}.", flush=True)

    results = []
    visit_metrics = [
        "level_pearson", "change_pearson", "persistence_level_pearson",
        "change_mae", "persistence_change_mae",
    ]
    for penalty in penalties:
        run_dir = args.output / f"lambda_{penalty:g}_epochs_{args.epochs}_seed_{args.seed}_batch_{args.batch_size}"
        print(f"Training lambda={penalty:g} for {args.epochs} epochs.", flush=True)
        model = fit_model(
            train, run_dir, epochs=args.epochs, seed=args.seed,
            batch_size=args.batch_size, specific_penalty=penalty, baseline_day="D-1",
        )
        results_for_penalty = evaluate_validation(model, validation, min_cells=args.min_cells)
        results_for_penalty.insert(0, "lambda", penalty)
        results_for_penalty.to_csv(run_dir / f"validation_cell_types_min{args.min_cells}.csv", index=False)
        results.append(results_for_penalty)
        del model

        details = pd.concat(results, ignore_index=True)
        by_visit = details.groupby(["lambda", "donor", "day"], as_index=False)[visit_metrics].mean()
        per_visit_counts = details.groupby(["lambda", "donor", "day"], as_index=False).size()
        by_visit = by_visit.merge(per_visit_counts.rename(columns={"size": "n_cell_types"}))
        summary = by_visit.groupby("lambda", as_index=False)[visit_metrics].mean()
        for name, table in (("cell_types", details), ("visits", by_visit), ("summary", summary)):
            table.to_csv(args.output / f"validation_{name}_min{args.min_cells}.csv", index=False)
        print(summary.to_string(index=False), flush=True)

    support = details.groupby(["donor", "day", "cell_type"])["lambda"].nunique()
    if (support != len(penalties)).any() or not np.isfinite(details["level_pearson"]).all():
        raise ValueError("Cannot select lambda with unequal support or undefined expression correlations.")
    ordered = summary.sort_values(["level_pearson", "lambda"], ascending=[False, True])
    selected = float(ordered.iloc[0]["lambda"])
    settings = {
        "selected_lambda": selected, "candidates": penalties, "epochs": args.epochs,
        "seed": args.seed, "batch_size": args.batch_size, "min_cells_each_visit": args.min_cells,
        "n_train_cells": train.n_obs, "n_validation_cells": validation.n_obs,
        "selection_metric": "Pearson correlation across genes, averaged equally over cell types within each visit then equally over validation visits",
        "tie_break": "smaller lambda", "training_split": "train", "evaluation_split": "val",
    }
    (args.output / "selection.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Selected lambda={selected:g} on validation expression correlation.", flush=True)


if __name__ == "__main__":
    main()
