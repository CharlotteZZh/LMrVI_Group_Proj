"""Evaluate linear-time LMrVI on one interior visit held out across all donors."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("JAX_PLATFORMS", "cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, default=ROOT / "main.h5ad")
    parser.add_argument("--holdout-day", default="D14")
    parser.add_argument("--baseline-day", default="D-1")
    parser.add_argument("--time-key", help="Numeric day column for visit labels that do not encode time.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--specific-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-cells", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/lmrvi_time_holdout")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.min_cells) < 1:
        parser.error("epochs, batch size, and minimum cell count must be positive.")

    from lmrvi.experiments import fit_model
    from lmrvi.validation import evaluate_validation, read_interior_day_split

    train, targets, elapsed_days = read_interior_day_split(
        args.main, args.holdout_day, baseline_day=args.baseline_day, time_key=args.time_key,
    )
    print(f"Holding out {targets.n_obs:,} {args.holdout_day} cells across "
          f"{targets.obs['donor'].nunique()} donors.", flush=True)
    model = fit_model(
        train, args.output, epochs=args.epochs, seed=args.seed, batch_size=args.batch_size,
        specific_penalty=args.specific_penalty, baseline_day=args.baseline_day,
        time_mode="linear", time_key=args.time_key,
    )
    scores = evaluate_validation(model, targets, min_cells=args.min_cells, elapsed_days=elapsed_days)
    metrics = [
        "level_pearson", "persistence_level_pearson", "change_pearson",
        "change_mae", "persistence_change_mae",
    ]
    donor_scores = scores.groupby("donor")[metrics].mean()
    scores.to_csv(args.output / "holdout_cell_types.csv", index=False)
    donor_scores.to_csv(args.output / "holdout_donors.csv")
    summary = {
        "holdout_day": args.holdout_day,
        "elapsed_days": elapsed_days,
        "training_cells": train.n_obs,
        "holdout_cells": targets.n_obs,
        "holdout_donors": len(donor_scores),
        "scored_donor_cell_types": len(scores),
        "min_cells_per_profile": args.min_cells,
        "input_gene_panel": "Supplied features are reused and may have been selected using the held-out day.",
        "mean_metrics": json.loads(donor_scores.mean().to_json()),
    }
    (args.output / "holdout_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(donor_scores.mean().to_string(), flush=True)


if __name__ == "__main__":
    main()
