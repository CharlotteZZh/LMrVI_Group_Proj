"""Order-aware LMrVI on the synthetic benchmark: does using visit order help?

Usage (from the project root folder, with lmrvi-env active; run run_lmrvi_improved.py first):
    python 2_lmrvi/scripts/run_lmrvi_ordered.py

Same setup as the final model (lambda = 1, 25 epochs, batch 512, seeds 0-2, the vanilla MrVI
admissibility mask, centered scoring), with visit order added through two penalties that
use elapsed time between visits (obs["day_num"]):
  walk    random-walk penalty on each donor's c across consecutive visits (walk_penalty)
  smooth  smoothness penalty on the shared visit effect b across visits (temporal_penalty)

Variants (all lambda = 1):
  discrete        no order information (the final model, refitted with the current code)
  walk10          walk_penalty = 10
  smooth1         temporal_penalty = 1
  walk10_smooth1  both
  smooth1_c0      smooth1 without the donor-by-visit term c (ablation)

smooth1 was selected as the final model (run_lmrvi_improved_main.py).

Writes 2_lmrvi/outputs/ordered/ (fits, per-seed split tables) and
results/tables/lmrvi_ordered_metrics.csv (per seed and 3-seed average).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # 2_lmrvi/
PROJECT = ROOT.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import anndata as ad  # noqa: E402
import pandas as pd  # noqa: E402

from lmrvi.data import prepare_training_data  # noqa: E402
from lmrvi.experiments import fit_model  # noqa: E402
from lmrvi.recovery import score_recovery  # noqa: E402
from run_lmrvi_improved import BATCH, EPOCHS, OUT as IMPROVED, SEEDS, centered_scores, mrvi_mask  # noqa: E402

OUT = ROOT / "outputs" / "ordered"
LAMBDA = 1.0
VARIANTS = {
    "discrete": {},
    "walk10": {"walk_penalty": 10.0, "time_key": "day_num"},
    "smooth1": {"temporal_penalty": 1.0, "time_key": "day_num"},
    "walk10_smooth1": {"walk_penalty": 10.0, "temporal_penalty": 1.0, "time_key": "day_num"},
    # c = 0 ablation of the selected order-aware model (smooth1), for the evaluation
    "smooth1_c0": {"temporal_penalty": 1.0, "time_key": "day_num", "disable_specific": True},
}
VARS = ["var_patient", "var_time", "var_specific"]


def main() -> None:
    truth = ad.read_h5ad(PROJECT / "data" / "synth.h5ad", backed="r")
    masks = {ds: mrvi_mask(ds) for ds in ("synth", "null")}
    data = {ds: prepare_training_data(PROJECT / "data" / f"{ds}.h5ad", IMPROVED / ds / "train.h5ad",
                                      baseline_day="V1") for ds in ("synth", "null")}
    rows, kept = [], {}
    for name, options in VARIANTS.items():
        for seed in SEEDS:
            tables = {}
            for ds in ("synth", "null"):
                run_dir = OUT / ds / f"{name}_seed{seed}"
                path = run_dir / "split_centered.csv"
                if not path.is_file():
                    model = fit_model(data[ds], run_dir, epochs=EPOCHS, seed=seed, batch_size=BATCH,
                                      specific_penalty=LAMBDA, baseline_day="V1", **options)
                    centered_scores(model, masks[ds]).to_csv(path, index=False)
                tables[ds] = pd.read_csv(path, dtype={"cell_id": str})
                kept.setdefault((name, ds), []).append(tables[ds].set_index("cell_id")[VARS])
                print(f"done: {name} seed {seed} {ds}", flush=True)
            rows.append(score_recovery(truth, tables["synth"], tables["null"]).assign(model=name, seed=str(seed)))
        avg = {ds: (sum(kept[name, ds]) / len(kept[name, ds])).reset_index() for ds in ("synth", "null")}
        rows.append(score_recovery(truth, avg["synth"], avg["null"]).assign(model=name, seed="avg"))
    metrics = pd.concat(rows, ignore_index=True)
    metrics.to_csv(PROJECT / "results" / "tables" / "lmrvi_ordered_metrics.csv", index=False)
    show = metrics.pivot_table(index=["model", "seed"], columns="component",
                               values=["matched_auroc", "untouched_false_positive_rate"])
    print(show.round(3).to_string())


if __name__ == "__main__":
    main()
