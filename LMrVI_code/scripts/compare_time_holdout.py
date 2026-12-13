"""Compare continuous-time LMrVI with simple references on held-out interior days.

For each held-out day (hidden for every donor), score per donor x cell type:
  model         linear-time LMrVI prediction (baseline cells moved to the target time)
  no_change     the donor's observed baseline profile
  interpolate   time-weighted mix of the donor's nearest observed visits before and after
All methods are scored on the same donor x cell-type profiles.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("JAX_PLATFORMS", "cpu")

from lmrvi.experiments import fit_model  # noqa: E402
from lmrvi.model import _day_time_mapping  # noqa: E402
from lmrvi.validation import _pearson, _profiles, read_interior_day_split  # noqa: E402

LIB = 10_000


def score(pred, pred_change, obs, obs_change):
    # obs_change uses one half of the donor's baseline cells and pred_change the
    # other half (or the model's own decoded baseline), so the two changes share no noise.
    return {
        "level_pearson": _pearson(pred, obs),
        "level_mae": float(np.abs(pred - obs).mean()),
        "change_pearson": _pearson(pred_change, obs_change),
    }


def run_day(args, day):
    train, targets, elapsed = read_interior_day_split(args.main, day, baseline_day=args.baseline_day)
    out = args.output / f"{args.tag}_{day}_seed{args.seed}"
    saved = out / f"epoch_{args.epochs:03d}" / "model"
    if args.load_saved and (out / "fit_summary.json").exists() and saved.exists():
        # Load a finished fit directly; for runs trained before the walk-penalty code
        # was added (walk penalty 0, so the model is unchanged).
        from lmrvi.model import LMrVI
        print(f"Loading saved fit {saved}", flush=True)
        model = LMrVI.load(str(saved), adata=None, accelerator="cpu")
    else:
      model = fit_model(
        train, out, epochs=args.epochs, seed=args.seed, batch_size=args.batch_size,
        specific_penalty=args.specific_penalty, baseline_day=args.baseline_day,
        time_mode=args.time_mode, temporal_penalty=args.temporal_penalty,
        walk_penalty=args.walk_penalty,
    )
    times = _day_time_mapping(train.obs, "day", None)
    t_target = times[args.baseline_day] + elapsed
    rows = []
    for donor in sorted(targets.obs["donor"].astype(str).unique()):
        tobs = train.obs[train.obs["donor"].astype(str).eq(donor)]
        donor_days = pd.unique(tobs["day"].astype(str))
        before = [d for d in donor_days if times[d] < t_target]
        after = [d for d in donor_days if times[d] > t_target]
        if not before or not after:
            continue
        d0 = max(before, key=times.get)
        d1 = min(after, key=times.get)
        w = (t_target - times[d0]) / (times[d1] - times[d0])
        prof = {}
        for d in {args.baseline_day, d0, d1}:
            m = (train.obs["donor"].astype(str).eq(donor) & train.obs["day"].astype(str).eq(d)).to_numpy()
            prof[d] = _profiles(train[m], LIB)
        m = np.flatnonzero((train.obs["donor"].astype(str).eq(donor)
                            & train.obs["day"].astype(str).eq(args.baseline_day)).to_numpy())
        half = np.random.default_rng(0).permutation(len(m))
        base_a, n_a = _profiles(train[m[half[::2]]], LIB)   # used for the observed change
        base_b, n_b = _profiles(train[m[half[1::2]]], LIB)  # used by the reference predictions
        observed, obs_n = _profiles(targets[targets.obs["donor"].astype(str).eq(donor).to_numpy()], LIB)
        predicted = model.predict_heldout(donor, day, library_size=LIB, batch_size=256, elapsed_days=elapsed)
        blended = (model.predict_heldout(donor, day, library_size=LIB, batch_size=256,
                                         elapsed_days=elapsed, blend_specific=True)
                   if args.blend_specific else None)
        anchored = {}
        if args.anchor:
            # Option 2: move the donor's own cells from the neighbouring visits to the target.
            base_rows = m[half[1::2]]  # baseline anchor uses only the reference half
            for d in (d0, d1):
                anchored[d] = model.predict_heldout(
                    donor, day, library_size=LIB, batch_size=256, elapsed_days=elapsed,
                    blend_specific=True, anchor_day=d,
                    baseline_indices=base_rows if d == args.baseline_day else None)
        for ct in observed.index:
            counts = [obs_n.get(ct, 0), n_a.get(ct, 0), n_b.get(ct, 0)] + [prof[d][1].get(ct, 0) for d in prof]
            if min(counts) < args.min_cells:
                continue
            y = observed.loc[ct].to_numpy()
            base = prof[args.baseline_day][0].loc[ct].to_numpy()
            y_change = y - base_a.loc[ct].to_numpy()
            ref_base = base_b.loc[ct].to_numpy()
            # If a neighbour is the baseline day, use only the reference half of its cells.
            near = {d: (base_b if d == args.baseline_day else prof[d][0]).loc[ct].to_numpy() for d in (d0, d1)}
            interp = (1 - w) * near[d0] + w * near[d1]
            p = predicted[predicted["cell_type"].eq(ct)].set_index("gene").loc[targets.var_names]
            variants = [("model", p)]
            if blended is not None:
                variants.append(("model_blend", blended[blended["cell_type"].eq(ct)].set_index("gene").loc[targets.var_names]))
            extra = []
            for name, q in variants:  # Option 1: observed baseline + model's predicted change
                change = q["predicted_change"].to_numpy()
                extra.append((name + "_delta", base + change, change))
            if anchored:
                obs_anchor = {d: (base_b if d == args.baseline_day else prof[d][0]).loc[ct].to_numpy() for d in (d0, d1)}
                moved = {}
                for d, q in anchored.items():
                    q = q[q["cell_type"].eq(ct)].set_index("gene").loc[targets.var_names]
                    moved[d] = obs_anchor[d] + q["predicted_change"].to_numpy()
                level = (1 - w) * moved[d0] + w * moved[d1]
                extra.append(("model_anchor", level, level - ref_base))
            for method, pred, pred_change in (
                *extra,
                *((name, q["predicted_expression"].to_numpy(), q["predicted_change"].to_numpy()) for name, q in variants),
                ("no_change", base, np.zeros_like(base)),
                ("interpolate", interp, interp - ref_base),
            ):
                rows.append({"day": day, "donor": donor, "cell_type": ct, "method": method,
                             "neighbours": f"{d0}-{d1}", **score(pred, pred_change, y, y_change)})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main", type=Path, default=ROOT / "main.h5ad")
    p.add_argument("--days", nargs="+", default=["D3", "D7", "D10", "D14"])
    p.add_argument("--baseline-day", default="D-1")
    p.add_argument("--time-mode", default="linear")
    p.add_argument("--temporal-penalty", type=float, default=0.0)
    p.add_argument("--tag", default="linear")
    p.add_argument("--walk-penalty", type=float, default=0.0,
                   help="Random-walk penalty on each patient's c across consecutive visits.")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--specific-penalty", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--load-saved", action="store_true",
                   help="Load an existing finished fit without the code-fingerprint check.")
    p.add_argument("--anchor", action="store_true",
                   help="Also score predictions that move the donor's neighbouring-visit cells to the target.")
    p.add_argument("--blend-specific", action="store_true",
                   help="Also score predictions that blend the donor's own c from neighbouring visits.")
    p.add_argument("--min-cells", type=int, default=5)
    p.add_argument("--output", type=Path, default=ROOT / "outputs/time_compare")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    table = pd.concat([run_day(args, d) for d in args.days], ignore_index=True)
    table.to_csv(args.output / f"{args.tag}_seed{args.seed}_scores.csv", index=False)
    # Average within donor first, then across donors, per day.
    summary = (table.groupby(["day", "method", "donor"])[["level_pearson", "level_mae", "change_pearson"]]
               .mean().groupby(["day", "method"]).mean())
    print(summary.round(4).to_string())
    (args.output / f"{args.tag}_seed{args.seed}_summary.json").write_text(
        summary.reset_index().to_json(orient="records", indent=2))


if __name__ == "__main__":
    main()
