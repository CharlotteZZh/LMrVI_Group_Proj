"""Generate a training-only UMAP and aligned LMrVI component share panels."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

SHARES = {
    "share_patient": "Donor (a)",
    "share_time": "Shared day (b)",
    "share_specific": "Donor-by-day (c)",
}
SEED = 0
N_NEIGHBORS = 15
MIN_DIST = 0.3


def embed(selection_path: Path, output: Path, checkpoint: Path | None) -> None:
    import numpy as np
    import pandas as pd
    import umap

    from lmrvi import LMrVI
    from lmrvi.data import file_sha256

    settings = json.loads(selection_path.read_text())
    penalty = float(settings["selected_lambda"])
    epochs = int(settings["epochs"])
    if checkpoint is None:
        run = f"lambda_{penalty:g}_epochs_{epochs}_seed_{settings['seed']}_batch_{settings['batch_size']}"
        checkpoint = selection_path.parent / run / f"epoch_{epochs:03d}" / "model"
    checkpoint = checkpoint.resolve()
    print(f"Loading selected checkpoint: {checkpoint}", flush=True)
    model = LMrVI.load(str(checkpoint), accelerator="cpu")
    obs = model.adata.obs
    if (not obs["split"].eq("train").all() or not obs.index.is_unique
            or len(obs) != settings["n_train_cells"] or model.specific_penalty_ != penalty
            or model.disable_specific_):
        raise ValueError("The model must be the corresponding full LMrVI training-only fit.")

    started = time.perf_counter()
    latent = model.get_latent_representation(use_mean=True, give_z=False, batch_size=512)
    if latent.shape[0] != len(obs) or not np.isfinite(latent).all():
        raise ValueError("Expected finite posterior mean u for every training cell.")
    print(f"Embedding {len(obs):,} training cells from posterior mean u.", flush=True)
    coordinates = umap.UMAP(
        n_components=2,
        n_neighbors=N_NEIGHBORS,
        min_dist=MIN_DIST,
        metric="euclidean",
        random_state=SEED,
        n_jobs=1,
        low_memory=True,
        force_approximation_algorithm=True,
        compatibility_layout=True,
    ).fit_transform(latent)
    if coordinates.shape != (len(obs), 2) or not np.isfinite(coordinates).all():
        raise ValueError("UMAP did not return finite coordinates for all training cells.")
    frame = pd.DataFrame(coordinates, index=obs.index.rename("cell_id"), columns=["UMAP1", "UMAP2"])
    frame.to_csv(output / "main_umap_coordinates.csv")
    manifest = {
        "checkpoint": os.path.relpath(checkpoint, ROOT),
        "model_sha256": file_sha256(checkpoint / "model.pt"),
        "lambda": penalty,
        "n_cells": len(obs),
        "data_split": "train",
        "input": "posterior mean u",
        "latent_dimensions": latent.shape[1],
        "umap_seed": SEED,
        "umap_n_neighbors": N_NEIGHBORS,
        "umap_min_dist": MIN_DIST,
        "umap_metric": "euclidean",
        "umap_neighbors": "approximate (PyNNDescent)",
        "umap_compatibility_layout": True,
        "umap_learn_version": version("umap-learn"),
        "embedding_seconds": round(time.perf_counter() - started, 2),
    }
    (output / "main_umap_settings.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {len(frame):,} coordinates to {output / 'main_umap_coordinates.csv'}", flush=True)


def plot(output: Path, split_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    manifest = json.loads((output / "main_umap_settings.json").read_text())
    embedding = pd.read_csv(output / "main_umap_coordinates.csv", dtype={"cell_id": str})
    scores = pd.read_csv(split_path, usecols=["cell_id", *SHARES], dtype={"cell_id": str})
    if not all(frame["cell_id"].notna().all() and frame["cell_id"].is_unique for frame in (embedding, scores)):
        raise ValueError("Both tables need one unique, nonmissing row for every training cell.")
    if (set(embedding["cell_id"]) != set(scores["cell_id"])
            or len(embedding) != manifest["n_cells"]):
        raise ValueError("The UMAP and split-score cell IDs do not match exactly.")
    joined = embedding.merge(scores, on="cell_id", how="left", validate="one_to_one")
    xy = joined[["UMAP1", "UMAP2"]].to_numpy()
    shares = joined[list(SHARES)].to_numpy()
    defined = np.isfinite(shares).all(axis=1)
    if not np.isfinite(xy).all() or not np.all(defined | np.isnan(shares).all(axis=1)):
        raise ValueError("Coordinates or component share values are invalid.")
    if (np.any(shares[defined] < -1e-10) or np.any(shares[defined] > 1 + 1e-10)
            or not np.allclose(shares[defined].sum(axis=1), 1.0, atol=1e-8)):
        raise ValueError("Defined variance shares must lie between zero and one and sum to one.")
    if not defined.any():
        raise ValueError("No defined shares are available to plot.")

    order = np.random.default_rng(SEED).permutation(np.flatnonzero(defined))
    unscored = np.flatnonzero(~defined)
    fig, axes = plt.subplots(1, 3, figsize=(11.3, 4.2), layout="constrained", sharex=True, sharey=True)
    norm = Normalize(vmin=0, vmax=1)
    cmap = "viridis"
    for axis, (column, title) in zip(axes, SHARES.items()):
        axis.scatter(*xy[unscored].T, s=1.4, color="#b6bbc1", linewidths=0, rasterized=True)
        axis.scatter(*xy[order].T, c=joined[column].to_numpy()[order], s=1.8,
                     cmap=cmap, norm=norm, linewidths=0, rasterized=True)
        axis.set_title(title, fontsize=12, weight="bold")
        axis.set_xlabel("UMAP 1")
        axis.set_aspect("equal", adjustable="box")
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=8, color="#7b828a")
    axes[0].set_ylabel("UMAP 2")
    scale = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes,
                         shrink=0.75, pad=0.025, ticks=[0, 0.25, 0.5, 0.75, 1])
    scale.set_label("Component share of summed variance")
    fig.suptitle("LMrVI component shares on main-data training cells", fontsize=15, weight="bold")
    caption = (f"{len(joined):,} cells. Gray marks undefined shares ({len(unscored):,} cells). "
               f"λ = {manifest['lambda']:g}.")
    fig.supxlabel(caption, fontsize=9)
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"main_component_shares_umap.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved both share maps. Defined: {defined.sum():,}; undefined: {len(unscored):,}.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--coordinates-only", action="store_true")
    modes.add_argument("--plots-only", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--selection", type=Path,
        default=ROOT / "outputs/lmrvi_improvement/main_validation/selection.json",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/lmrvi_final/main")
    parser.add_argument("--split", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.plots_only:
        embed(args.selection, args.output, args.checkpoint)
    if not args.coordinates_only:
        plot(args.output, args.split or args.output / "main_split.csv")


if __name__ == "__main__":
    main()
