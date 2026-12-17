"""Aim 1: vanilla MrVI and its post-hoc patient / time / patient-specific split.

Usage (from the project root folder, with lmrvi-env active; <data> = main, pilot, synth, synth_half or null):
    python 1_data_and_mrvi/mrvi_analysis.py train <data> [--max-epochs N]   # train MrVI, save the checkpoint
    python 1_data_and_mrvi/mrvi_analysis.py split <data>                    # per-cell split table
    python 1_data_and_mrvi/mrvi_analysis.py maps  <data>                    # UMAP maps + cell-type summary
    python 1_data_and_mrvi/mrvi_analysis.py de    <data>                    # DE on the most time-affected cells
    python 1_data_and_mrvi/mrvi_analysis.py all   <data>                    # train, split, maps, de

    e.g. python 1_data_and_mrvi/mrvi_analysis.py train pilot --max-epochs 5   (quick test)
         python 1_data_and_mrvi/mrvi_analysis.py all main                     (real run)
         python 1_data_and_mrvi/mrvi_analysis.py train synth; python 1_data_and_mrvi/mrvi_analysis.py split synth

Reads data/<data>.h5ad. Writes, with <data> at the end of every file name:
  results/models/<data>/                   trained MrVI checkpoint (local only, not on GitHub)
  results/tables/split_<data>.csv          per-cell split (Decision 1 format)
  results/tables/umap_<data>.csv           UMAP coordinates per cell (reuse the same layout)
  results/tables/celltype_summary_<data>.csv  mean shares per cell type
  results/tables/de_genes_<data>.csv       DE: per gene x day mean LFC over selected cells, SD, sign agreement
  results/figures/umap_shares_<data>.png   cell types, then share_patient, share_time, share_specific
  results/figures/celltype_shares_<data>.png  mean shares per cell type (stacked bars)
  results/figures/de_top_genes_<data>.png  heatmap of top DE genes x day

train
  One sample per donor x day (obs["sample"]), batch = pool (10x library, obs["pool"]), raw integer
  counts from layers["counts"]. Training settings are MrVI's own defaults, set explicitly: up to
  100 epochs, batch size 256, 90/10 train/validation cells, early stopping after 15 epochs
  without improvement. Checks: finite loss, finite u for every cell, the model reloads.
  Epochs run, runtime and the final losses are printed (for the Methods), not saved.

split  (Decision 1)
  For each cell:
  1. Take its counterfactual representation z in every sample (MrVI's
     get_local_sample_representation, posterior mean), keeping only the samples that
     MrVI's admissibility check allows for that cell.
  2. Regress those z vectors (one row per sample, one column per latent dimension) on
     donor + day, with Type II sums of squares, summed over latent dimensions:
        var_patient  = SS(donor | day) = RSS(day only)   - RSS(donor + day)
        var_time     = SS(day | donor) = RSS(donor only) - RSS(donor + day)
        var_specific = residual SS     = RSS(donor + day)   (patient-specific change)
  3. Shares = each SS / (var_patient + var_time + var_specific).
  Columns: cell_id, var_patient, var_time, var_specific, share_patient, share_time,
  share_specific, n_admissible. Rank cells by the raw var_* columns; use the shares only
  for UMAP maps and cell-type summaries.

maps
  The UMAP is computed on MrVI's sample-free cell representation u (posterior mean).
  Cells whose scores are all zero (too few admissible samples) are left out of the share
  panels and the summary.

de
  1. Time score per cell = var_time / n_admissible (Type II SS per admissible sample, so cells
     that kept more samples are not favoured). Only cells with >= MIN_ADMISSIBLE samples.
     Take the top TOP_FRAC of cells.
  2. MrVI's multivariate DE on those cells with sample covariates donor + day (one-hot,
     D-1 is the reference), so each day effect is estimated within donor.
     LFCs are stored for the day covariates only (vs D-1).
  3. Average each gene's LFC over the selected cells, per day.
  Settings: mc_samples = 20 (default 100 ran out of memory on an 8 GB laptop together with
  posterior DE probabilities, so delta=None skips those); admissibility filtering off (MrVI default).
"""
import argparse
import time
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import scvi
import umap
from matplotlib.colors import LinearSegmentedColormap
from scvi.external import MRVI

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]   # project root
DATA = ROOT / "data"
MODELS = ROOT / "results" / "models"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
DATASETS = ["main", "pilot", "synth", "synth_half", "null"]

SEED = 0
CHUNK = 2_000          # split: cells per counterfactual batch (keeps memory low)
MIN_CELLS_TYPE = 300   # maps: cell types shown in the summary figure
TOP_FRAC = 0.05        # de: share of cells selected
MIN_ADMISSIBLE = 60    # de: minimum admissible samples per selected cell
MC_SAMPLES = 20        # de
N_TOP_GENES = 30       # de: genes in the heatmap

# Palette: one-hue blue ramp for magnitude; fixed categorical order blue / orange / aqua
BLUES = LinearSegmentedColormap.from_list("blue_ramp", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#9e1f20"])
SERIES = {"patient": "#257de0", "time": "#f47230", "specific": "#00b894"}
LABEL = {"patient": "Patient (stable)", "time": "Time (shared)", "specific": "Patient-specific change"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
MAPS_STYLE = {"font.family": "Helvetica", "font.size": 9, "text.color": TEXT,
              "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID}
DE_STYLE = {"font.family": "Helvetica", "font.size": 8, "text.color": TEXT,
            "xtick.color": TEXT2, "ytick.color": TEXT}


def load_data(name: str) -> ad.AnnData:
    return ad.read_h5ad(DATA / f"{name}.h5ad")


def load_split(name: str, adata: ad.AnnData) -> pd.DataFrame:
    return pd.read_csv(TABLES / f"split_{name}.csv").set_index("cell_id").loc[adata.obs_names]


# ---------------------------------------------------------------- train

def train(name: str, max_epochs: int = 100) -> None:
    model_dir = MODELS / name

    scvi.settings.seed = SEED
    adata = load_data(name)
    print(adata)
    MRVI.setup_anndata(adata, layer="counts", sample_key="sample", batch_key="pool")
    model = MRVI(adata)

    t0 = time.time()
    model.train(max_epochs=max_epochs, batch_size=256, train_size=0.9,
                early_stopping=True, early_stopping_patience=15, check_val_every_n_epoch=1)
    minutes = (time.time() - t0) / 60

    hist = pd.concat([v for v in model.history.values()], axis=1)
    model.save(model_dir, overwrite=True, save_anndata=False)

    # Sanity checks: finite loss, latent u for every cell, model reloads
    loss = hist.filter(like="elbo").to_numpy(dtype=float)
    assert np.isfinite(loss[~np.isnan(loss)]).all(), "non-finite loss"
    u = model.get_latent_representation(adata, use_mean=True)
    assert u.shape[0] == adata.n_obs and np.isfinite(u).all()
    reloaded = MRVI.load(str(model_dir), adata=adata)
    assert np.allclose(u, reloaded.get_latent_representation(adata, use_mean=True), atol=1e-5)

    n_epochs = len(hist)
    print(f"\ndata: data/{name}.h5ad ({adata.n_obs} cells, {adata.n_vars} genes, "
          f"{adata.obs['sample'].nunique()} samples, {adata.obs['pool'].nunique()} pools) | "
          f"max_epochs={max_epochs} | scvi-tools {scvi.__version__}")
    print(f"epochs run: {n_epochs} | runtime {minutes:.1f} min | u shape {u.shape}")
    print(hist.filter(like="elbo").tail(3).to_string())
    print(f"checks passed: loss finite, u finite, reload matches | saved to {model_dir}")


# ---------------------------------------------------------------- split

def dummies(labels: np.ndarray) -> np.ndarray:
    """One-hot columns for a categorical vector (all levels; intercept handled by projection)."""
    levels = np.unique(labels)
    return (labels[:, None] == levels[None, :]).astype(float)


def rss(Y: np.ndarray, X: np.ndarray) -> float:
    """Residual sum of squares of Y regressed on X (rank-safe: projects onto X's column space)."""
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    Q = U[:, s > s.max() * 1e-10]
    R = Y - Q @ (Q.T @ Y)
    return float((R ** 2).sum())


def type2_split(Y: np.ndarray, donor: np.ndarray, day: np.ndarray) -> tuple[float, float, float]:
    """Type II SS for the additive model z ~ donor + day, summed over latent dimensions."""
    one = np.ones((len(Y), 1))
    Xd, Xt = dummies(donor), dummies(day)
    r_full = rss(Y, np.hstack([one, Xd, Xt]))
    r_day_only = rss(Y, np.hstack([one, Xt]))
    r_donor_only = rss(Y, np.hstack([one, Xd]))
    return max(r_day_only - r_full, 0.0), max(r_donor_only - r_full, 0.0), r_full


def split(name: str) -> None:
    adata = load_data(name)
    model = MRVI.load(str(MODELS / name), adata=adata)

    t0 = time.time()
    adm = model.get_outlier_cell_sample_pairs(adata)
    samples = np.asarray(adm["sample"].values).astype(str)
    is_adm = pd.DataFrame(adm["is_admissible"].values, index=adm["cell_name"].values, columns=samples)
    is_adm = is_adm.loc[adata.obs_names]
    print(f"admissibility done ({time.time() - t0:.0f}s): {is_adm.values.mean():.1%} of cell-sample pairs admissible")

    info = adata.obs.groupby("sample", observed=True)[["donor", "day"]].first()
    rows = []
    for start in range(0, adata.n_obs, CHUNK):
        sub = adata[start:start + CHUNK]
        z = model.get_local_sample_representation(sub, batch_size=256)   # cells x samples x latent
        z_samples = np.asarray(z["sample"].values).astype(str)
        donor = info.loc[z_samples, "donor"].astype(str).values
        day = info.loc[z_samples, "day"].astype(str).values
        Z = np.asarray(z.values)
        mask = is_adm.loc[sub.obs_names, z_samples].values
        for i in range(Z.shape[0]):
            m = mask[i]
            rows.append((*type2_split(Z[i, m], donor[m], day[m]), int(m.sum())))
        print(f"  {min(start + CHUNK, adata.n_obs)}/{adata.n_obs} cells ({time.time() - t0:.0f}s)")

    df = pd.DataFrame(rows, columns=["var_patient", "var_time", "var_specific", "n_admissible"])
    df.insert(0, "cell_id", adata.obs_names.values)
    total = df[["var_patient", "var_time", "var_specific"]].sum(axis=1).replace(0, np.nan)
    for k in ["patient", "time", "specific"]:
        df[f"share_{k}"] = df[f"var_{k}"] / total
    df = df[["cell_id", "var_patient", "var_time", "var_specific",
             "share_patient", "share_time", "share_specific", "n_admissible"]]
    TABLES.mkdir(parents=True, exist_ok=True)
    split_path = TABLES / f"split_{name}.csv"
    df.to_csv(split_path, index=False)

    print(f"\nwrote {split_path} ({len(df)} cells, {(time.time() - t0) / 60:.1f} min)")
    print(df.describe().T[["mean", "50%", "min", "max"]].round(3).to_string())
    print("\nmean shares by cell type (top 10 by cell count):")
    ct = df.assign(cell_type=adata.obs["cell_type"].values)
    top = ct["cell_type"].value_counts().index[:10]
    print(ct[ct["cell_type"].isin(top)].groupby("cell_type", observed=True)[
        ["share_patient", "share_time", "share_specific"]].mean().round(3).to_string())


# ---------------------------------------------------------------- maps

def umap_on_u(adata: ad.AnnData, model_dir: Path) -> np.ndarray:
    model = MRVI.load(str(model_dir), adata=adata)
    u = model.get_latent_representation(adata, use_mean=True)
    # umap-learn directly: sc.pp.neighbors fails with the pinned scanpy 1.11.5 + scipy 1.15.3
    # ('csr_array' has no attribute 'getnnz')
    return umap.UMAP(n_neighbors=15, min_dist=0.3, random_state=SEED).fit_transform(u)


def plot_umaps(xy: np.ndarray, split: pd.DataFrame, cell_type: pd.Series, ok: np.ndarray,
               name: str, path: Path, title: str | None = None) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), constrained_layout=True)
    order = np.random.default_rng(SEED).permutation(len(xy))  # random draw order, no overplot bias

    ax = axes[0]
    ax.scatter(xy[order, 0], xy[order, 1], s=0.6, c="#c8c8c8", linewidths=0, rasterized=True)
    big = cell_type.value_counts()
    span = np.ptp(xy, axis=0)
    placed = []
    for ct in big[big >= MIN_CELLS_TYPE].index:  # largest first; skip labels that would collide
        m = (cell_type == ct).values
        cx, cy = np.median(xy[m], axis=0)
        if any(abs(cx - px) < 0.12 * span[0] and abs(cy - py) < 0.035 * span[1] for px, py in placed):
            continue
        placed.append((cx, cy))
        ax.text(cx, cy, ct, fontsize=6.5, ha="center", va="center", color=TEXT,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    ax.set_title("Cell types", loc="left", fontsize=10, color=TEXT)

    for ax, k in zip(axes[1:], ["patient", "time", "specific"]):
        v = split[f"share_{k}"].values
        ax.scatter(xy[~ok, 0], xy[~ok, 1], s=0.6, c="#efefef", linewidths=0, rasterized=True)
        o = order[ok[order]]
        lo, hi = np.nanpercentile(v[ok], [1, 99])
        sca = ax.scatter(xy[o, 0], xy[o, 1], s=0.6, c=v[o], cmap=BLUES, vmin=lo, vmax=hi,
                         linewidths=0, rasterized=True)
        cb = fig.colorbar(sca, ax=ax, shrink=0.7, pad=0.01)
        cb.outline.set_visible(False)
        cb.set_label("share of variation (1st–99th pct scale)", fontsize=7, color=TEXT2)
        ax.set_title(f"{LABEL[k]} share  (median {np.nanmedian(v):.2f})", loc="left", fontsize=10, color=TEXT)
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(title or f"MrVI post-hoc split on {name}.h5ad (each panel has its own colour scale)",
                 x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_celltypes(summary: pd.DataFrame, path: Path, title: str | None = None) -> None:
    s = summary[summary["n_cells"] >= MIN_CELLS_TYPE].sort_values("share_time")
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(s) + 1.4), constrained_layout=True)
    left = np.zeros(len(s))
    for k in ["patient", "time", "specific"]:
        w = s[f"share_{k}"].values
        ax.barh(np.arange(len(s)), w, left=left, height=0.72, color=SERIES[k], label=LABEL[k],
                edgecolor="white", linewidth=1.0)
        left += w
    for i, (t, n) in enumerate(zip(s["share_time"], s["n_cells"])):
        ax.text(1.01, i, f"time {t:.2f}  ·  n={n:,}", va="center", fontsize=7, color=TEXT2)
    ax.set_yticks(np.arange(len(s)), s.index, fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("mean share of each cell's variation")
    ax.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8)
    ax.set_title(title or f"Mean MrVI shares by cell type (types with ≥{MIN_CELLS_TYPE} cells; sorted by time share)",
                 loc="left", fontsize=10, color=TEXT, pad=22)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def maps(name: str) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    adata = load_data(name)
    sp_ = load_split(name, adata)
    ok = sp_["share_time"].notna().values

    xy = umap_on_u(adata, MODELS / name)
    pd.DataFrame(xy, index=adata.obs_names, columns=["umap1", "umap2"]).to_csv(TABLES / f"umap_{name}.csv")

    ct = adata.obs["cell_type"].astype(str)
    df = sp_[ok].assign(cell_type=ct[ok].values)
    summary = df.groupby("cell_type").agg(
        n_cells=("share_time", "size"),
        share_patient=("share_patient", "mean"), share_time=("share_time", "mean"),
        share_specific=("share_specific", "mean"),
        median_var_patient=("var_patient", "median"), median_var_time=("var_time", "median"),
        median_var_specific=("var_specific", "median"),
    ).sort_values("share_time", ascending=False)
    summary.round(4).to_csv(TABLES / f"celltype_summary_{name}.csv")

    with plt.rc_context(MAPS_STYLE):
        plot_umaps(xy, sp_, ct, ok, name, FIGURES / f"umap_shares_{name}.png")
        plot_celltypes(summary, FIGURES / f"celltype_shares_{name}.png")
    print(f"left out of share panels: {(~ok).sum()} cells with all-zero scores")
    print(summary[summary["n_cells"] >= MIN_CELLS_TYPE].round(3).to_string())
    print(f"wrote umap_{name}.csv, celltype_summary_{name}.csv, umap_shares_{name}.png, celltype_shares_{name}.png")


# ---------------------------------------------------------------- de

def plot_heatmap(m: pd.DataFrame, n_cells: int, path: Path) -> None:
    lim = float(np.nanmax(np.abs(m.values)))
    fig, ax = plt.subplots(figsize=(4.2, 0.2 * len(m) + 1.4), constrained_layout=True)
    im = ax.imshow(m.values, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(m.shape[1]), m.columns)
    ax.set_yticks(range(m.shape[0]), m.index, fontstyle="italic")
    ax.set_xticks(np.arange(-0.5, m.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, m.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.5, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("mean log fold change vs D-1", color=TEXT2)
    ax.set_title(f"MrVI DE, top {len(m)} genes\n{n_cells:,} most time-affected cells (day within donor)",
                 loc="left", fontsize=9)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def de(name: str) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    adata = load_data(name)
    sp_ = load_split(name, adata)

    score = sp_["var_time"] / sp_["n_admissible"]
    eligible = sp_["n_admissible"] >= MIN_ADMISSIBLE
    n_top = int(round(TOP_FRAC * eligible.sum()))
    top = score[eligible].sort_values(ascending=False).index[:n_top]
    sub = adata[top].copy()
    print(f"selected {len(top)} cells (top {TOP_FRAC:.0%} of {eligible.sum()} with >= {MIN_ADMISSIBLE} samples)")
    comp = sub.obs["cell_type"].value_counts()
    base = adata.obs["cell_type"].value_counts()
    print(pd.DataFrame({"n_selected": comp, "pct_of_type": (100 * comp / base).round(1)})
          .query("n_selected > 0").head(12).to_string())

    model = MRVI.load(str(MODELS / name), adata=adata)
    res = model.differential_expression(sub, sample_cov_keys=["donor", "day"], store_lfc=True,
                                        store_lfc_metadata_subset=["day"], mc_samples=MC_SAMPLES,
                                        delta=None, batch_size=32)

    days = [str(d) for d in res["covariate_sub"].values]
    covs = [str(c) for c in res["covariate"].values]
    cells = pd.DataFrame({"cell_type": sub.obs["cell_type"].astype(str).values,
                          "time_score": score.loc[top].values}, index=top)
    for d in days:
        j = covs.index(d)
        cells[f"effect_size_{d}"] = res["effect_size"].values[:, j]
        cells[f"padj_{d}"] = res["padj"].values[:, j]

    lfc = res["lfc"].values  # day x cell x gene
    genes = np.asarray(res["gene"].values).astype(str)
    rows = []
    for i, d in enumerate(days):
        mean, sd = lfc[i].mean(0), lfc[i].std(0)
        same = (np.sign(lfc[i]) == np.sign(mean)[None, :]).mean(0)
        rows.append(pd.DataFrame({"gene": genes, "day": d.replace("day_", ""), "mean_lfc": mean,
                                  "sd_lfc": sd, "frac_same_sign": same}))
    g = pd.concat(rows, ignore_index=True)
    g.round(4).to_csv(TABLES / f"de_genes_{name}.csv", index=False)

    wide = g.pivot(index="gene", columns="day", values="mean_lfc")[[d.replace("day_", "") for d in days]]
    top_genes = wide.abs().max(axis=1).sort_values(ascending=False).index[:N_TOP_GENES]
    with plt.rc_context(DE_STYLE):
        plot_heatmap(wide.loc[top_genes], len(top), FIGURES / f"de_top_genes_{name}.png")

    print("\nper-day share of selected cells with significant day effect (padj < 0.05):")
    print({d.replace("day_", ""): round(float((cells[f"padj_{d}"] < 0.05).mean()), 3) for d in days})
    print("\ntop genes (mean LFC vs D-1 over selected cells):")
    print(wide.loc[top_genes].round(2).to_string())
    print(f"wrote de_genes_{name}.csv, de_top_genes_{name}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train MrVI and compute its post-hoc split, maps and DE.")
    ap.add_argument("step", choices=["train", "split", "maps", "de", "all"])
    ap.add_argument("data", choices=DATASETS)
    ap.add_argument("--max-epochs", type=int, default=100)
    args = ap.parse_args()
    if args.step in ("train", "all"):
        train(args.data, args.max_epochs)
    if args.step in ("split", "all"):
        split(args.data)
    if args.step in ("maps", "all"):
        maps(args.data)
    if args.step in ("de", "all"):
        de(args.data)
