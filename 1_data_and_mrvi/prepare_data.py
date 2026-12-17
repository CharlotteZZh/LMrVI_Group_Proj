"""Build every dataset for the project, plus the QC tables for the Methods.

Usage (from the project root folder, with lmrvi-env active):
    python 1_data_and_mrvi/prepare_data.py main    # raw file -> data/main.h5ad
    python 1_data_and_mrvi/prepare_data.py pilot   # data/main.h5ad -> data/pilot.h5ad
    python 1_data_and_mrvi/prepare_data.py synth   # data/main.h5ad -> data/synth.h5ad, data/synth_half.h5ad, data/null.h5ad
    python 1_data_and_mrvi/prepare_data.py qc      # data/main.h5ad -> results/tables/qc_*.csv
    python 1_data_and_mrvi/prepare_data.py all     # all four, in that order

The raw file is challenge_pbmc_cellxgene_230223.h5ad (Lindeboom et al. 2024, COVID-19 Cell Atlas /
Human Cell Atlas Data Portal); put it in data/. The data/ folder is not on GitHub (files too big).

main   (real data)
  1. One sample = one donor x day (77 samples: 16 donors, 6 time points D-1..D28, some visits missing).
  2. Mark held-out samples (split = train / val / test).
  3. Subsample to ~50,000 cells, evenly per sample (small samples keep all their cells).
  4. Round the ambient-corrected counts to integers (raw counts are controlled-access),
     and keep RNA only (drop the 137 CITE-seq antibody tags named "AB-...").
  5. Pick 2,000 HVGs (seurat_v3, batch = pool) using TRAINING samples only.
  6. Save with the agreed column names; raw integer counts in layers["counts"].
  The raw file is read in backed mode, so this runs on an 8 GB laptop.

pilot
  ~5,000 cells for quick code tests: 4 donors with all 6 visits (24 samples), cells sampled
  evenly per sample. Same genes, columns and split labels as main.h5ad; these donors include
  val/test samples, so predict_heldout() can be tested on the pilot too.

synth  (synthetic benchmark)
  synth.h5ad = planted effects (log2 fold change 1), synth_half.h5ad = all effects halved
  (log2 fold change 0.5), null.h5ad = same shuffle, nothing planted.
  1. Take the baseline (D-1) cells and assign them AT RANDOM to 12 fake donors x 3 visits,
     so real donor differences can't look like a planted donor effect.
  2. Plant three effects, each in its own cell subset and its own 50 genes:
       patient  - subset 1 (NK): each fake donor gets one log2FC ~ N(0, 0.7^2), same at all visits
       time     - subset 2 (B Naive): visit 1 = 0, visits 2 and 3 = +1, same for every donor
       specific - subset 3 (Monocyte CD14+ Inflammatory, part of CD14 monocytes):
                  visit 1 = 0; visits 2-3 = +1 for 6 donors and -1 for the other 6
     Counts change as: increase x + Poisson(x * (FC - 1)); decrease Binomial(x, FC).
     All other cells are untouched.
  3. Label cells: obs["subset"] (which subset a cell is in, same in every file) and
     obs["planted"] (the effect actually planted: "none" everywhere in null.h5ad).
     Planted values per donor and visit go in uns["planted"].
  4. Check: each planted effect is visible in a simple pseudobulk (sum of counts per sample).
  Obs columns follow main.h5ad: donor, day, day_num, sample, pool (real 10x library, the batch),
  cell_type, cell_state, split (all "train"). Day categories are V1 < V2 < V3; V1 is the baseline.

qc     donor x day x pool cell counts. Checks that visit (day) is not confounded with batch
  (pool = 10x sequencing library): every pool should contain cells from several days.
  qc_pool_summary.csv           one row per pool: n_cells, n_donors, n_days, days, donors
  qc_sample_sizes.csv           donor x day matrix of cells per sample (0 = visit missing)
"""
import argparse
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]   # project root
DATA = ROOT / "data"
TABLES = ROOT / "results" / "tables"
RAW = DATA / "challenge_pbmc_cellxgene_230223.h5ad"
MAIN = DATA / "main.h5ad"

SEED = 0
DAY_ORDER = ["D-1", "D3", "D7", "D10", "D14", "D28"]
DAY_NUM = {"D-1": -1, "D3": 3, "D7": 7, "D10": 10, "D14": 14, "D28": 28}

# main.h5ad
TARGET_CELLS = 50_000
N_HVG = 2_000
MIN_CELLS_PER_SAMPLE = 100  # inclusion rule: drop samples with fewer cells
# Held-out samples: non-baseline visits, each from a different donor with all 6 visits.
VAL = ["participant_3_D7", "participant_10_D14"]
TEST = ["participant_1_D10", "participant_8_D3", "participant_9_D28", "participant_12_D14"]

# pilot.h5ad
PILOT_DONORS = ["participant_1", "participant_3", "participant_8", "participant_9"]
PILOT_CELLS = 5_000

# synth.h5ad / synth_half.h5ad / null.h5ad
N_DONORS = 12
VISITS = ["V1", "V2", "V3"]
N_GENES = 50
MIN_DETECTION = 0.2       # genes must be detected in >= 20% of the subset's cells
PATIENT_SD = 0.7          # stable donor effect: log2FC ~ N(0, 0.7^2)
LFC = 1.0                 # time and donor-specific time effects
SUBSETS = {               # effect -> (obs column, value)
    "patient": ("cell_type", "NK"),
    "time": ("cell_type", "B Naive"),
    "specific": ("cell_state", "Monocyte CD14+ Inflammatory"),
}


# ---------------------------------------------------------------- main.h5ad

def per_sample_cap(sizes: pd.Series, target: int) -> int:
    """Largest cap c such that sum(min(size, c)) <= target."""
    lo, hi = 1, int(sizes.max())
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if np.minimum(sizes, mid).sum() <= target:
            lo = mid
        else:
            hi = mid - 1
    return lo


def make_main(src: Path = RAW, out: Path = MAIN) -> None:
    rng = np.random.default_rng(SEED)
    full = ad.read_h5ad(src, backed="r")
    obs = full.obs.copy()

    obs["donor"] = obs["patient_id"].astype(str)
    obs["day"] = pd.Categorical(obs["time_point"].astype(str), categories=DAY_ORDER, ordered=True)
    obs["day_num"] = obs["day"].astype(str).map(DAY_NUM).astype(int)
    obs["sample"] = obs["donor"] + "_" + obs["day"].astype(str)

    # Inclusion rule
    sizes = obs["sample"].value_counts()
    keep_samples = sizes[sizes >= MIN_CELLS_PER_SAMPLE].index
    dropped = sorted(set(sizes.index) - set(keep_samples))
    print(f"samples: {len(sizes)} found, {len(dropped)} dropped (<{MIN_CELLS_PER_SAMPLE} cells): {dropped}")
    for s in VAL + TEST:
        assert s in keep_samples, f"held-out sample {s} missing"

    # Even subsampling per sample
    sizes = sizes.loc[keep_samples]
    cap = per_sample_cap(sizes, TARGET_CELLS)
    picked = []
    for s, n in sizes.items():
        idx = np.flatnonzero(obs["sample"].values == s)
        picked.append(idx if n <= cap else rng.choice(idx, cap, replace=False))
    idx = np.sort(np.concatenate(picked))
    print(f"per-sample cap {cap}; cells kept: {len(idx)}")

    # Read selected cells in chunks and round to integer counts
    blocks = []
    for start in range(0, len(idx), 5_000):
        Xc = full.X[idx[start:start + 5_000]]
        Xc = sp.csr_matrix(Xc, dtype=np.float32)
        Xc.data = np.rint(Xc.data)
        Xc.eliminate_zeros()
        blocks.append(Xc)
    X = sp.vstack(blocks).tocsr()

    keep_cols = ["donor", "day", "day_num", "sample", "sequencing_library", "cell_type", "cell_state",
                 "cell_compartment", "covid_status", "sex"]
    new_obs = obs.iloc[idx][keep_cols].rename(columns={"sequencing_library": "pool", "covid_status": "outcome"})
    for c in ["donor", "sample", "pool", "cell_type", "cell_state", "cell_compartment", "outcome", "sex"]:
        new_obs[c] = new_obs[c].astype(str).astype("category")
    split = np.where(new_obs["sample"].isin(TEST), "test",
                     np.where(new_obs["sample"].isin(VAL), "val", "train"))
    new_obs["split"] = pd.Categorical(split, categories=["train", "val", "test"])

    adata = ad.AnnData(X=X, obs=new_obs, var=full.var.copy())
    for k in full.obsm.keys():
        adata.obsm[k] = np.asarray(full.obsm[k][idx])
    full.file.close()

    # RNA only: drop the 137 CITE-seq antibody tags (names start with "AB-"),
    # then genes never detected, then HVGs on training samples only
    is_protein = adata.var_names.str.startswith("AB-")
    print(f"dropping {int(is_protein.sum())} antibody-tag (protein) features")
    adata = adata[:, ~is_protein].copy()
    sc.pp.filter_genes(adata, min_cells=1)
    train = adata[adata.obs["split"] == "train"].copy()
    sc.pp.filter_genes(train, min_cells=1)
    sc.pp.highly_variable_genes(train, n_top_genes=N_HVG, flavor="seurat_v3", batch_key="pool", subset=False)
    hvgs = train.var_names[train.var["highly_variable"]]
    del train
    adata = adata[:, hvgs].copy()
    adata.layers["counts"] = adata.X.copy()

    adata.uns["preprocessing"] = {
        "source": "challenge_pbmc_cellxgene_230223.h5ad (COVID-19 Cell Atlas / HCA, Lindeboom et al. 2024)",
        "counts": "ambient-corrected counts rounded to nearest integer; RNA only (AB- protein tags removed)",
        "subsample": f"~{TARGET_CELLS} cells, per-sample cap {cap}, seed {SEED}",
        "min_cells_per_sample": MIN_CELLS_PER_SAMPLE,
        "hvg": f"{N_HVG} seurat_v3 HVGs, batch_key=pool, training samples only",
        "val_samples": VAL,
        "test_samples": TEST,
    }
    adata.write_h5ad(out, compression="gzip")

    print(adata)
    print("\ncells per split:", adata.obs["split"].value_counts().to_dict())
    print("samples per split:", adata.obs.groupby("split", observed=True)["sample"].nunique().to_dict())
    print("counts: max", adata.layers["counts"].max(), "| integer:",
          bool(np.all(adata.layers["counts"].data == np.rint(adata.layers["counts"].data))))
    print("median counts per cell:", float(np.median(np.asarray(adata.layers["counts"].sum(1)).ravel())))


# ---------------------------------------------------------------- pilot.h5ad

def make_pilot(src: Path = MAIN, out: Path = DATA / "pilot.h5ad") -> None:
    rng = np.random.default_rng(SEED)
    a = ad.read_h5ad(src)
    a = a[a.obs["donor"].isin(PILOT_DONORS)]
    n_samples = a.obs["sample"].nunique()
    per = PILOT_CELLS // n_samples
    idx = []
    for s in a.obs["sample"].unique():
        cells = np.flatnonzero(a.obs["sample"].values == s)
        idx.append(cells if len(cells) <= per else rng.choice(cells, per, replace=False))
    p = a[np.sort(np.concatenate(idx))].copy()
    for c in p.obs.columns:
        if hasattr(p.obs[c], "cat"):
            p.obs[c] = p.obs[c].cat.remove_unused_categories()
    p.uns["preprocessing"] = dict(a.uns.get("preprocessing", {}),
                                  pilot=f"{len(PILOT_DONORS)} donors {PILOT_DONORS}, {per} cells per sample, seed {SEED}")
    p.write_h5ad(out, compression="gzip")
    print(p)
    print("samples:", p.obs["sample"].nunique(), "| cells per split:", p.obs["split"].value_counts().to_dict())


# ---------------------------------------------------------------- synth.h5ad, synth_half.h5ad, null.h5ad

def shuffle_baseline(main: ad.AnnData, rng) -> ad.AnnData:
    """Step 1: baseline cells, randomly and evenly spread over 12 fake donors x 3 visits."""
    a = main[main.obs["day"] == "D-1"].copy()
    n = a.n_obs
    slot = rng.permutation(np.arange(n) % (N_DONORS * len(VISITS)))  # balanced, random
    donor_i, visit_i = slot // len(VISITS), slot % len(VISITS)

    obs = pd.DataFrame(index=a.obs_names)
    obs["donor"] = pd.Categorical([f"fake_{d + 1:02d}" for d in donor_i],
                                  categories=[f"fake_{d + 1:02d}" for d in range(N_DONORS)])
    obs["day"] = pd.Categorical(np.array(VISITS)[visit_i], categories=VISITS, ordered=True)
    obs["day_num"] = visit_i + 1
    obs["sample"] = (obs["donor"].astype(str) + "_" + obs["day"].astype(str)).astype("category")
    for c in ["pool", "cell_type", "cell_state", "cell_compartment"]:
        obs[c] = a.obs[c].values
    obs["real_donor"] = a.obs["donor"].values
    obs["split"] = pd.Categorical(["train"] * n, categories=["train", "val", "test"])

    subset = np.full(n, "none", dtype=object)
    for eff, (col, val) in SUBSETS.items():
        subset[(a.obs[col] == val).values] = eff
    obs["subset"] = pd.Categorical(subset, categories=["none", *SUBSETS])

    counts = sp.csr_matrix(a.layers["counts"], dtype=np.float32)
    out = ad.AnnData(X=counts.copy(), obs=obs, var=a.var.copy())
    out.layers["counts"] = counts
    return out


def pick_gene_sets(a: ad.AnnData, rng) -> dict:
    """50 different genes per effect, each well expressed in its own subset."""
    used, sets = set(), {}
    for eff in SUBSETS:
        X = a.layers["counts"][(a.obs["subset"] == eff).values]
        det = np.asarray((X > 0).mean(0)).ravel()
        ok = [g for g, d in zip(a.var_names, det) if d >= MIN_DETECTION and g not in used]
        sets[eff] = sorted(rng.choice(ok, N_GENES, replace=False).tolist())
        used.update(sets[eff])
    return sets


def draw_effects(rng) -> dict:
    """Planted log2FC per fake donor and visit, before scaling (rows donors, columns visits)."""
    donors = [f"fake_{d + 1:02d}" for d in range(N_DONORS)]
    patient = np.repeat(rng.normal(0, PATIENT_SD, N_DONORS)[:, None], len(VISITS), axis=1)
    time = np.tile([0.0, LFC, LFC], (N_DONORS, 1))
    sign = rng.permutation(np.repeat([1.0, -1.0], N_DONORS // 2))
    specific = np.outer(sign, [0.0, LFC, LFC])
    return {k: pd.DataFrame(v, index=donors, columns=VISITS)
            for k, v in [("patient", patient), ("time", time), ("specific", specific)]}


def plant(base: ad.AnnData, gene_sets: dict, lfc: dict, scale: float, rng) -> ad.AnnData:
    """Step 2: change counts in each subset's genes by the donor x visit fold change."""
    a = base.copy()
    X = a.layers["counts"].tolil()
    planted = np.full(a.n_obs, "none", dtype=object)
    for eff, genes in gene_sets.items():
        gi = a.var_names.get_indexer(genes)
        cells = np.flatnonzero((a.obs["subset"] == eff).values)
        planted[cells] = eff
        for c in cells:
            v = lfc[eff].loc[a.obs["donor"].iat[c], a.obs["day"].iat[c]] * scale
            if v == 0:
                continue
            fc = 2.0 ** v
            x = X[c, gi].toarray().ravel()
            x = x + rng.poisson(x * (fc - 1)) if fc > 1 else rng.binomial(x.astype(int), fc)
            X[c, gi] = x
    X = sp.csr_matrix(X, dtype=np.float32)
    X.eliminate_zeros()
    a.X, a.layers["counts"] = X.copy(), X
    a.obs["planted"] = pd.Categorical(planted, categories=["none", *SUBSETS])
    return a


def describe(a: ad.AnnData, gene_sets: dict, lfc: dict | None, scale: float, note: str) -> None:
    a.uns["planted"] = {
        "note": note,
        "scale": scale,
        "subsets": {k: f"{c} == {v}" for k, (c, v) in SUBSETS.items()},
        "gene_sets": gene_sets,
        # planted log2FC per fake donor (rows) x visit (columns); all zero in null.h5ad
        "log2fc": {k: (v * scale).to_dict(orient="split") for k, v in lfc.items()} if lfc else {},
        "count_method": "increase: x + Poisson(x*(FC-1)); decrease: Binomial(x, FC)",
        "seed": SEED,
    }
    a.uns["preprocessing"] = {"source": "data/main.h5ad, D-1 cells only, shuffled to 12 fake donors x 3 visits"}


def pseudobulk_check(synth: ad.AnnData, null: ad.AnnData, gene_sets: dict, lfc: dict, scale: float) -> None:
    """Step 4: per subset, log2(synth / null) of summed gene-set counts per sample vs the planted value."""
    print(f"\nPseudobulk check (scale {scale}): recovered = log2(synth / null), gene set summed per sample")
    for eff, genes in gene_sets.items():
        m = (synth.obs["subset"] == eff).values
        gi = synth.var_names.get_indexer(genes)
        s = np.asarray(synth.layers["counts"][m][:, gi].sum(1)).ravel()
        n = np.asarray(null.layers["counts"][m][:, gi].sum(1)).ravel()
        df = pd.DataFrame({"donor": synth.obs["donor"].values[m], "day": synth.obs["day"].values[m],
                           "s": s, "n": n}).groupby(["donor", "day"], observed=True)[["s", "n"]].sum()
        df["recovered"] = np.log2(df["s"] / df["n"])
        df["planted"] = [lfc[eff].loc[d, v] * scale for d, v in df.index]
        r = np.corrcoef(df["planted"], df["recovered"])[0, 1]
        err = (df["recovered"] - df["planted"]).abs().max()
        print(f"  {eff:9s} {m.sum():4d} cells, ~{m.sum() / len(df):.0f} per sample | "
              f"corr(planted, recovered) = {r:.3f} | max |error| = {err:.2f} log2")
    for eff, genes in gene_sets.items():  # untouched cells must not change
        m = (synth.obs["subset"] != eff).values
        gi = synth.var_names.get_indexer(genes)
        assert (synth.layers["counts"][m][:, gi] != null.layers["counts"][m][:, gi]).nnz == 0
    print("  untouched cells: identical to null")


def make_synth(src: Path = MAIN, out: Path = DATA) -> None:
    rng = np.random.default_rng(SEED)
    base = shuffle_baseline(ad.read_h5ad(src), rng)
    gene_sets = pick_gene_sets(base, rng)
    lfc = draw_effects(rng)
    print(base)
    print("cells per fake sample:", base.obs["sample"].value_counts().agg(["min", "max"]).to_dict())
    print("cells per subset:", base.obs["subset"].value_counts().to_dict())

    null = base.copy()
    null.obs["planted"] = pd.Categorical(["none"] * null.n_obs, categories=["none", *SUBSETS])
    describe(null, gene_sets, None, 0.0, "null: same shuffle as synth.h5ad, nothing planted")
    null.write_h5ad(out / "null.h5ad", compression="gzip")

    for name, scale in [("synth", 1.0), ("synth_half", 0.5)]:
        s = plant(base, gene_sets, lfc, scale, np.random.default_rng(SEED + 1))
        describe(s, gene_sets, lfc, scale, f"{name}: effects planted at scale {scale}")
        pseudobulk_check(s, null, gene_sets, lfc, scale)
        s.write_h5ad(out / f"{name}.h5ad", compression="gzip")

    print("\nplanted patient log2FC per fake donor:", lfc["patient"]["V1"].round(2).to_dict())
    print("specific-effect sign per fake donor:", lfc["specific"]["V2"].to_dict())
    print(f"wrote {out / 'synth.h5ad'}, {out / 'synth_half.h5ad'}, {out / 'null.h5ad'}")


# ---------------------------------------------------------------- QC tables

def read_obs(path: Path, cols: list[str]) -> pd.DataFrame:
    """Read categorical obs columns straight from the h5ad file (fast: no counts are loaded)."""
    out = {}
    with h5py.File(path, "r") as f:
        for c in cols:
            g = f["obs"][c]
            cats = [x.decode() if isinstance(x, bytes) else x for x in g["categories"][:]]
            out[c] = pd.Categorical.from_codes(g["codes"][:], categories=cats)
    return pd.DataFrame(out)


def qc_tables(src: Path = MAIN, out: Path = TABLES) -> None:
    out.mkdir(parents=True, exist_ok=True)
    obs = read_obs(src, ["donor", "day", "pool"])
    obs["day"] = pd.Categorical(obs["day"].astype(str), categories=DAY_ORDER, ordered=True)

    pools = obs.groupby("pool", observed=True).agg(
        n_cells=("day", "size"),
        n_donors=("donor", "nunique"),
        n_days=("day", "nunique"),
        days=("day", lambda s: ",".join(d for d in DAY_ORDER if d in set(s.astype(str)))),
        donors=("donor", lambda s: ",".join(sorted(set(s.astype(str))))),
    ).sort_values(["n_days", "n_cells"])
    pools.to_csv(out / "qc_pool_summary.csv")

    sizes = pd.crosstab(obs["donor"], obs["day"])
    sizes = sizes.loc[sorted(sizes.index, key=lambda d: int(d.split("_")[-1]))]
    sizes.to_csv(out / "qc_sample_sizes.csv")

    # Summary for the Methods text
    n_pools = len(pools)
    print(f"{len(obs)} cells, {obs['donor'].nunique()} donors, {(sizes > 0).values.sum()} samples, {n_pools} pools")
    print("days per pool:", pools["n_days"].value_counts().sort_index().to_dict())
    print("donors per pool:", pools["n_donors"].value_counts().sort_index().to_dict())
    print("pools per day:", obs.groupby("day", observed=True)["pool"].nunique().to_dict())
    single_day = pools.index[pools["n_days"] < 2].tolist()
    print("pools with only one day:", single_day if single_day else "none -> visit is not confounded with pool")
    print("\ncells per sample (donor x day):")
    print(sizes.to_string())


STEPS = {"main": make_main, "pilot": make_pilot, "synth": make_synth, "qc": qc_tables}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build the project datasets and QC tables.")
    ap.add_argument("step", choices=[*STEPS, "all"])
    step = ap.parse_args().step
    for name in STEPS if step == "all" else [step]:
        print(f"\n===== {name} =====")
        STEPS[name]()
