"""Compare validation-visit predictions against observed RNA profiles."""

from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem, sparse_dataset
from scipy import sparse


def read_main_splits(path: str | Path) -> tuple[ad.AnnData, ad.AnnData]:
    """Read only the registered training and validation count rows from an h5ad."""
    with h5py.File(path, "r") as source:
        obs = read_elem(source["obs"])
        var = read_elem(source["var"])
        layer = source["layers/counts"]
        counts = sparse_dataset(layer) if isinstance(layer, h5py.Group) else layer
        subsets = []
        for split in ("train", "val"):
            rows = np.flatnonzero(obs["split"].eq(split).to_numpy())
            if len(rows) == 0:
                raise ValueError(f"main data contain no rows assigned to {split!r}.")
            split_obs = obs.iloc[rows].copy()
            for col in split_obs.select_dtypes(include="category"):
                split_obs[col] = split_obs[col].cat.remove_unused_categories()
            matrix = counts[rows, :]
            subsets.append(ad.AnnData(X=matrix, obs=split_obs, var=var.copy(), layers={"counts": matrix}))
    train, validation = subsets
    train_pairs = set(train.obs[["donor", "day"]].itertuples(index=False, name=None))
    val_pairs = set(validation.obs[["donor", "day"]].itertuples(index=False, name=None))
    if train_pairs.intersection(val_pairs):
        raise ValueError("Training rows contain a validation donor-day pair.")
    if set(train.obs["sample"]).intersection(validation.obs["sample"]):
        raise ValueError("Training rows contain a validation sample ID.")
    return train, validation


def _profiles(adata: ad.AnnData, library_size: float) -> tuple[pd.DataFrame, pd.Series]:
    counts = adata.layers["counts"]
    sizes = np.asarray(counts.sum(axis=1)).ravel()
    keep = (sizes > 0) & adata.obs["cell_type"].notna().to_numpy()
    counts = counts[keep]
    scales = library_size / sizes[keep]
    cell_types = adata.obs.loc[keep, "cell_type"].astype(str)
    normalized = sparse.diags(scales) @ counts
    by_type = cell_types.value_counts().sort_index()
    means = [np.asarray(normalized[cell_types.eq(label).to_numpy()].mean(axis=0)).ravel() for label in by_type.index]
    return pd.DataFrame(means, index=by_type.index, columns=adata.var_names), by_type


def _pearson(predicted: np.ndarray, observed: np.ndarray) -> float:
    first = predicted - predicted.mean()
    second = observed - observed.mean()
    normalizer = np.sqrt(np.sum(first ** 2) * np.sum(second ** 2))
    return float(np.sum(first * second) / normalizer) if normalizer > 0 else float("nan")


def evaluate_validation(model, validation: ad.AnnData, min_cells: int = 5) -> pd.DataFrame:
    """Score every supported validation donor-day/cell type with equal gene weight.

    Levels compare normalized mean profiles. Changes compare the model's predicted
    target minus predicted baseline with observed target minus observed baseline.
    Baseline persistence is the observed training-baseline profile (zero change).
    """
    if min_cells < 1:
        raise ValueError("min_cells must be positive.")
    if not validation.obs["split"].eq("val").all() or not model.adata.obs["split"].eq("train").all():
        raise ValueError("Prediction evaluation requires a training-only model and validation-only targets.")
    if not model.adata.var_names.equals(validation.var_names):
        raise ValueError("Validation genes must match the model's genes and their order.")

    rows = []
    library_size = 10_000
    train_obs = model.adata.obs
    visits = validation.obs[["donor", "day"]].drop_duplicates().astype(str)
    for donor, day in visits.sort_values(["donor", "day"]).itertuples(index=False, name=None):
        visit_rows = validation.obs["donor"].eq(donor) & validation.obs["day"].eq(day)
        baseline_rows = train_obs["donor"].eq(donor) & train_obs["day"].eq(model.baseline_day_)
        baseline, baseline_n = _profiles(model.adata[baseline_rows], library_size)
        observed, observed_n = _profiles(validation[visit_rows], library_size)
        predicted = model.predict_heldout(donor, day, library_size=library_size, batch_size=256)
        supported = baseline_n.index[baseline_n.ge(min_cells)].intersection(observed_n.index[observed_n.ge(min_cells)])
        if not len(supported):
            raise ValueError(f"No cell type has at least {min_cells} baseline and validation cells for {donor} {day}.")

        for cell_type in supported:
            profile = predicted.loc[predicted["cell_type"].eq(cell_type)].set_index("gene")
            if not profile.index.is_unique or len(profile) != len(validation.var_names):
                raise ValueError(f"The predicted gene profile is incomplete for {donor} {day}, {cell_type}.")
            profile = profile.loc[validation.var_names]
            y = observed.loc[cell_type].to_numpy()
            y_baseline = baseline.loc[cell_type].to_numpy()
            y_delta = y - y_baseline
            pred_level = profile["predicted_expression"].to_numpy()
            pred_delta = profile["predicted_change"].to_numpy()
            rows.append({
                "donor": donor,
                "day": day,
                "cell_type": cell_type,
                "n_baseline_cells": int(baseline_n[cell_type]),
                "n_validation_cells": int(observed_n[cell_type]),
                "level_pearson": _pearson(pred_level, y),
                "change_pearson": _pearson(pred_delta, y_delta),
                "persistence_level_pearson": _pearson(y_baseline, y),
                "change_mae": float(np.abs(pred_delta - y_delta).mean()),
                "persistence_change_mae": float(np.abs(y_delta).mean()),
            })
    return pd.DataFrame(rows)
