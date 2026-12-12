"""Compare validation-visit predictions against observed RNA profiles."""

from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem, sparse_dataset
from scipy import sparse


def _read_split_counts(source, obs, train_rows, validation_rows):
    var = read_elem(source["var"])
    layer = source["layers/counts"]
    counts = sparse_dataset(layer) if isinstance(layer, h5py.Group) else layer
    subsets = []
    for split, mask in (("train", train_rows), ("val", validation_rows)):
        rows = np.flatnonzero(mask.to_numpy())
        if len(rows) == 0:
            raise ValueError(f"main data contain no rows assigned to {split!r}.")
        split_obs = obs.iloc[rows].copy()
        if not split_obs["split"].eq(split).all():
            split_obs["split"] = pd.Categorical(np.repeat(split, len(rows)))
        for col in split_obs.select_dtypes(include="category"):
            split_obs[col] = split_obs[col].cat.remove_unused_categories()
        matrix = counts[rows, :]
        subsets.append(ad.AnnData(X=matrix, obs=split_obs, var=var.copy(), layers={"counts": matrix}))
    train, validation = subsets
    if train.obs["sample"].isin(validation.obs["sample"]).any():
        raise ValueError("Training rows contain a validation sample ID.")
    return train, validation


def read_main_splits(path: str | Path) -> tuple[ad.AnnData, ad.AnnData]:
    """Read only the registered training and validation count rows from an h5ad."""
    with h5py.File(path, "r") as source:
        obs = read_elem(source["obs"])
        train, validation = _read_split_counts(source, obs, obs["split"].eq("train"), obs["split"].eq("val"))
    train_pairs = set(train.obs[["donor", "day"]].itertuples(index=False, name=None))
    val_pairs = set(validation.obs[["donor", "day"]].itertuples(index=False, name=None))
    if train_pairs.intersection(val_pairs):
        raise ValueError("Training rows contain a validation donor-day pair.")
    return train, validation


def read_interior_day_split(
    path: str | Path, holdout_day: str, *, baseline_day: str = "D-1", time_key: str | None = None,
) -> tuple[ad.AnnData, ad.AnnData, float]:
    """Use all cells on one day for validation and only original train rows on other days.

    Return training data, validation data, and the held-out day in days since
    baseline. The supplied gene panel is fixed for this fold.
    """
    from .model import _day_time_mapping

    with h5py.File(path, "r") as source:
        obs = read_elem(source["obs"])
        day = obs["day"].astype(str)
        times = _day_time_mapping(obs, "day", time_key)
        if holdout_day not in times.index or holdout_day == baseline_day:
            raise ValueError("Hold out an observed non-baseline day.")
        validation_rows = day.eq(holdout_day)
        train_rows = obs["split"].eq("train") & ~validation_rows
        train_times = times.loc[pd.unique(day[train_rows])]
        target_time = times.loc[holdout_day]
        if not train_times.min() < target_time < train_times.max():
            raise ValueError("The held-out day must fall strictly between fitted visit times.")
        if baseline_day not in train_times.index:
            raise ValueError("The baseline day must be present in the training split.")
        missing_donors = set(obs.loc[validation_rows, "donor"]) - set(obs.loc[train_rows, "donor"])
        if missing_donors:
            raise ValueError(f"Held-out donors are missing from the training split: {sorted(missing_donors)}.")
        train, validation = _read_split_counts(source, obs, train_rows, validation_rows)
    return train, validation, float(target_time - train_times.loc[baseline_day])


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


def evaluate_validation(
    model, validation: ad.AnnData, min_cells: int = 5, *, elapsed_days: float | None = None,
) -> pd.DataFrame:
    """Score every supported validation donor-day/cell type with equal gene weight.

    Levels compare normalized mean profiles. Changes compare the model's predicted
    target minus predicted baseline with observed target minus observed baseline.
    Baseline persistence is the observed training-baseline profile (zero change).
    Pass elapsed_days to score a single day with an explicit baseline-relative time.
    """
    if min_cells < 1:
        raise ValueError("min_cells must be positive.")
    if not validation.obs["split"].eq("val").all() or not model.adata.obs["split"].eq("train").all():
        raise ValueError("Prediction evaluation requires a training-only model and validation-only targets.")
    if not model.adata.var_names.equals(validation.var_names):
        raise ValueError("Validation genes must match the model's genes and their order.")

    rows = []
    library_size = 10_000
    train_visits = model.adata.obs[["donor", "day"]].astype(str)
    validation_visits = validation.obs[["donor", "day"]].astype(str)
    visits = validation_visits.drop_duplicates()
    prediction_options = {}
    if elapsed_days is not None:
        if visits["day"].nunique() != 1:
            raise ValueError("An explicit elapsed time applies to a single validation day.")
        prediction_options["elapsed_days"] = elapsed_days
    for donor, day in visits.sort_values(["donor", "day"]).itertuples(index=False, name=None):
        visit_rows = validation_visits["donor"].eq(donor) & validation_visits["day"].eq(day)
        baseline_rows = train_visits["donor"].eq(donor) & train_visits["day"].eq(model.baseline_day_)
        baseline, baseline_n = _profiles(model.adata[baseline_rows], library_size)
        observed, observed_n = _profiles(validation[visit_rows], library_size)
        predicted = model.predict_heldout(
            donor, day, library_size=library_size, batch_size=256, **prediction_options,
        )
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
