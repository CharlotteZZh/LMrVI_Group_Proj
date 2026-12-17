"""Counterfactual summaries and baseline-only predictions for longitudinal MrVI.

These functions analyse a fitted model; they do not fit parameters or inspect
held-out expression.  Variance shares and normalized pseudobulks use explicit
conventions so that the evaluation can compare like with like.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr


_SCORE_COLUMNS = [
    "cell_id",
    "var_patient",
    "var_time",
    "var_specific",
    "share_patient",
    "share_time",
    "share_specific",
    "n_admissible_samples",
]


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a positive integer.")
    if value < 1:
        raise ValueError(f"{name} must be at least 1.")
    return int(value)


def _require_trained(model: Any) -> None:
    if not getattr(model, "is_trained", False):
        raise ValueError("Fit or load a trained LMrVI model before running this analysis.")
    if model.adata.n_obs == 0:
        raise ValueError("The model has no registered training cells.")
    if not model.adata.obs_names.is_unique or not model.adata.var_names.is_unique:
        raise ValueError("Registered cell IDs and gene IDs must be unique.")
    # A model registered on all cells would make even baseline selection leak
    # held-out information through its fitted weights and global batch mixture.
    if "split" in model.adata.obs:
        split = model.adata.obs["split"]
        if split.isna().any() or not split.eq("train").all():
            raise ValueError("The fitted model must contain training cells only (split='train').")


def _resolve_indices(indices: Any, n_obs: int, *, name: str = "indices") -> np.ndarray:
    if indices is None:
        return np.arange(n_obs, dtype=np.int64)
    if isinstance(indices, slice):
        selected = np.arange(n_obs, dtype=np.int64)[indices]
    else:
        selected = np.asarray(indices)
        if selected.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional positional indices or a Boolean mask.")
        if selected.dtype.kind == "b":
            if len(selected) != n_obs:
                raise ValueError(f"The Boolean {name} must have one entry per registered cell.")
            selected = np.flatnonzero(selected)
        elif selected.dtype.kind not in "iu":
            raise TypeError(f"{name} must contain integer positions, not cell labels or floats.")
    if selected.size == 0:
        raise ValueError(f"{name} selected no cells.")
    if np.any(selected < 0) or np.any(selected >= n_obs):
        raise IndexError(f"{name} contains a position outside the registered AnnData.")
    selected = selected.astype(np.int64, copy=False)
    if len(np.unique(selected)) != len(selected):
        raise ValueError(f"{name} contains duplicate cells.")
    return selected


def _category_names(model: Any, attr: str) -> pd.Index:
    values = np.asarray(getattr(model, attr))
    if values.ndim != 1 or not len(values):
        raise ValueError(f"model.{attr} must be a nonempty one-dimensional category mapping.")
    names = pd.Index(values)
    if not names.is_unique or names.hasnans:
        raise ValueError(f"model.{attr} contains duplicate or missing labels.")
    return names


def _sample_grid(model: Any) -> tuple[pd.Index, np.ndarray, np.ndarray]:
    samples = _category_names(model, "sample_order")
    donors = _category_names(model, "donor_names_")
    days = _category_names(model, "day_names_")
    codes = []
    for attr, n_categories in (
        ("sample_donor_codes_", len(donors)),
        ("sample_day_codes_", len(days)),
    ):
        array = np.asarray(getattr(model, attr))
        if array.ndim != 1 or len(array) != len(samples) or array.dtype.kind not in "iu":
            raise ValueError(f"model.{attr} must have one integer code per trained sample.")
        if np.any(array < 0) or np.any(array >= n_categories):
            raise ValueError(f"model.{attr} contains an invalid category code.")
        codes.append(array.astype(np.int64, copy=False))
    pairs = list(zip(codes[0].tolist(), codes[1].tolist()))
    if len(set(pairs)) != len(pairs):
        raise ValueError("Each trained sample must identify a unique donor x day pair.")
    return samples, codes[0], codes[1]


def _mask_frame(mask: Any) -> pd.DataFrame:
    """Require labels and actual Boolean values; never guess an array's order."""
    if isinstance(mask, xr.DataArray):
        if mask.ndim != 2:
            raise ValueError("The admissibility DataArray must have exactly two dimensions.")
        cell_dims = [d for d in mask.dims if d in {"cell_name", "cell_id", "cell"}]
        sample_dims = [d for d in mask.dims if d in {"sample", "sample_name", "sample_id"}]
        if len(cell_dims) != 1 or len(sample_dims) != 1:
            raise ValueError(
                "Name the mask dimensions cell_name (or cell_id) and sample; "
                "rename them explicitly before passing an ambiguous DataArray."
            )
        cell_dim, sample_dim = cell_dims[0], sample_dims[0]
        if cell_dim not in mask.coords or sample_dim not in mask.coords:
            raise ValueError("Both mask dimensions need explicit cell/sample label coordinates.")
        mask = mask.transpose(cell_dim, sample_dim)
        frame = pd.DataFrame(
            mask.values,
            index=pd.Index(mask.coords[cell_dim].values),
            columns=pd.Index(mask.coords[sample_dim].values),
        )
    elif isinstance(mask, pd.DataFrame):
        frame = mask
    else:
        raise TypeError(
            "admissibility_mask must be a labelled xarray.DataArray or pandas.DataFrame "
            "(rows=cells, columns=samples); unlabelled arrays are not accepted."
        )
    for axis, labels in (("cell", frame.index), ("sample", frame.columns)):
        if isinstance(labels, pd.MultiIndex) or not labels.is_unique or labels.hasnans:
            raise ValueError(f"The mask {axis} labels must be unique, nonmissing scalar labels.")
    if frame.isna().any().any():
        raise ValueError("The admissibility mask contains missing values.")
    if not all(pd.api.types.is_bool_dtype(dtype) for dtype in frame.dtypes):
        raise TypeError("The admissibility mask must contain Boolean values, not 0/1 or strings.")
    return frame


def _align_mask(mask: Any, cell_ids: pd.Index, samples: pd.Index) -> np.ndarray:
    frame = _mask_frame(mask)
    missing_cells = cell_ids[~cell_ids.isin(frame.index)]
    missing_samples = samples[~samples.isin(frame.columns)]
    if len(missing_cells) or len(missing_samples):
        raise ValueError(
            "The admissibility mask is missing requested labels: "
            f"{len(missing_cells)} cells and {len(missing_samples)} trained samples."
        )
    # Extra rows/columns may belong to the full shared mask. Reorder by labels,
    # never by their position, and use only the actual trained sample grid.
    return frame.loc[cell_ids, samples].to_numpy(dtype=bool, copy=True)


def _component_arrays(components: Mapping[str, Any], n_rows: int) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    latent_dim = None
    for name in ("z_base", "a", "b", "c", "z"):
        if name not in components:
            raise ValueError(f"model.get_components did not return {name!r}.")
        array = np.asarray(components[name])
        if array.ndim != 2 or array.shape[0] != n_rows:
            raise ValueError(f"Component {name!r} must have shape (n_requested_cells, n_latent_z).")
        if not np.isfinite(array).all():
            raise ValueError(f"Component {name!r} contains non-finite values.")
        if latent_dim is None:
            latent_dim = array.shape[1]
        if array.shape[1] != latent_dim:
            raise ValueError("All components must have the same z-space dimension.")
        arrays[name] = array
    return arrays


def _write_table(table: pd.DataFrame, output_path: Any) -> None:
    if output_path is None:
        return
    path = Path(output_path)
    if path.suffix.lower() not in {"", ".csv", ".tsv"}:
        raise ValueError("output_path must have a .csv or .tsv extension.")
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, sep="\t" if path.suffix.lower() == ".tsv" else ",")
    # CSV/TSV cannot preserve DataFrame.attrs. Keep the scoring/normalization
    # conventions beside the handoff so they survive a round trip through disk.
    path.with_suffix(path.suffix + ".metadata.json").write_text(
        json.dumps(table.attrs, indent=2, default=str) + "\n"
    )


def decompose(
    model: Any,
    *,
    admissibility_mask: xr.DataArray | pd.DataFrame | None = None,
    indices: Any = None,
    batch_size: int = 128,
    min_admissible: int = 2,
    output_path: Any = None,
    admissibility_kwargs: Mapping[str, Any] | None = None,
    mask_label: str | None = None,
) -> pd.DataFrame:
    """Summarize patient/time/specific shifts across *trained* donor x day samples.

    For every selected training cell, keep its posterior-mean ``u`` fixed and
    evaluate ``a``, ``b``, and ``c`` at every sample in ``model.sample_order``.
    Apply one common cell/sample admissibility mask to all three components.
    Each raw score is population variance across those samples (``ddof=0``),
    summed over z-space dimensions. Samples have equal weight; this is neither
    donor-balanced nor a Cartesian expansion into unseen donor/day pairs.

    Pass the labelled vanilla-MrVI mask for exact mask reuse. Its row and
    column orders may differ: labels are aligned explicitly. Missing, duplicate,
    or non-Boolean mask entries raise. Without a supplied mask, the inherited
    MrVI ``get_outlier_cell_sample_pairs`` routine is run on the full registered
    training data, using all available cells per sample by default. This is the
    same procedure on *this model's u*, not necessarily vanilla MrVI's mask.
    Optional ``admissibility_kwargs`` configure that routine, not a substitute
    heuristic; an explicitly requested subsample follows MrVI's sampling logic.

    Cells with fewer than ``min_admissible`` samples receive NaN scores/shares.
    Zero total component variance gives raw zeros and NaN shares. Shares divide
    by ``Var(a)+Var(b)+Var(c)``, not ``Var(a+b+c)``; covariance terms generally
    make those quantities different. Rank raw scores for benchmarking and use
    shares only for visualization. Output adds ``n_admissible_samples`` to the
    seven agreed handoff columns. Metadata are attached in ``DataFrame.attrs``;
    a file export also writes a ``.metadata.json`` sidecar.
    """
    _require_trained(model)
    batch_size = _positive_integer(batch_size, "batch_size")
    min_admissible = _positive_integer(min_admissible, "min_admissible")
    selected = _resolve_indices(indices, model.adata.n_obs)
    cell_ids = pd.Index(model.adata.obs_names[selected])
    samples, donor_codes, day_codes = _sample_grid(model)
    n_samples = len(samples)

    mask_parameters: dict[str, Any] | None = None
    if admissibility_mask is None:
        kwargs = dict(admissibility_kwargs or {})
        if "adata" in kwargs:
            raise ValueError("Admissibility must use the model's full registered training AnnData.")
        kwargs.setdefault("subsample_size", None)
        requested_batch_size = kwargs.pop("batch_size", batch_size)
        kwargs["batch_size"] = min(
            _positive_integer(requested_batch_size, "admissibility batch_size"), model.adata.n_obs
        )
        sample_counts = model.adata.obs[model.sample_key].value_counts()
        if sample_counts[sample_counts > 0].min() < 2:
            raise ValueError("Inherited MrVI admissibility needs at least two cells per trained sample.")
        result = model.get_outlier_cell_sample_pairs(**kwargs)
        if "is_admissible" not in result:
            raise ValueError("The inherited MrVI routine did not return 'is_admissible'.")
        admissibility_mask = result["is_admissible"]
        mask_source = "model_specific_inherited_mrvi_admissibility"
        mask_parameters = kwargs
    else:
        if admissibility_kwargs is not None:
            raise ValueError("admissibility_kwargs cannot be used with an external mask.")
        mask_source = "external_labelled_mask"
    mask = _align_mask(admissibility_mask, cell_ids, samples)
    n_admissible = mask.sum(axis=1)
    raw = np.full((len(selected), 3), np.nan, dtype=np.float64)

    # The N x latent_u array is small (about 2 MB for 50k cells x 10
    # float32 coordinates). One inference call reuses its JIT function across
    # minibatches instead of constructing/recompiling one closure per block.
    u_all = np.asarray(model.get_latent_representation(
        indices=selected, batch_size=batch_size, use_mean=True, give_z=False
    ))
    if u_all.ndim != 2 or len(u_all) != len(selected) or not np.isfinite(u_all).all():
        raise ValueError("The model returned invalid posterior-mean u representations.")

    for start in range(0, len(selected), batch_size):
        stop = min(start + batch_size, len(selected))
        u = u_all[start:stop]
        n_cells = len(u)
        arrays = _component_arrays(model.get_components(
            np.repeat(u, n_samples, axis=0),
            np.tile(donor_codes, n_cells),
            np.tile(day_codes, n_cells),
            sample_codes=np.tile(np.arange(n_samples, dtype=np.int64), n_cells),
            include_specific=True,
        ), n_cells * n_samples)
        block_mask = mask[start:stop]
        for column, name in enumerate(("a", "b", "c")):
            values = arrays[name].reshape(n_cells, n_samples, -1).astype(np.float64)
            for row in range(n_cells):
                if n_admissible[start + row] >= min_admissible:
                    raw[start + row, column] = values[row, block_mask[row]].var(axis=0, ddof=0).sum()

    shares = np.full_like(raw, np.nan)
    total = raw.sum(axis=1)
    valid = np.isfinite(total) & (total > 0)
    shares[valid] = raw[valid] / total[valid, None]
    table = pd.DataFrame({
        "cell_id": cell_ids.to_numpy(),
        "var_patient": raw[:, 0], "var_time": raw[:, 1], "var_specific": raw[:, 2],
        "share_patient": shares[:, 0], "share_time": shares[:, 1], "share_specific": shares[:, 2],
        "n_admissible_samples": n_admissible,
    }, columns=_SCORE_COLUMNS)
    table.attrs = {
        "variance_ddof": 0,
        "variance_definition": "sum over latent dimensions of variance across admissible trained samples",
        "sample_weighting": "equal weight per observed trained donor x day sample",
        "sample_order": samples.tolist(),
        "admissibility_source": mask_source,
        "admissibility_label": mask_label,
        "admissibility_parameters": mask_parameters,
        "min_admissible": min_admissible,
        "insufficient_samples": "raw scores and shares are NaN",
        "zero_total_variance": "raw zeros; shares are NaN",
        "shares_denominator": "var_patient + var_time + var_specific; excludes covariance terms",
        "ranking_scores": ["var_patient", "var_time", "var_specific"],
    }
    _write_table(table, output_path)
    return table


def _lookup_category(names: pd.Index, value: Any, name: str) -> int:
    matches = np.flatnonzero(names == value)
    if len(matches) != 1:
        raise ValueError(f"Unknown {name} {value!r}; it must be a category learned from training samples.")
    return int(matches[0])


def _training_batch_mixture(model: Any, batch_weights: Any) -> tuple[pd.Index, np.ndarray]:
    registry = model.adata_manager.get_state_registry("batch")
    labels = pd.Index(np.asarray(registry.categorical_mapping))
    if not labels.is_unique or labels.hasnans or not len(labels):
        raise ValueError("The fitted model has an invalid batch category mapping.")
    codes = np.asarray(model.adata_manager.get_from_registry("batch")).reshape(-1)
    if len(codes) != model.adata.n_obs or not np.isfinite(codes).all():
        raise ValueError("The registered training batch codes are invalid.")
    if not np.array_equal(codes, codes.astype(np.int64)):
        raise ValueError("The registered training batch codes must be integers.")
    codes = codes.astype(np.int64)
    if np.any(codes < 0) or np.any(codes >= len(labels)):
        raise ValueError("The registered training batch codes are outside the batch mapping.")
    counts = np.bincount(codes, minlength=len(labels))
    if batch_weights is None:
        weights = counts.astype(np.float64)
    else:
        if isinstance(batch_weights, Mapping):
            supplied = pd.Series(dict(batch_weights), dtype=float)
        elif isinstance(batch_weights, pd.Series):
            supplied = batch_weights
        else:
            raise TypeError("batch_weights must be a labelled mapping or Series indexed by training pool.")
        if not supplied.index.is_unique or supplied.index.hasnans:
            raise ValueError("batch_weights has duplicate or missing pool labels.")
        if len(labels.difference(supplied.index)) or len(supplied.index.difference(labels)):
            raise ValueError("batch_weights must label every registered training pool, with no unknown pools.")
        weights = supplied.loc[labels].to_numpy(dtype=float)
    if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("batch_weights must be finite, nonnegative, and have positive total weight.")
    if np.any((weights > 0) & (counts == 0)):
        raise ValueError("A pool without registered training cells cannot receive positive weight.")
    return labels, weights / weights.sum()


def _decode_mixture(
    bound_module: Any, z: np.ndarray, library_size: float, weights: np.ndarray, n_genes: int
) -> np.ndarray:
    import jax.numpy as jnp

    expected = np.zeros((len(z), n_genes), dtype=np.float64)
    size_factor = jnp.full((len(z), 1), library_size)
    for batch_code in np.flatnonzero(weights > 0):
        batch_column = jnp.full((len(z), 1), int(batch_code), dtype=jnp.int32)
        distribution = bound_module.px(
            jnp.asarray(z), batch_column, size_factor=size_factor, training=False
        )
        mean = np.asarray(distribution.mean)
        if mean.shape != expected.shape or not np.isfinite(mean).all() or np.any(mean < 0):
            raise ValueError("The decoder returned invalid expected counts.")
        expected += weights[batch_code] * mean
    return expected


def predict_heldout(
    model: Any,
    donor: Any,
    day: Any = None,
    *,
    elapsed_days: float | None = None,
    cell_type_key: str = "cell_type",
    baseline_indices: Any = None,
    library_size: float = 10_000,
    batch_weights: Mapping[Any, float] | pd.Series | None = None,
    batch_size: int = 128,
    output_path: Any = None,
    blend_specific: bool = False,
    anchor_day: Any = None,
) -> pd.DataFrame:
    """Predict an unseen donor/day from that donor's *training baseline* cells.

    Keep each selected baseline cell's posterior-mean ``u`` and evaluate
    ``z_base+a+b`` at the target time, with ``c`` set to zero. Discrete time
    requires a fitted day label. Linear time also accepts a new label with an
    inferable time, or numeric ``elapsed_days`` measured from baseline. Supply
    a label with ``elapsed_days`` to identify a new visit whose label lacks a
    numeric time. An unseen donor or a donor/time present in training is rejected.
    ``baseline_indices``, if supplied, are unique positional indices into the
    registered training AnnData and every selected cell must be that donor's
    baseline cell. No target expression, pool, library size, or cell-type
    composition is read or inferred from held-out cells.

    Decode at one fixed ``library_size`` over the *modeled gene panel* (e.g.
    2,000 HVGs), averaging over a fixed global training-pool mixture. By default
    pool weights are their cell fractions in the registered training data;
    optional labelled weights use the same registered pools and are normalized
    to sum to one. The same mixture/scale is used for target and baseline.

    Return a long table of **mean normalized expected counts per baseline cell
    within cell type**, not an estimated total count pseudobulk. The evaluation must
    compare against the mean of per-cell normalized observed counts on the same
    modeled genes: ``mean_i(library_size * x_i / sum_genes(x_i))`` within cell
    type. Normalizing a sum of raw counts instead would weight deeper cells
    more heavily and is a different convention. ``predicted_baseline`` also uses c=0;
    ``predicted_change = predicted_expression - predicted_baseline``. Only cell
    types present among the selected baseline cells can be predicted. The cell
    count column records baseline support, not a predicted target abundance.
    Metadata/optional CSV or TSV sidecar follow :func:`decompose`.
    """
    _require_trained(model)
    batch_size = _positive_integer(batch_size, "batch_size")
    if isinstance(library_size, (bool, np.bool_)) or not np.isscalar(library_size):
        raise TypeError("library_size must be a positive finite number.")
    library_size = float(library_size)
    if not np.isfinite(library_size) or library_size <= 0:
        raise ValueError("library_size must be a positive finite number.")
    _, sample_donors, sample_days = _sample_grid(model)
    donors = _category_names(model, "donor_names_")
    days = _category_names(model, "day_names_")
    donor_code = _lookup_category(donors, str(donor), "donor")
    donor_days = sample_days[sample_donors == donor_code]
    if day is None and elapsed_days is None:
        raise ValueError("Provide a target day label or elapsed_days.")
    target_day = str(day) if day is not None else None
    target_elapsed = None
    if getattr(model, "time_mode_", "discrete") in ("linear", "interpolate"):
        day_code = days.get_loc(target_day) if target_day in days else None
        if elapsed_days is None:
            target_elapsed = model._elapsed_day(target_day)
        else:
            if isinstance(elapsed_days, (bool, np.bool_)) or not isinstance(elapsed_days, Real):
                raise TypeError("elapsed_days must be a finite numeric scalar.")
            target_elapsed = float(elapsed_days)
            if not np.isfinite(target_elapsed) or abs(target_elapsed) > np.finfo(np.float32).max:
                raise ValueError("elapsed_days must be finite in float32.")
        fitted_times = np.asarray(model.day_elapsed_, dtype=np.float32)
        target_time = np.float32(target_elapsed)
        if day_code is not None and fitted_times[day_code] != target_time:
            raise ValueError("elapsed_days must match the fitted time for the supplied day label.")
        in_training = np.any(fitted_times[donor_days] == target_time)
        if target_day is None:
            target_day = target_elapsed
    else:
        if elapsed_days is not None:
            raise ValueError("elapsed_days needs time_mode='linear' or 'interpolate'.")
        day_code = _lookup_category(days, target_day, "day")
        in_training = np.any(donor_days == day_code)
    if in_training:
        raise ValueError("The requested donor x day pair was present in training; it is not held out.")
    baseline_code = int(model.baseline_day_code_)
    if baseline_code < 0 or baseline_code >= len(days):
        raise ValueError("The model has an invalid baseline day code.")
    baseline_day = days[baseline_code]
    if anchor_day is not None:
        # Start from this donor's cells at another fitted visit; "baseline" outputs
        # (predicted_baseline, predicted_change) are then relative to that visit.
        baseline_code = int(days.get_loc(str(anchor_day)))
        baseline_day = days[baseline_code]
    obs = model.adata.obs
    for key in (model.donor_key_, model.day_key_, cell_type_key):
        if key not in obs:
            raise KeyError(f"The registered training metadata are missing {key!r}.")
    eligible = (obs[model.donor_key_].astype(str).eq(donors[donor_code])
                & obs[model.day_key_].astype(str).eq(baseline_day))
    selected = (
        np.flatnonzero(eligible.to_numpy()) if baseline_indices is None
        else _resolve_indices(baseline_indices, model.adata.n_obs, name="baseline_indices")
    )
    if not len(selected):
        raise ValueError("No training baseline cells are available for the requested donor.")
    if not eligible.iloc[selected].all():
        raise ValueError("baseline_indices must select only this donor's registered training baseline cells.")
    specific_plan = None
    if blend_specific:
        # Patient trajectory: blend this donor's own c from its fitted visits just
        # before and after the target time; the baseline uses its own c as well.
        if getattr(model, "day_elapsed_", None) is None:
            raise ValueError("blend_specific needs numeric visit times.")
        elapsed = np.asarray(model.day_elapsed_, dtype=np.float64)
        t_target = float(target_elapsed) if target_elapsed is not None else float(elapsed[day_code])
        own = np.flatnonzero(sample_donors == donor_code)
        own_times = elapsed[sample_days[own]]
        before, after = own[own_times < t_target], own[own_times > t_target]
        base_sample = own[sample_days[own] == baseline_code]
        if len(before) and len(after) and len(base_sample) == 1:
            s0 = int(before[np.argmax(elapsed[sample_days[before]])])
            s1 = int(after[np.argmin(elapsed[sample_days[after]])])
            t0, t1 = elapsed[sample_days[s0]], elapsed[sample_days[s1]]
            specific_plan = (s0, s1, (t_target - t0) / (t1 - t0), int(base_sample[0]))
    cell_type_values = obs[cell_type_key].iloc[selected]
    if cell_type_values.isna().any():
        raise ValueError("Selected baseline cells have missing cell-type labels.")
    cell_types = pd.Index(pd.unique(cell_type_values))
    batch_names, weights = _training_batch_mixture(model, batch_weights)
    bound = model.module.as_bound()
    n_genes = model.adata.n_vars
    totals = np.zeros((len(cell_types), n_genes), dtype=np.float64)
    baseline_totals = np.zeros_like(totals)
    counts = np.zeros(len(cell_types), dtype=np.int64)

    for start in range(0, len(selected), batch_size):
        stop = min(start + batch_size, len(selected))
        block = selected[start:stop]
        u = np.asarray(model.get_latent_representation(
            indices=block, batch_size=batch_size, use_mean=True, give_z=False
        ))
        if u.ndim != 2 or len(u) != len(block) or not np.isfinite(u).all():
            raise ValueError("The model returned invalid baseline posterior-mean u representations.")
        donor_column = np.full(len(block), donor_code, dtype=np.int64)
        target_args = (
            {"day_codes": np.full(len(block), day_code, dtype=np.int64)}
            if target_elapsed is None else {"elapsed_days": target_elapsed}
        )
        target = _component_arrays(model.get_components(
            u, donor_column, sample_codes=None, include_specific=False, **target_args,
        ), len(block))
        baseline = _component_arrays(model.get_components(
            u, donor_column, np.full(len(block), baseline_code, dtype=np.int64),
            sample_codes=None, include_specific=False,
        ), len(block))
        if np.any(target["c"] != 0) or np.any(baseline["c"] != 0):
            raise ValueError("Held-out prediction requires the specific component c to be exactly zero.")
        if specific_plan is not None:
            def own_c(sample):
                return _component_arrays(model.get_components(
                    u, donor_column, np.full(len(block), sample_days[sample], dtype=np.int64),
                    sample_codes=np.full(len(block), sample, dtype=np.int64), include_specific=True,
                ), len(block))["c"]
            s0, s1, w, s_base = specific_plan
            target["z"] = target["z"] + (1 - w) * own_c(s0) + w * own_c(s1)
            baseline["z"] = baseline["z"] + own_c(s_base)
        target_mean = _decode_mixture(bound, target["z"], library_size, weights, n_genes)
        baseline_mean = _decode_mixture(bound, baseline["z"], library_size, weights, n_genes)
        labels = cell_type_values.iloc[start:stop].to_numpy()
        for type_code, label in enumerate(cell_types):
            selected_type = labels == label
            if np.any(selected_type):
                totals[type_code] += target_mean[selected_type].sum(axis=0)
                baseline_totals[type_code] += baseline_mean[selected_type].sum(axis=0)
                counts[type_code] += int(selected_type.sum())

    predicted = totals / counts[:, None]
    predicted_baseline = baseline_totals / counts[:, None]
    table = pd.DataFrame({
        "donor": np.repeat(donors[donor_code], len(cell_types) * n_genes),
        "day": np.repeat(target_day, len(cell_types) * n_genes),
        "cell_type": np.repeat(cell_types.to_numpy(), n_genes),
        "gene": np.tile(model.adata.var_names.to_numpy(), len(cell_types)),
        "predicted_expression": predicted.reshape(-1),
        "predicted_baseline": predicted_baseline.reshape(-1),
        "predicted_change": (predicted - predicted_baseline).reshape(-1),
        "n_baseline_cells": np.repeat(counts, n_genes),
        "library_size": library_size,
    })
    prediction_target = {"donor": donors[donor_code], "day": target_day}
    if target_elapsed is not None:
        prediction_target["elapsed_days"] = target_elapsed
    table.attrs = {
        "prediction_target": prediction_target,
        "baseline_day": baseline_day,
        "specific_component": (
            "c=0 for target and predicted baseline" if specific_plan is None
            else "target c blended from the donor's neighbouring visits; baseline uses its own c"
        ),
        "expression_convention": "mean normalized expected counts per selected training baseline cell within cell type",
        "library_size": library_size,
        "normalization_gene_panel": "model.adata.var_names; modeled genes only, not full transcriptome",
        "observed_comparator": "within cell type, mean_i(library_size * counts_i / sum_modeled_genes(counts_i)); exclude zero-panel-count cells",
        "n_modeled_genes": n_genes,
        "change_convention": "predicted_expression - predicted_baseline on the same gene panel, scale and pool mixture",
        "batch_mixture_source": "global training-cell fractions" if batch_weights is None else "explicit labelled training-pool weights",
        "training_pool_weights": dict(zip(batch_names.tolist(), weights.tolist())),
        "baseline_cell_type_key": cell_type_key,
        "n_selected_baseline_cells": len(selected),
        "baseline_cell_ids": model.adata.obs_names[selected].tolist(),
        "target_counts_used": False,
        "target_cell_type_abundances_predicted": False,
    }
    _write_table(table, output_path)
    return table
