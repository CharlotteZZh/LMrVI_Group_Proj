"""A saveable scvi-tools wrapper for the longitudinal MrVI module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp

from scvi.external import MRVI

from ._module import LMRVAE


def _observed_names(series):
    """Keep observed categorical order so names stay interpretable and reproducible."""
    present = set(series.astype(str))
    if isinstance(series.dtype, pd.CategoricalDtype):
        return np.asarray([str(x) for x in series.cat.categories if str(x) in present])
    return np.asarray(pd.unique(series.astype(str)))


def _day_number(day):
    label = str(day).strip()
    return float(label[1:] if label[:1].lower() == "d" else label)


def _day_time_mapping(obs, day_key, time_key):
    """Return one numeric day per observed visit label."""
    if time_key is None:
        names = _observed_names(obs[day_key])
        try:
            times = pd.Series([_day_number(day) for day in names], index=names)
        except ValueError as exc:
            raise ValueError("Use numeric or D-prefixed day labels, or supply a numeric time_key.") from exc
    else:
        if time_key not in obs:
            raise ValueError(f"Time metadata column is missing: {time_key!r}.")
        values = pd.to_numeric(obs[time_key].astype(str), errors="coerce")
        if not np.isfinite(values.to_numpy(dtype=np.float64)).all():
            raise ValueError(f"Time metadata column {time_key!r} must contain finite numeric days.")
        grouped = values.groupby(obs[day_key].astype(str), sort=False)
        if not grouped.nunique().eq(1).all():
            raise ValueError(f"Each visit label must have a single value in {time_key!r}.")
        times = grouped.first()
    if not np.isfinite(times.to_numpy(dtype=np.float64)).all() or not times.is_unique:
        raise ValueError("Visit labels must identify distinct, finite numeric days.")
    return times.astype(np.float64)


def _checked_elapsed_days(values):
    values = np.asarray(values)
    limit = np.finfo(np.float32).max
    if (
        values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
        or np.any(values > limit)
        or np.any(values < -limit)
    ):
        raise ValueError("elapsed_days must contain finite numeric values in the float32 range.")
    return values.astype(np.float32)


class LMrVI(MRVI):
    """MrVI with donor a(u), shared-day b(u), and sample-specific c(u).

    Register raw counts with the inherited ``setup_anndata`` first. The default
    ``time_mode="discrete"`` uses a day embedding. Set ``temporal_penalty`` above
    zero to smooth adjacent visits at fixed u, with squared differences divided
    by the gap in days. ``time_mode="linear"`` learns a slope in z-space per u
    and multiplies it by days since baseline, allowing queries at unfitted times.
    Either time-aware setting accepts numeric or D-prefixed day labels or an
    explicit ``time_key`` in ``adata.obs`` giving a numeric day per visit.
    """

    def __init__(
        self,
        adata,
        donor_key="donor",
        day_key="day",
        baseline_day="D-1",
        specific_penalty=1.0,
        disable_specific=False,
        *,
        time_mode="discrete",
        temporal_penalty=0.0,
        time_key=None,
        walk_penalty=0.0,
        **model_kwargs,
    ):
        if not np.isfinite(specific_penalty) or specific_penalty < 0:
            raise ValueError("specific_penalty must be finite and nonnegative.")
        if time_mode not in ("discrete", "linear", "interpolate"):
            raise ValueError("time_mode must be 'discrete', 'linear' or 'interpolate'.")
        if not np.isfinite(temporal_penalty) or temporal_penalty < 0:
            raise ValueError("temporal_penalty must be finite and nonnegative.")
        if time_mode == "linear" and temporal_penalty > 0:
            raise ValueError("temporal_penalty applies only to day-embedding time modes.")
        if not (model_kwargs.get("qz_kwargs") or {}).get("use_map", True):
            raise ValueError("LMrVI currently requires qz_kwargs['use_map']=True.")
        super().__init__(adata, **model_kwargs)
        for key in (donor_key, day_key, self.sample_key):
            if key is None or key not in adata.obs:
                raise ValueError(f"Required metadata column is missing: {key!r}.")
            if adata.obs[key].isna().any():
                raise ValueError(f"Metadata column {key!r} contains missing values.")
        self.donor_key_ = donor_key
        self.day_key_ = day_key
        self.baseline_day_ = str(baseline_day)
        self.donor_names_ = _observed_names(adata.obs[donor_key])
        self.day_names_ = _observed_names(adata.obs[day_key])
        if self.baseline_day_ not in self.day_names_:
            raise ValueError(f"Baseline day {self.baseline_day_!r} is absent from fitted data.")
        self.baseline_day_code_ = int(np.flatnonzero(self.day_names_ == self.baseline_day_)[0])
        self.time_mode_ = time_mode
        self.time_key_ = time_key
        self.temporal_penalty_ = float(temporal_penalty)
        self.day_elapsed_ = None
        self.baseline_time_ = None
        if time_mode != "discrete" or temporal_penalty > 0 or walk_penalty > 0 or time_key is not None:
            times = _day_time_mapping(adata.obs, day_key, time_key)
            self.baseline_time_ = float(times.loc[self.baseline_day_])
            self.day_elapsed_ = _checked_elapsed_days(
                times.reindex(self.day_names_).to_numpy() - self.baseline_time_
            )
            if np.unique(self.day_elapsed_).size != len(self.day_names_):
                raise ValueError("Visit days must remain distinct at float32 precision.")
        metadata = adata.obs[[self.sample_key, donor_key, day_key]].copy()
        for key in metadata:
            metadata[key] = metadata[key].astype(str)
        grouped = metadata.groupby(self.sample_key, observed=True, sort=False)
        if (grouped[[donor_key, day_key]].nunique() != 1).any().any():
            raise ValueError("Each sample must map to exactly one donor and one day.")
        sample_metadata = grouped[[donor_key, day_key]].first().reindex(
            [str(sample) for sample in self.sample_order]
        )
        donor_lookup = {name: i for i, name in enumerate(self.donor_names_)}
        day_lookup = {name: i for i, name in enumerate(self.day_names_)}
        self.sample_donor_codes_ = np.asarray(
            [donor_lookup[name] for name in sample_metadata[donor_key]], dtype=np.int32,
        )
        self.sample_day_codes_ = np.asarray(
            [day_lookup[name] for name in sample_metadata[day_key]], dtype=np.int32,
        )
        self.specific_penalty_ = float(specific_penalty)
        self.disable_specific_ = bool(disable_specific)
        self.module = LMRVAE(
            n_input=self.summary_stats.n_vars,
            n_sample=self.summary_stats.n_sample,
            n_batch=self.summary_stats.n_batch,
            n_labels=self.summary_stats.n_labels,
            n_obs_per_sample=self.n_obs_per_sample,
            n_donor=len(self.donor_names_),
            n_day=len(self.day_names_),
            sample_donor_codes=tuple(int(x) for x in self.sample_donor_codes_),
            sample_day_codes=tuple(int(x) for x in self.sample_day_codes_),
            baseline_day_code=self.baseline_day_code_,
            specific_penalty=float(specific_penalty),
            disable_specific=bool(disable_specific),
            time_mode=self.time_mode_,
            temporal_penalty=self.temporal_penalty_,
            walk_penalty=float(walk_penalty),
            day_elapsed=() if self.day_elapsed_ is None else tuple(self.day_elapsed_.tolist()),
            **model_kwargs,
        )
        # Inherited save/load reconstructs this complete subclass constructor.
        self.init_params_ = self._get_init_params(locals())

    def _elapsed_day(self, day):
        """Resolve a visit label to days since the fitted baseline."""
        fitted = np.flatnonzero(self.day_names_ == str(day))
        if fitted.size:
            return float(self.day_elapsed_[fitted[0]])
        if self.time_key_ is not None:
            raise ValueError(f"Unfitted day {day!r} requires explicit elapsed_days with a time_key.")
        try:
            elapsed = _day_number(day) - self.baseline_time_
        except ValueError as exc:
            raise ValueError(f"Invalid numeric day label {day!r}; supply elapsed_days.") from exc
        return float(_checked_elapsed_days(elapsed))

    def get_components(
        self, u, donor_codes, day_codes=None, sample_codes=None, include_specific=True,
        *, elapsed_days=None,
    ):
        """Return NumPy components for fixed u and a donor and target time.

        u has shape (cells, u_dims) or (MC draws, cells, u_dims). Codes can be one
        integer broadcast to all cells or one integer per cell. In linear mode
        use ``elapsed_days`` in place of ``day_codes`` to query arbitrary times.
        Elapsed days can be a scalar or one number per cell. Omit sample codes
        to set c=0 for an unfitted donor-by-time combination.
        """
        self._check_if_trained(warn=False)
        u = np.asarray(u)
        expected_dims = self.module.n_latent_u or self.module.n_latent
        if u.ndim not in (2, 3) or u.shape[-1] != expected_dims or u.shape[-2] == 0:
            raise ValueError(f"u must have shape (cells, {expected_dims}) or (MC, cells, {expected_dims}).")
        if not np.isfinite(u).all():
            raise ValueError("u must contain only finite numbers.")
        n_cells = u.shape[-2]

        def checked_codes(values, size, label):
            values = np.asarray(values).reshape(-1)
            if values.size == 1:
                values = np.repeat(values, n_cells)
            if values.size != n_cells:
                raise ValueError(f"{label} must contain one code or one per cell.")
            if not np.issubdtype(values.dtype, np.integer):
                raise ValueError(f"{label} must use integer category codes.")
            if np.any(values < 0) or np.any(values >= size):
                raise ValueError(f"{label} contains an unfitted category code.")
            return jnp.asarray(values, dtype=jnp.int32)

        donor_codes = checked_codes(donor_codes, len(self.donor_names_), "donor_codes")
        if (day_codes is None) == (elapsed_days is None):
            raise ValueError("Supply exactly one of day_codes or elapsed_days.")
        if elapsed_days is None:
            day_codes = checked_codes(day_codes, len(self.day_names_), "day_codes")
        else:
            if self.time_mode_ == "discrete":
                raise ValueError("elapsed_days requires time_mode='linear' or 'interpolate'.")
            elapsed_days = _checked_elapsed_days(elapsed_days)
            if self.time_mode_ == "interpolate" and (
                elapsed_days.min() < self.day_elapsed_.min() or elapsed_days.max() > self.day_elapsed_.max()
            ):
                raise ValueError("Interpolate mode only predicts between the first and last fitted days.")
            if elapsed_days.ndim > 1 or elapsed_days.size not in (1, n_cells):
                raise ValueError("elapsed_days must contain one number or one per cell.")
            elapsed_days = np.broadcast_to(elapsed_days, (n_cells,))
        if sample_codes is not None:
            sample_codes = checked_codes(sample_codes, len(self.sample_order), "sample_codes")
            if include_specific:
                samples = np.asarray(sample_codes)
                sample_days = self.sample_day_codes_[samples]
                sample_times, target_times = (
                    (sample_days, day_codes) if elapsed_days is None
                    else (self.day_elapsed_[sample_days], elapsed_days)
                )
                if (
                    not np.array_equal(self.sample_donor_codes_[samples], np.asarray(donor_codes))
                    or not np.array_equal(sample_times, target_times)
                ):
                    raise ValueError("sample_codes must match the supplied donor and target time.")

        def evaluate(module, u_array, donors, days, samples, elapsed):
            return module.qz.components(
                u_array, donors, days, sample_index=samples,
                include_specific=bool(include_specific), training=False,
                elapsed_days=elapsed,
            )

        parts = self.module.apply(
            {"params": self.module.params, **self.module.state},
            jnp.asarray(u, dtype=jnp.float32), donor_codes, day_codes, sample_codes,
            None if elapsed_days is None else jnp.asarray(elapsed_days), method=evaluate,
        )
        return {key: np.asarray(jax.device_get(value)) for key, value in parts.items()}

    def decompose(self, **kwargs):
        """Compute the admissibility-masked per-cell decomposition."""
        from .analysis import decompose

        return decompose(self, **kwargs)

    def predict_heldout(self, donor, day=None, *, elapsed_days=None, **kwargs):
        """Predict a missing visit, including unfitted times in linear mode."""
        from .analysis import predict_heldout

        return predict_heldout(self, donor, day, elapsed_days=elapsed_days, **kwargs)
