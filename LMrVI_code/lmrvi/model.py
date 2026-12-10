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


class LMrVI(MRVI):
    """MrVI with donor a(u), shared-day b(u), and sample-specific c(u).

    Register raw counts with the inherited ``setup_anndata`` first. Only fitted
    donor and discrete-day categories are supported; an unseen combination of
    known categories can be evaluated with its specific component set to zero.
    """

    def __init__(
        self,
        adata,
        donor_key="donor",
        day_key="day",
        baseline_day="D-1",
        specific_penalty=1.0,
        disable_specific=False,
        **model_kwargs,
    ):
        if not np.isfinite(specific_penalty) or specific_penalty < 0:
            raise ValueError("specific_penalty must be finite and nonnegative.")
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
            **model_kwargs,
        )
        # Inherited save/load reconstructs this complete subclass constructor.
        self.init_params_ = self._get_init_params(locals())

    def get_components(
        self, u, donor_codes, day_codes, sample_codes=None, include_specific=True,
    ):
        """Return NumPy components for fixed u and fitted integer category codes.

        u has shape (cells, u_dims) or (MC draws, cells, u_dims). Codes can be one
        integer broadcast to all cells or one integer per cell. Missing sample
        codes deliberately yield c=0 for a new donor-by-day combination.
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
        day_codes = checked_codes(day_codes, len(self.day_names_), "day_codes")
        if sample_codes is not None:
            sample_codes = checked_codes(sample_codes, len(self.sample_order), "sample_codes")
            if include_specific:
                samples = np.asarray(sample_codes)
                if (
                    not np.array_equal(self.sample_donor_codes_[samples], np.asarray(donor_codes))
                    or not np.array_equal(self.sample_day_codes_[samples], np.asarray(day_codes))
                ):
                    raise ValueError("sample_codes must match the supplied donor and day codes.")

        def evaluate(module, u_array, donors, days, samples):
            return module.qz.components(
                u_array, donors, days, sample_index=samples,
                include_specific=bool(include_specific), training=False,
            )

        parts = self.module.apply(
            {"params": self.module.params, **self.module.state},
            jnp.asarray(u, dtype=jnp.float32), donor_codes, day_codes, sample_codes,
            method=evaluate,
        )
        return {key: np.asarray(jax.device_get(value)) for key, value in parts.items()}

    def decompose(self, **kwargs):
        """Compute the admissibility-masked per-cell decomposition."""
        from .analysis import decompose

        return decompose(self, **kwargs)

    def predict_heldout(self, donor, day, **kwargs):
        """Predict an unobserved combination of fitted donor and day categories."""
        from .analysis import predict_heldout

        return predict_heldout(self, donor, day, **kwargs)
