"""Longitudinal residuals for the JAX MrVI implementation in scvi-tools 1.3.3.

The counts encoder, batch-aware decoder, priors and base loss are inherited from
MrVI. The sample-to-latent residual has donor, shared visit, and specific effects.
"""

from __future__ import annotations

import warnings

import flax.linen as nn
import jax
import jax.numpy as jnp

from scvi import REGISTRY_KEYS, settings
from scvi.external.mrvi._components import AttentionBlock
from scvi.external.mrvi._module import (
    DEFAULT_PX_KWARGS,
    DEFAULT_QU_KWARGS,
    DEFAULT_QZ_ATTENTION_KWARGS,
    DecoderZXAttention,
    EncoderXU,
    MRVAE,
)
from scvi.module.base import flax_configure


class LongitudinalEncoderUZ(nn.Module):
    """Project ``u`` and add donor, day and donor-by-day-specific effects.

    The shared day effect uses a visit embedding or a learned slope in elapsed
    time. Both forms are exactly zero at baseline.
    ``sample_index=None`` omits the specific effect for an unseen combination.
    """

    n_latent: int
    n_sample: int
    n_donor: int
    n_day: int
    sample_donor_codes: tuple[int, ...]
    sample_day_codes: tuple[int, ...]
    baseline_day_code: int
    n_latent_u: int | None = None
    n_latent_sample: int = 16
    n_channels: int = 4
    n_heads: int = 2
    dropout_rate: float = 0.03
    stop_gradients: bool = False
    stop_gradients_mlp: bool = True
    use_map: bool = True
    n_hidden: int = 32
    n_layers: int = 1
    training: bool | None = None
    activation: object = nn.gelu
    disable_specific: bool = False
    time_mode: str = "discrete"
    day_elapsed: tuple[float, ...] = ()

    def setup(self):
        if not self.use_map:
            raise ValueError("LMrVI currently requires qz_kwargs['use_map']=True.")
        self.u_ln = nn.LayerNorm()
        embedding_init = nn.initializers.normal(stddev=0.1)
        self.donor_embedding = nn.Embed(
            self.n_donor, self.n_latent_sample, embedding_init=embedding_init,
        )
        if self.time_mode != "linear":
            self.day_embedding = nn.Embed(
                self.n_day, self.n_latent_sample, embedding_init=embedding_init,
            )
        self.specific_embedding = nn.Embed(
            self.n_sample, self.n_latent_sample, embedding_init=embedding_init,
        )
        self.donor_embedding_ln = nn.LayerNorm()
        if self.time_mode != "linear":
            self.day_embedding_ln = nn.LayerNorm()
        self.specific_embedding_ln = nn.LayerNorm()
        attention_kwargs = dict(
            query_dim=self.n_latent,
            out_dim=self.n_latent,
            outerprod_dim=self.n_latent_sample,
            n_channels=self.n_channels,
            n_heads=self.n_heads,
            dropout_rate=self.dropout_rate,
            stop_gradients_mlp=self.stop_gradients_mlp,
            n_hidden_mlp=self.n_hidden,
            n_layers_mlp=self.n_layers,
            activation=self.activation,
        )
        self.donor_attention = AttentionBlock(**attention_kwargs)
        if self.time_mode != "linear":
            self.day_attention = AttentionBlock(**attention_kwargs)
        else:
            slope_layers = []
            for _ in range(self.n_layers):
                slope_layers.extend((nn.Dense(self.n_hidden), self.activation))
            # Start at zero shift even when elapsed days are large.
            slope_layers.append(nn.Dense(self.n_latent, kernel_init=nn.initializers.zeros))
            self.day_slope = nn.Sequential(slope_layers)
        self.specific_attention = AttentionBlock(**attention_kwargs)
        self.base_projection = (
            nn.Dense(self.n_latent) if self.n_latent_u is not None else None
        )

    def _effect(self, u, codes, embedding, normalization, attention, training):
        descriptor = normalization(embedding(codes))
        # An optional leading Monte Carlo axis belongs to u, not to cell IDs.
        if u.ndim == 3:
            descriptor = jnp.broadcast_to(descriptor, u.shape[:-1] + (self.n_latent_sample,))
        return attention(query_embed=u, kv_embed=descriptor, training=training)

    def _discrete_day_effect(self, u, day_index, training):
        shift = self._effect(
            u, day_index, self.day_embedding,
            self.day_embedding_ln, self.day_attention, training,
        )
        # Gate the final network output so the baseline is exactly zero.
        return jnp.where((day_index != self.baseline_day_code)[..., None], shift, 0.0)

    def temporal_roughness(self, u):
        """Mean squared shift difference per elapsed day at fixed cell states."""
        if self.n_day < 2:
            return jnp.zeros((), dtype=u.dtype)
        u_stop = u if not self.stop_gradients else jax.lax.stop_gradient(u)
        u_normalized = self.u_ln(u_stop)
        ordered_codes = sorted(range(self.n_day), key=self.day_elapsed.__getitem__)
        elapsed = jnp.asarray([self.day_elapsed[code] for code in ordered_codes], dtype=u.dtype)
        day_index = jnp.tile(jnp.asarray(ordered_codes, dtype=jnp.int32), u.shape[-2])
        repeated_u = jnp.repeat(u_normalized, self.n_day, axis=-2)
        shifts = self._discrete_day_effect(repeated_u, day_index, training=False)
        shifts = shifts.reshape(u.shape[:-1] + (self.n_day, self.n_latent))
        differences = jnp.diff(shifts, axis=-2)
        return jnp.mean(jnp.sum(jnp.square(differences), axis=-1) / jnp.diff(elapsed))

    def specific_walk_roughness(self, u, sample_index):
        """Random-walk penalty on each patient's c: consecutive visits of the
        cell's own patient should differ little, per elapsed day, at fixed u."""
        order = {}
        for s, (d, t) in enumerate(zip(self.sample_donor_codes, self.sample_day_codes)):
            order.setdefault(d, []).append((self.day_elapsed[t], s))
        k = max(len(v) for v in order.values())
        if k < 2:
            return jnp.zeros((), dtype=u.dtype)
        table, times, valid = [], [], []
        for d in range(self.n_donor):
            visits = sorted(order.get(d, []))
            pad = k - len(visits)
            table.append([s for _, s in visits] + [0] * pad)
            times.append([t for t, _ in visits] + [0.0] * pad)
            valid.append([True] * len(visits) + [False] * pad)
        table, times, valid = (jnp.asarray(x) for x in (table, times, valid))
        u2 = u.reshape(-1, u.shape[-1])
        u_stop = u2 if not self.stop_gradients else jax.lax.stop_gradient(u2)
        u_normalized = self.u_ln(u_stop)
        donor = jnp.asarray(self.sample_donor_codes, dtype=jnp.int32)[
            jnp.asarray(sample_index, dtype=jnp.int32).reshape(-1)]
        donor = jnp.broadcast_to(donor, (u2.shape[0] // donor.shape[0], donor.shape[0])).reshape(-1)
        seq = table[donor]                                   # (cells, k) sample codes in time order
        c = self._effect(
            jnp.repeat(u_normalized, k, axis=0), seq.reshape(-1), self.specific_embedding,
            self.specific_embedding_ln, self.specific_attention, False,
        ).reshape(u2.shape[0], k, -1)
        pair = valid[donor][:, 1:] & valid[donor][:, :-1]
        gap = jnp.where(pair, jnp.diff(times[donor], axis=1), 1.0)
        rough = jnp.sum(jnp.square(jnp.diff(c, axis=1)), axis=-1) / gap
        return jnp.sum(jnp.where(pair, rough, 0.0)) / jnp.maximum(pair.sum(), 1)

    def components(
        self,
        u,
        donor_index,
        day_index=None,
        sample_index=None,
        include_specific=True,
        training=None,
        *,
        elapsed_days=None,
    ):
        """Evaluate components at fixed u and fitted IDs or numeric elapsed days."""
        training = nn.merge_param("training", self.training, training)
        donor_index = jnp.asarray(donor_index, dtype=jnp.int32).reshape(-1)
        u_stop = u if not self.stop_gradients else jax.lax.stop_gradient(u)
        u_normalized = self.u_ln(u_stop)
        a = self._effect(
            u_normalized, donor_index, self.donor_embedding,
            self.donor_embedding_ln, self.donor_attention, training,
        )
        if self.time_mode == "linear":
            if elapsed_days is None:
                day_index = jnp.asarray(day_index, dtype=jnp.int32).reshape(-1)
                elapsed_days = jnp.asarray(self.day_elapsed, dtype=u.dtype)[day_index]
            times = jnp.asarray(elapsed_days, dtype=u.dtype).reshape(-1, 1)
            b = times * self.day_slope(u_normalized)
        elif elapsed_days is not None:
            # Interpolate mode: blend the learned effects of the two fitted days
            # that bracket the requested time, in proportion to elapsed days.
            order = sorted(range(self.n_day), key=self.day_elapsed.__getitem__)
            grid = jnp.asarray([self.day_elapsed[k] for k in order], dtype=u.dtype)
            codes = jnp.asarray(order, dtype=jnp.int32)
            times = jnp.asarray(elapsed_days, dtype=u.dtype).reshape(-1)
            left = jnp.clip(jnp.searchsorted(grid, times, side="right") - 1, 0, self.n_day - 2)
            weight = ((times - grid[left]) / (grid[left + 1] - grid[left]))[:, None]
            b_left = self._discrete_day_effect(u_normalized, codes[left], training)
            b_right = self._discrete_day_effect(u_normalized, codes[left + 1], training)
            b = (1 - weight) * b_left + weight * b_right
        else:
            day_index = jnp.asarray(day_index, dtype=jnp.int32).reshape(-1)
            b = self._discrete_day_effect(u_normalized, day_index, training)
        c = jnp.zeros_like(a)
        if sample_index is not None:
            sample_index = jnp.asarray(sample_index, dtype=jnp.int32).reshape(-1)
            c_raw = self._effect(
                u_normalized, sample_index, self.specific_embedding,
                self.specific_embedding_ln, self.specific_attention, training,
            )
            if include_specific and not self.disable_specific:
                c = c_raw
        z_base = self.base_projection(u_stop) if self.base_projection is not None else u_stop
        eps = a + b + c
        return dict(z_base=z_base, a=a, b=b, c=c, eps=eps, z=z_base + eps)

    def __call__(self, u, sample_covariate, training=None):
        sample_index = jnp.asarray(sample_covariate, dtype=jnp.int32).reshape(-1)
        donor_index = jnp.asarray(self.sample_donor_codes, dtype=jnp.int32)[sample_index]
        day_index = jnp.asarray(self.sample_day_codes, dtype=jnp.int32)[sample_index]
        return self.components(
            u, donor_index, day_index, sample_index=sample_index,
            include_specific=True, training=training,
        )


@flax_configure
class LMRVAE(MRVAE):
    """Original MrVI module with a three-part longitudinal residual."""

    n_donor: int = 1
    n_day: int = 1
    sample_donor_codes: tuple[int, ...] = ()
    sample_day_codes: tuple[int, ...] = ()
    baseline_day_code: int = 0
    specific_penalty: float = 1.0
    disable_specific: bool = False
    time_mode: str = "discrete"
    day_elapsed: tuple[float, ...] = ()
    temporal_penalty: float = 0.0
    walk_penalty: float = 0.0

    def setup(self):
        # This follows MRVAE.setup (scvi-tools 1.3.3) and substitutes qz at creation.
        # Reassigning qz after super().setup() would conflict with Flax module names.
        px_kwargs = dict(DEFAULT_PX_KWARGS, **(self.px_kwargs or {}))
        qz_kwargs = dict(DEFAULT_QZ_ATTENTION_KWARGS, **(self.qz_kwargs or {}))
        qu_kwargs = dict(DEFAULT_QU_KWARGS, **(self.qu_kwargs or {}))
        if not qz_kwargs.get("use_map", True):
            raise ValueError("LMrVI currently requires qz_kwargs['use_map']=True.")
        is_isomorphic_uz = self.n_latent == self.n_latent_u
        n_latent_u = None if is_isomorphic_uz else self.n_latent_u
        if self.n_latent < self.n_latent_u:
            warnings.warn(
                "The number of latent variables for z is less than that for u.",
                UserWarning, stacklevel=settings.warnings_stacklevel,
            )
        self.px = DecoderZXAttention(
            self.n_latent, self.n_input, self.n_batch, **px_kwargs,
        )
        self.qz = LongitudinalEncoderUZ(
            n_latent=self.n_latent,
            n_sample=self.n_sample,
            n_donor=self.n_donor,
            n_day=self.n_day,
            sample_donor_codes=self.sample_donor_codes,
            sample_day_codes=self.sample_day_codes,
            baseline_day_code=self.baseline_day_code,
            n_latent_u=n_latent_u,
            disable_specific=self.disable_specific,
            time_mode=self.time_mode,
            day_elapsed=self.day_elapsed,
            **qz_kwargs,
        )
        self.qu = EncoderXU(
            n_latent=self.n_latent if is_isomorphic_uz else n_latent_u,
            n_sample=self.n_sample,
            n_hidden=self.encoder_n_hidden,
            n_layers=self.encoder_n_layers,
            **qu_kwargs,
        )
        if self.learn_z_u_prior_scale:
            self.pz_scale = self.param("pz_scale", nn.initializers.zeros, (self.n_latent,))
        else:
            self.pz_scale = self.z_u_prior_scale
        if self.u_prior_mixture:
            mixture_k = self.n_labels if self.n_labels > 1 else self.u_prior_mixture_k
            u_dim = self.n_latent_u if self.n_latent_u is not None else self.n_latent
            self.u_prior_logits = self.param("u_prior_logits", nn.initializers.zeros, (mixture_k,))
            self.u_prior_means = self.param("u_prior_means", jax.random.normal, (mixture_k, u_dim))
            self.u_prior_scales = self.param("u_prior_scales", nn.initializers.zeros, (mixture_k, u_dim))

    def inference(self, x, sample_index, mc_samples=None, cf_sample=None, use_mean=False):
        qu = self.qu(x, sample_index, training=self.training)
        if use_mean:
            u = qu.mean
        else:
            sample_shape = (mc_samples,) if mc_samples is not None else ()
            u = qu.rsample(self.make_rng("u"), sample_shape=sample_shape)
        target_sample = sample_index if cf_sample is None else cf_sample
        parts = self.qz(u, target_sample, training=self.training)
        return {
            "qu": qu,
            "qeps": None,
            "u": u,
            "library": jnp.log(x.sum(1, keepdims=True)),
            **parts,
        }

    def loss(self, tensors, inference_outputs, generative_outputs, kl_weight=1.0):
        original = super().loss(
            tensors, inference_outputs, generative_outputs, kl_weight=kl_weight,
        )
        squared_norm = jnp.mean(jnp.sum(jnp.square(inference_outputs["c"]), axis=-1))
        penalty = self.specific_penalty * squared_norm
        loss = original.loss + penalty
        metrics = {
            **original.extra_metrics,
            "specific_squared_norm": squared_norm,
            "specific_penalty": penalty,
        }
        if self.temporal_penalty:
            roughness = self.qz.temporal_roughness(inference_outputs["u"])
            weighted_roughness = self.temporal_penalty * roughness
            loss += weighted_roughness
            metrics.update(temporal_roughness=roughness, temporal_penalty=weighted_roughness)
        if self.walk_penalty:
            walk = self.qz.specific_walk_roughness(
                inference_outputs["u"], tensors[REGISTRY_KEYS.SAMPLE_KEY])
            loss += self.walk_penalty * walk
            metrics.update(walk_roughness=walk, walk_penalty=self.walk_penalty * walk)
        return original.replace(loss=loss, extra_metrics=metrics)
