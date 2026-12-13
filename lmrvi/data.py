"""Prepare a count-data training cache once, with a manifest for safe reuse."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp


def file_sha256(path: str | Path) -> str:
    """Content fingerprint: changing a source file invalidates its cached preparation."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def training_fingerprint(adata: ad.AnnData) -> str:
    """Fingerprint count values, cell/gene order and cell annotations for a mask cache."""
    digest = hashlib.sha256()
    digest.update(adata.obs.to_json(orient='split', date_format='iso').encode())
    digest.update(json.dumps(adata.var_names.astype(str).tolist()).encode())
    counts = adata.layers['counts']
    canonical = sp.csr_matrix(counts, copy=True)
    canonical.sum_duplicates()
    canonical.sort_indices()
    canonical.eliminate_zeros()
    for values in (
        np.asarray(canonical.shape, dtype=np.int64),
        canonical.indptr.astype(np.int64), canonical.indices.astype(np.int64),
        canonical.data.astype(np.float64),
    ):
        digest.update(values.tobytes())
    return digest.hexdigest()


def validate_training_data(
    adata: ad.AnnData,
    *,
    layer: str = 'counts',
    donor_key: str = 'donor',
    day_key: str = 'day',
    sample_key: str = 'sample',
    batch_key: str = 'pool',
    split_key: str = 'split',
    train_label: str = 'train',
    baseline_day: str = 'D-1',
) -> None:
    """Check the assumptions required by this project's first longitudinal model."""
    columns = [donor_key, day_key, sample_key, batch_key, split_key, 'cell_type']
    missing = set(columns).difference(adata.obs)
    if missing:
        raise ValueError(f'Missing cell metadata: {sorted(missing)}')
    if adata.n_obs == 0 or adata.n_vars == 0:
        raise ValueError('The training matrix is empty.')
    if not adata.obs_names.is_unique or not adata.var_names.is_unique:
        raise ValueError('Cell IDs and gene IDs must be unique.')
    if adata.obs[columns].isna().any().any():
        raise ValueError('Required metadata contain missing values.')
    if not adata.obs[split_key].astype(str).eq(train_label).all():
        raise ValueError('The prepared data must contain training cells only.')
    if layer not in adata.layers:
        raise ValueError(f'Missing count layer: {layer}')
    counts = adata.layers[layer]
    values = counts.data if sp.issparse(counts) else np.asarray(counts)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Counts must be finite and nonnegative.')
    if not np.allclose(values, np.round(values)):
        raise ValueError('The counts layer must contain unnormalized integer counts.')
    if (np.asarray(counts.sum(axis=1)).ravel() <= 0).any():
        raise ValueError('Every training cell needs a positive RNA library size.')
    sample_info = adata.obs.groupby(sample_key, observed=True)[[donor_key, day_key]].nunique()
    if not sample_info.eq(1).all().all():
        raise ValueError('Each sample must identify exactly one donor and one day.')
    unique_pairs = adata.obs[[sample_key, donor_key, day_key]].drop_duplicates()
    if unique_pairs.duplicated([donor_key, day_key]).any():
        raise ValueError('A donor-day pair must identify one biological sample.')
    donors = set(adata.obs[donor_key].astype(str))
    baseline_donors = set(
        adata.obs.loc[adata.obs[day_key].astype(str).eq(str(baseline_day)), donor_key].astype(str)
    )
    if donors != baseline_donors:
        raise ValueError(f'Donors without training baseline cells: {sorted(donors - baseline_donors)}')


def prepare_training_data(
    source_path: str | Path,
    cache_path: str | Path,
    *,
    layer: str = 'counts',
    donor_key: str = 'donor',
    day_key: str = 'day',
    sample_key: str = 'sample',
    batch_key: str = 'pool',
    split_key: str = 'split',
    train_label: str = 'train',
    baseline_day: str = 'D-1',
) -> ad.AnnData:
    """Filter existing sample splits, preserve counts/genes, and reuse a verified h5ad cache.

    No held-out RNA values, additional normalization, or feature selection enter fitting.
    Pass baseline_day='V1' when deliberately preparing the supplied synthetic data later.
    """
    source = Path(source_path).resolve()
    cache = Path(cache_path).resolve()
    manifest_path = cache.with_suffix('.manifest.json')
    if source == cache:
        raise ValueError('Save the prepared cache to a new path, separate from the source.')
    options = {
        'layer': layer, 'donor_key': donor_key, 'day_key': day_key,
        'sample_key': sample_key, 'batch_key': batch_key, 'split_key': split_key,
        'train_label': train_label, 'baseline_day': baseline_day,
    }
    signature = {'source_path': str(source), 'source_sha256': file_sha256(source), 'options': options}
    if cache.is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if (manifest.get('signature') == signature
                and manifest.get('cache_sha256') == file_sha256(cache)):
            result = ad.read_h5ad(cache)
            validate_training_data(result, **options)
            print(f'Reused training cache: {cache}')
            return result

    full = ad.read_h5ad(source)
    if split_key not in full.obs:
        raise ValueError(f'The source must contain the preassigned {split_key!r} column.')
    training_rows = full.obs[split_key].astype(str).eq(train_label)
    selected = full[training_rows].copy()
    for key in selected.obs.select_dtypes(include='category').columns:
        selected.obs[key] = selected.obs[key].cat.remove_unused_categories()
    validate_training_data(selected, **options)
    retained_samples = set(selected.obs[sample_key].astype(str))
    heldout_samples = set(full.obs.loc[~training_rows, sample_key].astype(str))
    if retained_samples.intersection(heldout_samples):
        raise ValueError('A sample occurs in both training and held-out splits.')

    cache.parent.mkdir(parents=True, exist_ok=True)
    selected.write_h5ad(cache, compression='gzip')
    manifest = {
        'signature': signature, 'cache_sha256': file_sha256(cache),
        'n_cells': selected.n_obs, 'n_genes': selected.n_vars,
        'n_samples': selected.obs[sample_key].nunique(),
        'n_donors': selected.obs[donor_key].nunique(),
        'heldout_cells_excluded': int((~training_rows).sum()),
        'split_counts_in_source': {str(k): int(v) for k, v in full.obs[split_key].value_counts().items()},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Saved training cache: {cache}')
    return selected


def reference_admissibility_mask(
    reference_checkpoint: str | Path,
    training_adata: ad.AnnData,
    sample_names,
    cache_path: str | Path,
    *,
    quantile_threshold: float = 0.05,
    admissibility_threshold: float = 0.0,
    batch_size: int = 128,
):
    """Reuse exactly one vanilla-MrVI cell/sample mask for both methods.

    The original routine evaluates how plausible each cell state is in each
    sample. It is computed from the *reference* model, not redefined using the
    longitudinal model's different latent space. The cache stores its labels.
    """
    import xarray as xr
    from scvi.external import MRVI

    checkpoint = Path(reference_checkpoint).resolve()
    cache = Path(cache_path).resolve()
    cell_names = training_adata.obs_names.to_numpy().astype(str)
    sample_names = np.asarray(sample_names).astype(str)
    signature = {
        'reference_model_sha256': file_sha256(checkpoint / 'model.pt'),
        'reference_adata_sha256': file_sha256(checkpoint / 'adata.h5ad'),
        'current_training_sha256': training_fingerprint(training_adata),
        'quantile_threshold': float(quantile_threshold),
        'admissibility_threshold': float(admissibility_threshold),
        'subsample_size': 'all training cells per sample',
    }
    if cache.is_file():
        try:
            with xr.open_dataset(cache, engine='scipy') as dataset:
                cached = dataset.load()
        except (OSError, ValueError, TypeError):
            cached = None
        if (cached is not None
                and all(cached.attrs.get(key) == value for key, value in signature.items())
                and set(cached.cell_name.values.astype(str)) == set(cell_names)
                and set(cached['sample'].values.astype(str)) == set(sample_names)):
            print(f'Reused vanilla reference mask: {cache}')
            return cached['is_admissible'].sel(cell_name=cell_names, sample=sample_names)

    reference = MRVI.load(str(checkpoint), accelerator='cpu')
    if set(reference.adata.obs_names.astype(str)) != set(cell_names):
        raise ValueError('The vanilla reference must contain exactly these training cell IDs.')
    if not reference.adata.var_names.equals(training_adata.var_names):
        raise ValueError('The vanilla reference must use the same genes in the same order.')
    if set(np.asarray(reference.sample_order).astype(str)) != set(sample_names):
        raise ValueError('The vanilla reference must use the same biological samples.')
    reference_aligned = reference.adata[training_adata.obs_names]
    counts_delta = reference_aligned.layers['counts'] != training_adata.layers['counts']
    different_counts = counts_delta.nnz if sp.issparse(counts_delta) else np.count_nonzero(counts_delta)
    if different_counts:
        raise ValueError('The vanilla reference and current training RNA counts differ.')
    for key in (reference.sample_key, 'pool'):
        if not np.array_equal(
            reference_aligned.obs[key].astype(str).to_numpy(),
            training_adata.obs[key].astype(str).to_numpy(),
        ):
            raise ValueError(f'The vanilla reference has a different {key} assignment.')
    if reference.adata.obs[reference.sample_key].value_counts().min() < 2:
        raise ValueError('The original admissibility routine needs at least two cells per sample.')

    result = reference.get_outlier_cell_sample_pairs(
        subsample_size=None,
        quantile_threshold=quantile_threshold,
        admissibility_threshold=admissibility_threshold,
        batch_size=min(int(batch_size), reference.adata.n_obs),
    ).sel(cell_name=cell_names, sample=sample_names)
    # MrVI may retain pandas CategoricalIndex coordinates. NetCDF needs plain
    # string arrays; replacing labels does not change the mask or its order.
    result = result.assign_coords(
        cell_name=('cell_name', cell_names), sample=('sample', sample_names),
    )
    result.attrs.update(signature)
    result.attrs['reference_checkpoint'] = str(checkpoint)
    result.attrs['purpose'] = 'One labelled vanilla-MrVI mask reused unchanged across methods.'
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_name(cache.stem + '.tmp.nc')
    result.to_netcdf(temporary, engine='scipy')
    temporary.replace(cache)
    print(f'Saved vanilla reference mask: {cache}')
    return result['is_admissible']
