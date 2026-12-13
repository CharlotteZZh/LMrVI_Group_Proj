"""Training and checkpoint handling shared by the LMrVI evaluation scripts."""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import scvi
from lightning.pytorch.callbacks import Callback
from scvi.external import MRVI

from .data import file_sha256, training_fingerprint, validate_training_data
from .model import LMrVI


# Existing checkpoints used a combined hash of the wrapper, module, and runner.
# The default discrete fit can load their parameters with the same settings.
_IMPLEMENTATION_BEFORE_TIME = "feeb6c7c0dba6f27c2f2b8bab182712b0990e3071f5a91d2274fe7c9941fa46b"
_IMPLEMENTATION_BEFORE_HISTORY_FIX = "e2d5b8c3b791ee608781ec108e4f668f6a9ff1b98089a21e33dec289bf5c1cd0"
_IMPLEMENTATION_BEFORE_ABLATION = "192b0a4518ac279926c0dd7fe1b108727a1733695ddf5f95da3c8fa87009d6a9"


def _checkpoint_dir(run_dir, epoch):
    return run_dir / f"epoch_{epoch:03d}"


def _has_checkpoint(run_dir, epoch):
    model_dir = _checkpoint_dir(run_dir, epoch) / "model"
    return (model_dir / "model.pt").is_file() and (model_dir / "adata.h5ad").is_file()


def _save_checkpoint(model, run_dir, epoch):
    destination = _checkpoint_dir(run_dir, epoch)
    if destination.exists():
        raise FileExistsError(f"Checkpoint already exists: {destination}")
    with tempfile.TemporaryDirectory(dir=run_dir) as temp:
        staging = Path(temp) / "checkpoint"
        staging.mkdir()
        was_trained = model.is_trained
        previous_history = model.history_
        model.is_trained = True
        # scvi-tools 1.3.3 expects a mapping during load. Epoch callbacks run
        # before TrainRunner copies the logger history onto the model.
        if previous_history is None:
            model.history_ = {}
        try:
            model.save(str(staging / "model"), save_anndata=True)
        finally:
            model.is_trained = was_trained
            model.history_ = previous_history
        staging.replace(destination)
    print(f"Saved epoch {epoch} to {destination}", flush=True)


class _SaveEpochs(Callback):
    def __init__(self, model, run_dir, save_epochs):
        super().__init__()
        self.model = model
        self.run_dir = run_dir
        self.save_epochs = save_epochs
        self.last_epoch = 0
        self.started = time.perf_counter()

    def on_train_epoch_end(self, trainer, pl_module):
        self.last_epoch = trainer.current_epoch + 1
        if self.last_epoch in self.save_epochs and not _has_checkpoint(self.run_dir, self.last_epoch):
            _save_checkpoint(self.model, self.run_dir, self.last_epoch)
        if self.last_epoch == 1 or self.last_epoch % 5 == 0:
            loss = trainer.callback_metrics.get("train_loss_epoch")
            loss_text = f", loss {float(loss):.3f}" if loss is not None else ""
            elapsed = time.perf_counter() - self.started
            print(f"Epoch {self.last_epoch}/{trainer.max_epochs}{loss_text}, {elapsed:.1f}s elapsed", flush=True)


def fit_model(
    adata,
    run_dir,
    *,
    epochs,
    seed=0,
    batch_size=256,
    specific_penalty=1.0,
    baseline_day="D-1",
    vanilla=False,
    disable_specific=False,
    save_epochs=(),
    time_mode="discrete",
    time_key=None,
    temporal_penalty=0.0,
    walk_penalty=0.0,
):
    """Fit train-only cells and save exact intermediate epochs from the same fit."""
    if epochs < 1 or batch_size < 1 or any(not 1 <= epoch <= epochs for epoch in save_epochs):
        raise ValueError("Epochs, batch size, and checkpoint epochs must be in range.")
    if vanilla and disable_specific:
        raise ValueError("The c=0 ablation is defined only for LMrVI.")
    time_options = {}
    if time_mode != "discrete" or time_key is not None or temporal_penalty != 0.0 or walk_penalty != 0.0:
        if vanilla:
            raise ValueError("Time-aware settings are defined only for LMrVI.")
        time_options = {
            "time_mode": time_mode,
            "time_key": time_key,
            "temporal_penalty": float(temporal_penalty),
        }
        if walk_penalty:
            time_options["walk_penalty"] = float(walk_penalty)
    validate_training_data(adata, baseline_day=baseline_day)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    model_class = MRVI if vanilla else LMrVI
    model_dir = Path(__file__).parent
    model_hash = hashlib.sha256()
    for name in ("model.py", "_module.py", "experiments.py"):
        model_hash.update(file_sha256(model_dir / name).encode())
    previous_hashes = []
    if not time_options:
        previous_hashes.append(_IMPLEMENTATION_BEFORE_TIME)
        if not disable_specific:
            previous_hashes.extend((_IMPLEMENTATION_BEFORE_HISTORY_FIX, _IMPLEMENTATION_BEFORE_ABLATION))
    requested_epochs = frozenset(save_epochs) | {epochs}
    config = {
        "model": model_class.__name__,
        "training_fingerprint": training_fingerprint(adata),
        "implementation_sha256": model_hash.hexdigest(),
        "scvi_tools": version("scvi-tools"),
        "jax": version("jax"),
        "accelerator": "cpu",
        "epochs": epochs,
        "seed": seed,
        "batch_size": batch_size,
        "specific_penalty": None if vanilla else float(specific_penalty),
        "baseline_day": baseline_day,
        "checkpoint_epochs": sorted(requested_epochs),
        "n_train_cells": adata.n_obs,
        **time_options,
    }
    if disable_specific:
        config["disable_specific"] = True
    config_path = run_dir / "config.json"
    complete_path = run_dir / "fit_summary.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text())
        compatible = [config, *({**config, "implementation_sha256": old} for old in previous_hashes)]
        if existing not in compatible:
            raise ValueError(f"Run configuration differs at {run_dir}; choose a different output directory.")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n")
    if complete_path.exists() and all(_has_checkpoint(run_dir, epoch) for epoch in requested_epochs):
        print(f"Reusing trained {model_class.__name__} from {run_dir}", flush=True)
        return model_class.load(str(_checkpoint_dir(run_dir, epochs) / "model"), accelerator="cpu")

    data = adata.copy()
    model_class.setup_anndata(data, layer="counts", sample_key="sample", batch_key="pool")
    scvi.settings.seed = seed
    model = model_class(data) if vanilla else model_class(
        data, baseline_day=baseline_day, specific_penalty=specific_penalty,
        disable_specific=disable_specific, **time_options,
    )
    callback = _SaveEpochs(model, run_dir, requested_epochs - {epochs})
    print(f"Fitting {model_class.__name__} on {adata.n_obs:,} cells for {epochs} epochs", flush=True)
    model.train(
        max_epochs=epochs, accelerator="cpu", devices=1,
        batch_size=batch_size, train_size=1.0, validation_size=0.0,
        early_stopping=False, check_val_every_n_epoch=None, enable_checkpointing=False,
        enable_progress_bar=False, callbacks=[callback],
    )
    seconds = time.perf_counter() - callback.started
    if callback.last_epoch != epochs or not model.history or len(model.train_indices) != data.n_obs:
        raise RuntimeError("Training stopped before the planned number of epochs or omitted training cells.")
    for name, values in model.history.items():
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite training metric: {name}")
        values.to_csv(run_dir / f"history_{name}.csv")
    if not _has_checkpoint(run_dir, epochs):
        _save_checkpoint(model, run_dir, epochs)
    summary = {
        "epochs_completed": epochs,
        "training_seconds": seconds,
        "initial_full_loss": float(model.history["train_loss_epoch"].iloc[0, 0]),
        "final_full_loss": float(model.history["train_loss_epoch"].iloc[-1, 0]),
        "gpu_memory_mib": None,  # CPU-only fit
    }
    complete_path.write_text(json.dumps(summary, indent=2) + "\n")
    return model
