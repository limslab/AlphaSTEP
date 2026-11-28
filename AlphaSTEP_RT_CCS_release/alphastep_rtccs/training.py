"""Seeding, progress output, checkpoint bookkeeping, and the shared training loop."""

import os
import random
import sys
from pathlib import Path

# Import torch before scikit-learn to avoid DLL conflicts on Windows.
import torch
from torch.utils.data import DataLoader

import lightning.pytorch as pl
import numpy as np
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from tqdm import tqdm

from .config import MONITOR_METRIC, ensure_directories

# Metrics printed by PrintMetricsCallback after every validation run.
EPOCH_METRIC_NAMES = (
    "train_epoch_loss",
    "train_epoch_mae",
    "train_epoch_rmse",
    "train_epoch_rmae",
    "train_epoch_r2",
    "val_loss",
    "val_mae",
    "val_rmse",
    "val_rmae",
    "val_r2",
)


def set_global_seed(seed=0):
    """Seed the Python, NumPy, PyTorch, and Lightning random number generators."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    pl.seed_everything(seed, workers=True)


def make_torch_generator(seed=0):
    """Return a PyTorch RNG seeded with ``seed`` for deterministic DataLoader shuffling."""
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def progress_factory(description):
    """Return a function that wraps an iterable in a tqdm progress bar."""

    def wrap(iterable):
        return tqdm(
            iterable,
            desc=description,
            ascii=True,
            dynamic_ncols=False,
            file=sys.stdout,
        )

    return wrap


def free_gpu_memory():
    """Release cached GPU memory between the charge-state models."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class PrintMetricsCallback(pl.Callback):
    """Print the training loss every N batches and the epoch metrics after validation."""

    def __init__(self, every_n_batches=5):
        super().__init__()
        self.every_n_batches = every_n_batches

    def on_train_epoch_start(self, trainer, pl_module):
        print(f"epoch={trainer.current_epoch + 1} started", flush=True)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if (batch_idx + 1) % self.every_n_batches != 0 and batch_idx != 0:
            return

        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        loss_value = float(loss.detach().cpu()) if loss is not None else float("nan")
        total_batches = trainer.num_training_batches
        print(
            f"epoch={trainer.current_epoch + 1} "
            f"batch={batch_idx + 1}/{total_batches} "
            f"train_loss={loss_value:.6f}",
            flush=True,
        )

    def on_validation_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        parts = []
        for name in EPOCH_METRIC_NAMES:
            if name in metrics:
                value = metrics[name]
                try:
                    value = float(value.detach().cpu())
                except AttributeError:
                    value = float(value)
                parts.append(f"{name}={value:.6f}")
        if parts:
            print(f"epoch={trainer.current_epoch + 1} " + " ".join(parts), flush=True)


# =============================================================================
# Checkpoint bookkeeping
# =============================================================================


def write_best_checkpoint(record_file, checkpoint_path, base_dir):
    """Store the best checkpoint path in ``record_file``, relative to ``base_dir`` if possible.

    Relative paths keep the record valid when the repository is moved.
    """
    checkpoint_path = Path(checkpoint_path).resolve()
    try:
        stored = checkpoint_path.relative_to(Path(base_dir).resolve()).as_posix()
    except ValueError:
        stored = str(checkpoint_path)
    Path(record_file).write_text(stored, encoding="utf-8")
    return stored


def read_best_checkpoint(record_file, checkpoint_dir, base_dir, hint):
    """Return the checkpoint recorded in ``record_file``.

    Falls back to the newest *.ckpt file below ``checkpoint_dir`` if the record
    is missing or points to a file that no longer exists.
    """
    record_file = Path(record_file)
    if record_file.exists():
        stored = record_file.read_text(encoding="utf-8").strip()
        if stored:
            path = Path(stored)
            if not path.is_absolute():
                path = Path(base_dir) / path
            if path.exists():
                return str(path)

    checkpoints = sorted(
        Path(checkpoint_dir).rglob("*.ckpt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint found under {checkpoint_dir}. {hint}")
    print(
        f"Warning: {record_file} is missing or invalid; using the newest checkpoint "
        f"{checkpoints[0]}",
        flush=True,
    )
    return str(checkpoints[0])


# =============================================================================
# Training loop shared by steps 03 and 08
# =============================================================================


def train_regressor(
    model,
    train_dataset,
    val_dataset,
    checkpoint_dir,
    log_dir,
    log_name,
    batch_size,
    num_workers,
    max_epochs,
    patience,
    print_every_n_batches,
    random_seed=0,
):
    """Fit ``model`` with early stopping on val_rmae and return the best checkpoint path."""
    pin_memory = torch.cuda.is_available()
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=make_torch_generator(random_seed),
        **loader_kwargs,
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    ensure_directories(checkpoint_dir, log_dir)
    checkpoint_callback = ModelCheckpoint(
        monitor=MONITOR_METRIC,
        dirpath=str(checkpoint_dir),
        filename="best-checkpoint-{epoch:02d}-{val_rmae:.4f}",
        save_top_k=1,
        mode="min",
    )
    early_stopping = EarlyStopping(
        monitor=MONITOR_METRIC,
        patience=patience,
        mode="min",
    )
    logger = CSVLogger(str(log_dir), name=log_name)

    trainer = pl.Trainer(
        max_epochs=max_epochs,
        callbacks=[
            early_stopping,
            checkpoint_callback,
            PrintMetricsCallback(every_n_batches=print_every_n_batches),
        ],
        accelerator="auto",
        devices=1,
        enable_progress_bar=False,
        logger=logger,
        log_every_n_steps=1,
        gradient_clip_val=1.0,
    )
    trainer.fit(model, train_loader, val_loader)

    best_model_path = checkpoint_callback.best_model_path
    if not best_model_path or not os.path.exists(best_model_path):
        raise RuntimeError("Training finished but no best checkpoint path was reported.")
    return best_model_path
