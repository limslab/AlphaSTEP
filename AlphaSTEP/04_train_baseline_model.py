"""Step 04 - Train the baseline L/D classifier on the unscreened dataset.

Purpose
-------
Train the Transformer/CNN/BiLSTM classifier (alphastep/model.py) on the
training split of step 03, with early stopping on the weighted validation F1.
Class imbalance is handled according to IMBALANCE_STRATEGY in
alphastep/config.py (default: weighted BCE loss with pos_weight = n_L / n_D).

Inputs
------
intermediate_files/03_{x,y,padding_mask}_{train,val}_charge<g>.npy   Step 03
intermediate_files/03_preprocessing_charge<g>.pkl                     Step 03

Outputs
-------
intermediate_files/checkpoints/04_baseline_model_charge<g>/...        Best model checkpoint
intermediate_files/04_best_checkpoint_charge<g>.txt                   Path of the best checkpoint
outputs/training_logs/04_training_log_charge<g>/version_*/metrics.csv  Per-epoch training curves

Usage
-----
python 04_train_baseline_model.py
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader

import lightning.pytorch as pl
import numpy as np
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from alphastep.config import (
    IMBALANCE_STRATEGY,
    LEARNING_RATE,
    MAX_EPOCHS,
    MODEL_ARCHITECTURE,
    MODEL_TAG,
    MONITOR_METRIC,
    MONITOR_MODE,
    PATIENCE,
    RANDOM_SEED,
    WEIGHT_DECAY,
    current_charge_group,
    ensure_directories,
)
from alphastep.model import build_classifier
from alphastep.paths import step03_paths, step04_paths
from alphastep.sequences import PeptideDataset, load_preprocessing
from alphastep.training import (
    PrintMetricsCallback,
    compute_pos_weight,
    make_torch_generator,
    set_global_seed,
)

# =============================================================================
# Configuration
# =============================================================================

BATCH_SIZE = 4096
NUM_WORKERS = 2
PRINT_EVERY_N_BATCHES = 50

# =============================================================================
# Functions
# =============================================================================


def main():
    set_global_seed(RANDOM_SEED)

    charge_group = current_charge_group()
    data_paths = step03_paths(charge_group)
    paths = step04_paths(charge_group)
    ensure_directories(paths["checkpoint_dir"], paths["best_checkpoint"], paths["log_dir"])

    preprocessing = load_preprocessing(data_paths["preprocessing"])
    max_length = preprocessing["max_length"]
    target_name = preprocessing.get("target_name", "Target")

    train_dataset = PeptideDataset(data_paths["x_train"], data_paths["y_train"], data_paths["mask_train"])
    val_dataset = PeptideDataset(data_paths["x_val"], data_paths["y_val"], data_paths["mask_val"])

    pin_memory = torch.cuda.is_available()
    loader_kwargs = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": pin_memory,
        "persistent_workers": NUM_WORKERS > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=make_torch_generator(RANDOM_SEED),
        **loader_kwargs,
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    x_train_shape = np.load(data_paths["x_train"], mmap_mode="r").shape
    input_size = x_train_shape[-1]
    pos_weight = None
    if IMBALANCE_STRATEGY == "weighted_loss":
        pos_weight = compute_pos_weight(np.load(data_paths["y_train"]))

    print("Training configuration:", flush=True)
    print(f"  charge group: {charge_group}", flush=True)
    print(f"  model tag: {MODEL_TAG}", flush=True)
    print(f"  target: {target_name}", flush=True)
    print(f"  train shape: {x_train_shape}", flush=True)
    print(f"  validation samples: {len(val_dataset)}", flush=True)
    print(f"  batch size: {BATCH_SIZE}", flush=True)
    print(f"  dataloader workers: {NUM_WORKERS}", flush=True)
    print(f"  pin memory: {pin_memory}", flush=True)
    print(f"  learning rate: {LEARNING_RATE}", flush=True)
    print(f"  weight decay: {WEIGHT_DECAY}", flush=True)
    print(f"  imbalance strategy: {IMBALANCE_STRATEGY}", flush=True)
    print(f"  BCE pos_weight: {pos_weight}", flush=True)
    print(f"  monitor metric: {MONITOR_METRIC} ({MONITOR_MODE})", flush=True)
    print(f"  architecture: {MODEL_ARCHITECTURE}", flush=True)
    print(f"  max epochs: {MAX_EPOCHS}", flush=True)
    print(f"  patience: {PATIENCE}", flush=True)

    model = build_classifier(input_size, max_length, pos_weight, LEARNING_RATE, WEIGHT_DECAY)

    checkpoint_callback = ModelCheckpoint(
        monitor=MONITOR_METRIC,
        dirpath=str(paths["checkpoint_dir"]),
        filename="best-checkpoint-{epoch:02d}-{val_weighted_f1:.4f}",
        save_top_k=1,
        mode=MONITOR_MODE,
    )
    early_stopping = EarlyStopping(
        monitor=MONITOR_METRIC,
        patience=PATIENCE,
        mode=MONITOR_MODE,
    )
    logger = CSVLogger(str(paths["log_dir"]), name=paths["log_name"])

    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS,
        callbacks=[
            early_stopping,
            checkpoint_callback,
            PrintMetricsCallback(every_n_batches=PRINT_EVERY_N_BATCHES),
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
    if not best_model_path:
        raise RuntimeError("Training finished but no best checkpoint path was reported.")

    Path(paths["best_checkpoint"]).write_text(best_model_path, encoding="utf-8")
    print(f"Best checkpoint: {best_model_path}", flush=True)
    print(f"Saved best checkpoint path to {paths['best_checkpoint']}", flush=True)


if __name__ == "__main__":
    main()
