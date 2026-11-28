"""Step 07 - Train the final L/D classifier on the screened dataset.

Purpose
-------
Train the same architecture and hyperparameters as step 04, but on the
screened training split of step 06, with early stopping on the weighted F1
of the screened validation split. The encoder/metadata of step 03 are copied
to a step-07 file so that later steps load a self-contained model package.

Inputs
------
intermediate_files/06_{x,y,padding_mask}_{train,val,test}_charge<g>.npy   Step 06
intermediate_files/06_split_{train,val,test}_charge<g>.xlsx               Step 06
intermediate_files/03_preprocessing_charge<g>.pkl                         Step 03

Outputs
-------
intermediate_files/07_preprocessing_charge<g>.pkl                         Copy of the step-03 encoder
intermediate_files/checkpoints/07_screened_model_charge<g>/...            Best model checkpoint
intermediate_files/07_best_checkpoint_charge<g>.txt                       Path of the best checkpoint
outputs/training_logs/07_training_log_charge<g>/version_*/metrics.csv      Per-epoch training curves

Usage
-----
python 07_train_screened_model.py
"""

import shutil
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import lightning.pytorch as pl
import numpy as np
import pandas as pd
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
from alphastep.paths import step03_paths, step06_paths, step07_paths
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


def validate_screened_split(data_paths, split):
    """Check shapes and label consistency of one screened split; return (x shape, labels)."""
    x = np.load(data_paths[f"x_{split}"], mmap_mode="r")
    y = np.load(data_paths[f"y_{split}"], mmap_mode="r")
    mask = np.load(data_paths[f"mask_{split}"], mmap_mode="r")
    if x.ndim != 3:
        raise ValueError(f"Screened {split} x must have shape (N, length, features), got {x.shape}")
    if y.ndim != 1:
        raise ValueError(f"Screened {split} y must have shape (N,), got {y.shape}")
    if mask.ndim != 2 or mask.shape != (len(x), x.shape[1]):
        raise ValueError(
            f"Screened {split} padding mask must have shape {(len(x), x.shape[1])}, got {mask.shape}"
        )
    info = pd.read_excel(data_paths[f"split_{split}"])
    if len(x) != len(y) or len(x) != len(mask) or len(x) != len(info):
        raise ValueError(
            f"Screened {split} row mismatch: x={len(x)}, y={len(y)}, mask={len(mask)}, info={len(info)}"
        )
    if not np.array_equal(info["Label"].to_numpy(dtype=int), y.astype(int)):
        raise ValueError(f"Screened {split} labels do not match the .npy labels.")
    return x.shape, y


def main():
    set_global_seed(RANDOM_SEED)

    charge_group = current_charge_group()
    source_preprocessing = step03_paths(charge_group)["preprocessing"]
    data_paths = step06_paths(charge_group)
    paths = step07_paths(charge_group)
    ensure_directories(paths["checkpoint_dir"], paths["best_checkpoint"], paths["log_dir"])

    required_inputs = [
        data_paths[f"{kind}_{split}"]
        for split in ("train", "val", "test")
        for kind in ("x", "y", "mask", "split")
    ] + [source_preprocessing]
    missing_inputs = [str(path) for path in required_inputs if not Path(path).exists()]
    if missing_inputs:
        raise FileNotFoundError(
            "Missing step-06 outputs. Run 06_screen_label_conflicts.py first:\n" + "\n".join(missing_inputs)
        )

    shutil.copyfile(source_preprocessing, paths["preprocessing"])
    preprocessing = load_preprocessing(paths["preprocessing"])
    max_length = int(preprocessing["max_length"])
    target_name = preprocessing.get("target_name", "PeptideType")

    train_shape, y_train = validate_screened_split(data_paths, "train")
    val_shape, y_val = validate_screened_split(data_paths, "val")
    test_shape, y_test = validate_screened_split(data_paths, "test")
    if train_shape[1] != max_length or val_shape[1] != max_length or test_shape[1] != max_length:
        raise ValueError(
            f"Screened encoded sequence length does not match preprocessing max_length={max_length}: "
            f"train={train_shape}, val={val_shape}, test={test_shape}"
        )
    empty_splits = [
        name
        for name, shape in (("train", train_shape), ("validation", val_shape), ("test", test_shape))
        if shape[0] == 0
    ]
    if empty_splits:
        raise ValueError(
            "Step 06 produced an empty screened split: "
            + ", ".join(empty_splits)
            + ". Check the screening thresholds of step 06."
        )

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

    input_size = train_shape[-1]
    pos_weight = None
    if IMBALANCE_STRATEGY == "weighted_loss":
        pos_weight = compute_pos_weight(np.load(data_paths["y_train"]))

    print("Screened-data training configuration:", flush=True)
    print(f"  charge group: {charge_group}", flush=True)
    print(f"  model tag: {MODEL_TAG}", flush=True)
    print(f"  target: {target_name}", flush=True)
    print(f"  screened train shape: {train_shape}", flush=True)
    print(f"  screened validation shape: {val_shape}", flush=True)
    print(f"  screened test shape: {test_shape}", flush=True)
    print(f"  validation class counts: {dict(zip(*np.unique(y_val.astype(int), return_counts=True)))}", flush=True)
    print(f"  test class counts: {dict(zip(*np.unique(y_test.astype(int), return_counts=True)))}", flush=True)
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
    print(f"Saved screened preprocessing metadata to {paths['preprocessing']}", flush=True)


if __name__ == "__main__":
    main()
