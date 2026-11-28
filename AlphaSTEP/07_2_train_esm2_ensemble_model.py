"""Step 07_2 - Train the final classifier with additional ESM2 residue features.

Purpose
-------
Variant of step 07. Every peptide of the screened splits (step 06) is first
passed through the frozen protein language model ESM2 (35M parameters,
facebook/esm2_t12_35M_UR50D). Its last-layer embedding of each residue
(480 values) is projected to the residue-embedding size and added to the
one-hot residue embedding of the same Transformer/CNN/BiLSTM ensemble as in
step 07. Data splits, architecture, loss, learning rate, early stopping,
batch size, and seed are otherwise identical to step 07, so the results of
steps 08 and 08_2 can be compared directly.

The ESM2 features are extracted once and reused by step 07_3 (they are
extracted again if step 06 has been rerun since). The ESM2 model is loaded
from models/esm2_t12_35M_UR50D/ if that directory exists, otherwise it is
downloaded from Hugging Face (about 140 MB).

Inputs
------
intermediate_files/06_{x,y,padding_mask}_{train,val,test}_charge<g>.npy   Step 06
intermediate_files/06_split_{train,val,test}_charge<g>.xlsx               Step 06
intermediate_files/03_preprocessing_charge<g>.pkl                         Step 03

Outputs
-------
intermediate_files/07_2_esm2_features_{train,val,test}_charge<g>.npy      ESM2 residue features (float16)
intermediate_files/checkpoints/07_2_esm2_ensemble_model_charge<g>/...     Best model checkpoint
intermediate_files/07_2_best_checkpoint_charge<g>.txt                     Path of the best checkpoint
outputs/training_logs/07_2_training_log_charge<g>/version_*/metrics.csv    Per-epoch training curves

Usage
-----
python 07_2_train_esm2_ensemble_model.py
"""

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
    MONITOR_METRIC,
    MONITOR_MODE,
    PATIENCE,
    RANDOM_SEED,
    WEIGHT_DECAY,
    current_charge_group,
    ensure_directories,
)
from alphastep.esm import PeptideEsmDataset, ensure_esm_features
from alphastep.model import EnsembleClassifier
from alphastep.paths import ESM_ENSEMBLE_MODEL_TAG, step03_paths, step06_paths, step07_2_paths
from alphastep.sequences import load_preprocessing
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
ESM_BATCH_SIZE = 1024   # peptides per ESM2 forward pass during feature extraction
ESM_DROPOUT = 0.10      # dropout after the ESM2 feature projection

# =============================================================================
# Functions
# =============================================================================


def validate_screened_split(data_paths, split):
    """Check shapes and label consistency of one screened split; return (x shape, labels)."""
    x = np.load(data_paths[f"x_{split}"], mmap_mode="r")
    y = np.load(data_paths[f"y_{split}"], mmap_mode="r")
    mask = np.load(data_paths[f"mask_{split}"], mmap_mode="r")
    if x.ndim != 3 or y.ndim != 1 or mask.shape != (len(x), x.shape[1]):
        raise ValueError(f"Screened {split} arrays have unexpected shapes: x={x.shape}, y={y.shape}, mask={mask.shape}")
    info = pd.read_excel(data_paths[f"split_{split}"])
    if len(x) != len(y) or len(x) != len(info):
        raise ValueError(f"Screened {split} row mismatch: x={len(x)}, y={len(y)}, info={len(info)}")
    if not np.array_equal(info["Label"].to_numpy(dtype=int), y.astype(int)):
        raise ValueError(f"Screened {split} labels do not match the .npy labels.")
    return x.shape, y


def main():
    set_global_seed(RANDOM_SEED)

    charge_group = current_charge_group()
    preprocessing_path = step03_paths(charge_group)["preprocessing"]
    data_paths = step06_paths(charge_group)
    paths = step07_2_paths(charge_group)
    ensure_directories(paths["checkpoint_dir"], paths["best_checkpoint"], paths["log_dir"], paths["esm_train"])

    required_inputs = [
        data_paths[f"{kind}_{split}"]
        for split in ("train", "val", "test")
        for kind in ("x", "y", "mask", "split")
    ] + [preprocessing_path]
    missing_inputs = [str(path) for path in required_inputs if not Path(path).exists()]
    if missing_inputs:
        raise FileNotFoundError(
            "Missing step-03/06 outputs. Run 03_preprocess_dataset.py and 06_screen_label_conflicts.py first:\n"
            + "\n".join(missing_inputs)
        )

    max_length = int(load_preprocessing(preprocessing_path)["max_length"])
    train_shape, y_train = validate_screened_split(data_paths, "train")
    val_shape, y_val = validate_screened_split(data_paths, "val")
    test_shape, _ = validate_screened_split(data_paths, "test")
    if {train_shape[1], val_shape[1], test_shape[1]} != {max_length}:
        raise ValueError(f"Encoded sequence length does not match max_length={max_length}.")

    # ---- ESM2 feature extraction (skipped if the feature files exist) ----
    ensure_esm_features(data_paths, paths, batch_size=ESM_BATCH_SIZE)
    # Reseed so that training does not depend on whether the features were just extracted.
    set_global_seed(RANDOM_SEED)
    esm_hidden_size = int(np.load(paths["esm_train"], mmap_mode="r").shape[-1])

    train_dataset = PeptideEsmDataset(
        data_paths["x_train"], data_paths["y_train"], data_paths["mask_train"], paths["esm_train"]
    )
    val_dataset = PeptideEsmDataset(
        data_paths["x_val"], data_paths["y_val"], data_paths["mask_val"], paths["esm_val"]
    )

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

    pos_weight = None
    if IMBALANCE_STRATEGY == "weighted_loss":
        pos_weight = compute_pos_weight(np.load(data_paths["y_train"]))

    print("ESM2 + ensemble training configuration:", flush=True)
    print(f"  charge group: {charge_group}", flush=True)
    print(f"  model tag: {ESM_ENSEMBLE_MODEL_TAG}", flush=True)
    print(f"  screened train / validation / test rows: {train_shape[0]} / {val_shape[0]} / {test_shape[0]}", flush=True)
    print(f"  ESM2 hidden size: {esm_hidden_size}", flush=True)
    print(f"  batch size: {BATCH_SIZE}", flush=True)
    print(f"  learning rate: {LEARNING_RATE}", flush=True)
    print(f"  weight decay: {WEIGHT_DECAY}", flush=True)
    print(f"  BCE pos_weight: {pos_weight}", flush=True)
    print(f"  monitor metric: {MONITOR_METRIC} ({MONITOR_MODE})", flush=True)
    print(f"  architecture: {MODEL_ARCHITECTURE}, esm_dropout={ESM_DROPOUT}", flush=True)
    print(f"  max epochs: {MAX_EPOCHS}, patience: {PATIENCE}", flush=True)

    model = EnsembleClassifier(
        input_size=train_shape[-1],
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        cnn_sequence_size=max_length,
        pos_weight=pos_weight,
        esm_feature_size=esm_hidden_size,
        esm_dropout=ESM_DROPOUT,
        **MODEL_ARCHITECTURE,
    )

    checkpoint_callback = ModelCheckpoint(
        monitor=MONITOR_METRIC,
        dirpath=str(paths["checkpoint_dir"]),
        filename="best-checkpoint-{epoch:02d}-{val_weighted_f1:.4f}",
        save_top_k=1,
        mode=MONITOR_MODE,
    )
    early_stopping = EarlyStopping(monitor=MONITOR_METRIC, patience=PATIENCE, mode=MONITOR_MODE)
    logger = CSVLogger(str(paths["log_dir"]), name=paths["log_name"])

    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS,
        callbacks=[early_stopping, checkpoint_callback, PrintMetricsCallback(every_n_batches=PRINT_EVERY_N_BATCHES)],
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
