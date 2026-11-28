"""Step 07_3 - Train a fully connected network on mean-pooled ESM2 features.

Purpose
-------
Variant of step 07 without the Transformer/CNN/BiLSTM ensemble. The ESM2
residue features of step 07_2 (frozen ESM2, 35M parameters, 480 values per
residue) are averaged over the residues of each peptide (padding excluded).
The resulting 480-dimensional vector is standardized with the training-split
mean and standard deviation and classified by a fully connected network
(480 -> 256 -> 128 -> 1, GELU, dropout 0.15; see alphastep/esm.py). Loss
(weighted BCE), optimizer, learning rate, early stopping, batch size, seed,
and the screened splits are the same as in step 07.

If the ESM2 features of step 07_2 do not exist yet (or step 06 has been rerun
since they were extracted), they are extracted here.

Inputs
------
intermediate_files/06_{y,padding_mask}_{train,val,test}_charge<g>.npy     Step 06
intermediate_files/06_split_{train,val,test}_charge<g>.xlsx               Step 06
intermediate_files/07_2_esm2_features_{train,val,test}_charge<g>.npy      Step 07_2 (created if missing)

Outputs
-------
intermediate_files/07_3_esm2_mean_features_{train,val,test}_charge<g>.npy Mean-pooled ESM2 features
intermediate_files/checkpoints/07_3_esm2_mlp_model_charge<g>/...          Best model checkpoint
intermediate_files/07_3_best_checkpoint_charge<g>.txt                     Path of the best checkpoint
outputs/training_logs/07_3_training_log_charge<g>/version_*/metrics.csv    Per-epoch training curves

Usage
-----
python 07_3_train_esm2_mlp_model.py
"""

from pathlib import Path

from torch.utils.data import DataLoader

import lightning.pytorch as pl
import numpy as np
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from alphastep.config import (
    IMBALANCE_STRATEGY,
    LEARNING_RATE,
    MAX_EPOCHS,
    MONITOR_METRIC,
    MONITOR_MODE,
    PATIENCE,
    RANDOM_SEED,
    WEIGHT_DECAY,
    current_charge_group,
    ensure_directories,
)
from alphastep.esm import EsmMlpClassifier, PooledFeatureDataset, ensure_esm_features, mean_pool_features
from alphastep.paths import ESM_MLP_MODEL_TAG, step06_paths, step07_2_paths, step07_3_paths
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
PRINT_EVERY_N_BATCHES = 50
ESM_BATCH_SIZE = 1024       # only used if the ESM2 features must be extracted
HIDDEN_SIZES = (256, 128)   # hidden layers of the fully connected network
DROPOUT = 0.15

# =============================================================================
# Functions
# =============================================================================


def main():
    set_global_seed(RANDOM_SEED)

    charge_group = current_charge_group()
    data_paths = step06_paths(charge_group)
    esm_paths = step07_2_paths(charge_group)
    paths = step07_3_paths(charge_group)
    ensure_directories(paths["checkpoint_dir"], paths["best_checkpoint"], paths["log_dir"], paths["pooled_train"])

    required_inputs = [
        data_paths[f"{kind}_{split}"] for split in ("train", "val", "test") for kind in ("y", "mask", "split")
    ]
    missing_inputs = [str(path) for path in required_inputs if not Path(path).exists()]
    if missing_inputs:
        raise FileNotFoundError(
            "Missing step-06 outputs. Run 06_screen_label_conflicts.py first:\n" + "\n".join(missing_inputs)
        )

    # ---- ESM2 residue features (shared with step 07_2) and mean pooling ----
    ensure_esm_features(data_paths, esm_paths, batch_size=ESM_BATCH_SIZE)
    # Reseed so that training does not depend on whether the features were just extracted.
    set_global_seed(RANDOM_SEED)
    pooled, labels = {}, {}
    for split in ("train", "val", "test"):
        pooled[split] = mean_pool_features(esm_paths[f"esm_{split}"], data_paths[f"mask_{split}"])
        labels[split] = np.load(data_paths[f"y_{split}"])
        if len(pooled[split]) != len(labels[split]):
            raise ValueError(f"{split}: {len(pooled[split])} feature rows but {len(labels[split])} labels.")
        np.save(paths[f"pooled_{split}"], pooled[split])
        print(f"Saved {paths[f'pooled_{split}']}: {pooled[split].shape}", flush=True)

    train_loader = DataLoader(
        PooledFeatureDataset(pooled["train"], labels["train"]),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=make_torch_generator(RANDOM_SEED),
    )
    val_loader = DataLoader(
        PooledFeatureDataset(pooled["val"], labels["val"]), batch_size=BATCH_SIZE, shuffle=False
    )

    pos_weight = None
    if IMBALANCE_STRATEGY == "weighted_loss":
        pos_weight = compute_pos_weight(labels["train"])

    input_size = pooled["train"].shape[1]
    print("ESM2 + fully connected network training configuration:", flush=True)
    print(f"  charge group: {charge_group}", flush=True)
    print(f"  model tag: {ESM_MLP_MODEL_TAG}", flush=True)
    print(f"  train / validation / test rows: {len(labels['train'])} / {len(labels['val'])} / {len(labels['test'])}", flush=True)
    print(f"  network: {input_size} -> {' -> '.join(map(str, HIDDEN_SIZES))} -> 1, dropout {DROPOUT}", flush=True)
    print(f"  batch size: {BATCH_SIZE}", flush=True)
    print(f"  learning rate: {LEARNING_RATE}", flush=True)
    print(f"  weight decay: {WEIGHT_DECAY}", flush=True)
    print(f"  BCE pos_weight: {pos_weight}", flush=True)
    print(f"  monitor metric: {MONITOR_METRIC} ({MONITOR_MODE})", flush=True)
    print(f"  max epochs: {MAX_EPOCHS}, patience: {PATIENCE}", flush=True)

    model = EsmMlpClassifier(
        input_size=input_size,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        hidden_sizes=HIDDEN_SIZES,
        dropout=DROPOUT,
        pos_weight=pos_weight,
    )
    model.set_feature_scaling(pooled["train"])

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
