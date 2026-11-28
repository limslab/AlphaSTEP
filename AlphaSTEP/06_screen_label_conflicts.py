"""Step 06 - Remove peptides whose label conflicts with out-of-fold model scores.

Purpose
-------
Screen out weakly supported or likely mislabeled peptides without test-set
leakage:
1. Split the step-03 training split into N_SPLITS stratified folds.
2. For each fold, train a fresh classifier on the other folds (with an inner
   validation subset for early stopping) and predict p(D) for
   * the held-out fold (one out-of-fold score per training peptide), and
   * the whole validation and test splits (averaged over the N_SPLITS models).
3. In every split, remove
   * L peptides with p(D) >= CONFLICT_L_TO_D_SCORE, and
   * D peptides with p(D) <= CONFLICT_D_TO_L_SCORE.
Temporary fold checkpoints are deleted after use.

Inputs
------
intermediate_files/03_{x,y}_{train,val,test}_charge<g>.npy       Step 03
intermediate_files/03_split_{train,val,test}_charge<g>.xlsx      Step 03
intermediate_files/03_preprocessing_charge<g>.pkl                Step 03

Outputs
-------
intermediate_files/06_{x,y,padding_mask}_{train,val,test}_charge<g>.npy   Screened splits
intermediate_files/06_split_{train,val,test}_charge<g>.xlsx               Screened split sequences
intermediate_files/06_x_all_charge<g>.npy, 06_y_all_charge<g>.npy         All screened splits combined
outputs/06_screened_dataset_charge<g>.xlsx                                Screened dataset (columns x, y)

Usage
-----
python 06_screen_label_conflicts.py
"""

import shutil
import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset

import lightning.pytorch as pl
import numpy as np
import pandas as pd
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import StratifiedKFold, train_test_split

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
from alphastep.model import EnsembleClassifier, build_classifier
from alphastep.paths import step03_paths, step06_paths
from alphastep.sequences import load_preprocessing
from alphastep.training import compute_pos_weight, make_torch_generator, set_global_seed

# =============================================================================
# Configuration
# =============================================================================

N_SPLITS = 5
# The same thresholds are applied to train, validation, and test. Training
# scores are single out-of-fold p(D); validation/test scores are the mean of
# the N_SPLITS fold models.
CONFLICT_L_TO_D_SCORE = 0.55  # drop labeled L if p(D) >= 0.55 (weak or false negative)
CONFLICT_D_TO_L_SCORE = 0.45  # drop labeled D if p(D) <= 0.45 (weak or false positive)

BATCH_SIZE = 4096
NUM_WORKERS = 2
INNER_VALIDATION_FRACTION = 0.10  # early-stopping subset taken from each fold's training part
COPY_BATCH_SIZE = 8192            # rows copied per chunk when writing .npy files

# =============================================================================
# Datasets
# =============================================================================


class EncodedArrayDataset(Dataset):
    """Memory-mapped encoded sequences with labels, used for training and OOF prediction."""

    def __init__(self, x_path, y_path):
        self.x = np.load(x_path, mmap_mode="r")
        self.y = np.load(y_path, mmap_mode="r")
        if len(self.x) != len(self.y):
            raise ValueError(f"Encoded x/y row mismatch: {len(self.x)} vs {len(self.y)}")
        if self.x.ndim != 3 or self.x.shape[-1] < 1:
            raise ValueError(f"Expected encoded x with shape (N, length, features), got {self.x.shape}")

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        x_onehot = np.array(self.x[idx], dtype=np.float32, copy=True)
        # Channel 0 is the padding token, so it doubles as the padding mask.
        padding_mask = x_onehot[:, 0] >= 0.5
        return {
            "x_onehot": torch.from_numpy(x_onehot),
            "y": torch.tensor(float(self.y[idx]), dtype=torch.float32),
            "padding_mask": torch.from_numpy(padding_mask),
        }


class EncodedPredictionDataset(Dataset):
    """Feature-only dataset used to score the validation and test splits."""

    def __init__(self, x_path):
        self.x = np.load(x_path, mmap_mode="r")
        if self.x.ndim != 3 or self.x.shape[-1] < 1:
            raise ValueError(f"Expected encoded x with shape (N, length, features), got {self.x.shape}")

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        x_onehot = np.array(self.x[idx], dtype=np.float32, copy=True)
        padding_mask = x_onehot[:, 0] >= 0.5
        return {
            "x_onehot": torch.from_numpy(x_onehot),
            "padding_mask": torch.from_numpy(padding_mask),
        }


# =============================================================================
# Cross-validated scoring
# =============================================================================


def make_loader(dataset, indices, shuffle, pin_memory, persistent_workers=False, seed=RANDOM_SEED):
    subset = Subset(dataset, np.asarray(indices, dtype=np.int64).tolist())
    return DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=make_torch_generator(seed) if shuffle else None,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
        persistent_workers=bool(persistent_workers and NUM_WORKERS > 0),
    )


def predict_probabilities(model, loader, device, expected_count):
    """Return sigmoid(logit) for every sample of ``loader`` in loader order."""
    probabilities = np.empty(expected_count, dtype=np.float32)
    cursor = 0
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x_onehot = batch["x_onehot"].to(device, non_blocking=True)
            padding_mask = batch["padding_mask"].to(device, non_blocking=True)
            logits = model(x_onehot, None, padding_mask)
            batch_probabilities = torch.sigmoid(logits).view(-1).cpu().numpy()
            next_cursor = cursor + len(batch_probabilities)
            probabilities[cursor:next_cursor] = batch_probabilities
            cursor = next_cursor

    if cursor != expected_count:
        raise RuntimeError(f"Prediction count mismatch: {cursor} vs {expected_count}")
    return probabilities


def predict_external_dataset(model, dataset, device):
    """Score every sample of a validation/test dataset."""
    pin_memory = torch.cuda.is_available()
    indices = np.arange(len(dataset), dtype=np.int64)
    loader = make_loader(dataset, indices, shuffle=False, pin_memory=pin_memory)
    try:
        return predict_probabilities(model, loader, device, expected_count=len(dataset))
    finally:
        del loader


def train_and_predict_fold(
    train_dataset,
    train_labels,
    validation_dataset,
    test_dataset,
    outer_train_indices,
    held_out_indices,
    fold,
    input_size,
    max_length,
    checkpoint_root,
    device,
):
    """Train one fold model and return p(D) for the held-out fold, validation, and test."""
    fold_seed = RANDOM_SEED
    set_global_seed(fold_seed)

    fit_indices, inner_validation_indices = train_test_split(
        np.asarray(outer_train_indices, dtype=np.int64),
        test_size=INNER_VALIDATION_FRACTION,
        random_state=fold_seed,
        shuffle=True,
        stratify=train_labels[outer_train_indices],
    )

    pos_weight = None
    if IMBALANCE_STRATEGY == "weighted_loss":
        pos_weight = compute_pos_weight(train_labels[fit_indices])

    pin_memory = torch.cuda.is_available()
    train_loader = make_loader(
        train_dataset,
        fit_indices,
        shuffle=True,
        pin_memory=pin_memory,
        persistent_workers=True,
    )
    validation_loader = make_loader(
        train_dataset,
        inner_validation_indices,
        shuffle=False,
        pin_memory=pin_memory,
        persistent_workers=True,
    )

    model = build_classifier(input_size, max_length, pos_weight, LEARNING_RATE, WEIGHT_DECAY)
    fold_checkpoint_dir = Path(checkpoint_root) / f"fold_{fold}"
    fold_checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_callback = ModelCheckpoint(
        monitor=MONITOR_METRIC,
        dirpath=str(fold_checkpoint_dir),
        filename="best-{epoch:02d}-{val_weighted_f1:.4f}",
        save_top_k=1,
        mode=MONITOR_MODE,
    )
    early_stopping = EarlyStopping(
        monitor=MONITOR_METRIC,
        patience=PATIENCE,
        mode=MONITOR_MODE,
    )

    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS,
        callbacks=[checkpoint_callback, early_stopping],
        accelerator="auto",
        devices=1,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
        log_every_n_steps=1,
        gradient_clip_val=1.0,
        num_sanity_val_steps=0,
    )
    trainer.fit(model, train_loader, validation_loader)

    best_model_path = checkpoint_callback.best_model_path
    if not best_model_path:
        raise RuntimeError(f"No best checkpoint was saved for fold={fold}.")

    del trainer
    del model

    best_model = EnsembleClassifier.load_from_checkpoint(best_model_path, map_location=device)
    best_model.to(device)
    held_out_loader = make_loader(
        train_dataset,
        held_out_indices,
        shuffle=False,
        pin_memory=pin_memory,
    )
    try:
        held_out_probabilities = predict_probabilities(
            best_model,
            held_out_loader,
            device,
            expected_count=len(held_out_indices),
        )
    finally:
        del held_out_loader

    validation_probabilities = predict_external_dataset(best_model, validation_dataset, device)
    test_probabilities = predict_external_dataset(best_model, test_dataset, device)

    del best_model
    del train_loader
    del validation_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    shutil.rmtree(fold_checkpoint_dir, ignore_errors=True)
    return held_out_probabilities, validation_probabilities, test_probabilities


def screen_by_label_conflict(labels, scores):
    """Return the keep mask and the L->D / D->L conflict masks."""
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=np.float32)
    if labels.shape != scores.shape:
        raise ValueError(f"Label/score length mismatch: labels={labels.shape}, scores={scores.shape}")

    conflict_l_to_d = (labels == 0) & (scores >= CONFLICT_L_TO_D_SCORE)
    conflict_d_to_l = (labels == 1) & (scores <= CONFLICT_D_TO_L_SCORE)
    keep_mask = ~(conflict_l_to_d | conflict_d_to_l)
    return keep_mask, conflict_l_to_d, conflict_d_to_l


# =============================================================================
# Output writing
# =============================================================================


def save_indexed_npy(source, indices, output_path, dtype):
    """Write ``source[indices]`` to a memory-mapped .npy file in chunks."""
    indices = np.asarray(indices, dtype=np.int64)
    output = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=dtype,
        shape=(len(indices),) + tuple(source.shape[1:]),
    )
    try:
        for start in range(0, len(indices), COPY_BATCH_SIZE):
            end = min(start + COPY_BATCH_SIZE, len(indices))
            output[start:end] = np.asarray(source[indices[start:end]], dtype=dtype)
        output.flush()
    finally:
        del output


def save_screened_split(source_paths, target_paths, split, keep_mask):
    """Write the kept rows of one split and return them as an (x, y) table."""
    source_x = np.load(source_paths[f"x_{split}"], mmap_mode="r")
    source_y = np.load(source_paths[f"y_{split}"], mmap_mode="r")
    source_info = pd.read_excel(source_paths[f"split_{split}"])
    if len(source_x) != len(source_y) or len(source_x) != len(source_info):
        raise ValueError(
            f"Source split mismatch for {source_paths[f'split_{split}']}: "
            f"x={len(source_x)}, y={len(source_y)}, info={len(source_info)}"
        )
    if not np.array_equal(source_info["Label"].to_numpy(dtype=int), source_y.astype(int)):
        raise ValueError(f"Labels do not match for source split {source_paths[f'split_{split}']}.")

    keep_indices = np.flatnonzero(keep_mask)
    save_indexed_npy(source_x, keep_indices, target_paths[f"x_{split}"], np.float32)
    np.save(target_paths[f"y_{split}"], np.asarray(source_y[keep_indices], dtype=np.float32))
    source_padding_mask = np.asarray(source_x[:, :, 0] >= 0.5, dtype=bool)
    save_indexed_npy(source_padding_mask, keep_indices, target_paths[f"mask_{split}"], bool)

    screened_info = source_info.iloc[keep_indices].reset_index(drop=True)
    screened_info.to_excel(target_paths[f"split_{split}"], index=False, sheet_name="Dataset", engine="openpyxl")
    return pd.DataFrame(
        {
            "x": screened_info["Sequence"].astype(str),
            "y": screened_info["Label"].astype(int),
        }
    )


def save_concatenated_npy(source_paths, output_path):
    """Concatenate several .npy arrays along axis 0 into one memory-mapped file."""
    sources = [np.load(path, mmap_mode="r") for path in source_paths]
    if not sources:
        raise ValueError("No source arrays were provided.")
    total_rows = sum(len(source) for source in sources)
    output = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.float32,
        shape=(total_rows,) + tuple(sources[0].shape[1:]),
    )
    try:
        cursor = 0
        for source in sources:
            if tuple(source.shape[1:]) != tuple(sources[0].shape[1:]):
                raise ValueError("Cannot concatenate arrays with different feature shapes.")
            for start in range(0, len(source), COPY_BATCH_SIZE):
                end = min(start + COPY_BATCH_SIZE, len(source))
                output[cursor + start : cursor + end] = np.asarray(source[start:end], dtype=np.float32)
            cursor += len(source)
        output.flush()
    finally:
        del output


# =============================================================================
# Main
# =============================================================================


def main():
    set_global_seed(RANDOM_SEED)

    charge_group = current_charge_group()
    source_paths = step03_paths(charge_group)
    paths = step06_paths(charge_group)
    ensure_directories(paths["x_train"], paths["screened_dataset"])

    required_inputs = [
        source_paths[key]
        for key in (
            "x_train", "y_train", "split_train",
            "x_val", "y_val", "split_val",
            "x_test", "y_test", "split_test",
            "preprocessing",
        )
    ]
    missing_inputs = [str(path) for path in required_inputs if not Path(path).exists()]
    if missing_inputs:
        raise FileNotFoundError(
            "Missing step-03 outputs. Run 03_preprocess_dataset.py first:\n" + "\n".join(missing_inputs)
        )

    preprocessing = load_preprocessing(source_paths["preprocessing"])
    max_length = int(preprocessing["max_length"])
    train_dataset = EncodedArrayDataset(source_paths["x_train"], source_paths["y_train"])
    validation_dataset = EncodedPredictionDataset(source_paths["x_val"])
    test_dataset = EncodedPredictionDataset(source_paths["x_test"])
    train_labels = np.asarray(train_dataset.y, dtype=np.int64)

    if train_dataset.x.shape[1] != max_length:
        raise ValueError(
            f"Train encoded length {train_dataset.x.shape[1]} does not match preprocessing max_length={max_length}."
        )

    print("Leakage-safe screening configuration:", flush=True)
    print(f"  original train rows: {len(train_dataset)}", flush=True)
    print(f"  original validation rows: {len(validation_dataset)}", flush=True)
    print(f"  original test rows: {len(test_dataset)}", flush=True)
    print(f"  stratified folds on train only: {N_SPLITS}", flush=True)
    print("  each train sample receives exactly 1 OOF score", flush=True)
    print(f"  drop labeled L if p(D) >= {CONFLICT_L_TO_D_SCORE:.2f}", flush=True)
    print(f"  drop labeled D if p(D) <= {CONFLICT_D_TO_L_SCORE:.2f}", flush=True)
    print(f"  imbalance strategy: {IMBALANCE_STRATEGY}", flush=True)
    print(
        f"  val/test scores: mean p(D) from the {N_SPLITS} fold models; same thresholds as train",
        flush=True,
    )

    train_oof_scores = np.full(len(train_dataset), np.nan, dtype=np.float32)
    validation_score_sums = np.zeros(len(validation_dataset), dtype=np.float32)
    test_score_sums = np.zeros(len(test_dataset), dtype=np.float32)
    assignment_count = np.zeros(len(train_dataset), dtype=np.int8)
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    input_size = train_dataset.x.shape[-1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with tempfile.TemporaryDirectory(prefix="06_screen_cv_", dir=paths["temp_dir"]) as checkpoint_root:
        for fold, (outer_train_indices, held_out_indices) in enumerate(
            cv.split(np.zeros(len(train_labels), dtype=np.uint8), train_labels),
            start=1,
        ):
            print(
                f"Training fold {fold}/{N_SPLITS} "
                f"(fit={len(outer_train_indices)}, held-out={len(held_out_indices)})",
                flush=True,
            )
            held_out_probabilities, validation_probabilities, test_probabilities = train_and_predict_fold(
                train_dataset,
                train_labels,
                validation_dataset,
                test_dataset,
                outer_train_indices,
                held_out_indices,
                fold,
                input_size,
                max_length,
                checkpoint_root,
                device,
            )
            train_oof_scores[held_out_indices] = held_out_probabilities
            assignment_count[held_out_indices] += 1
            validation_score_sums += validation_probabilities
            test_score_sums += test_probabilities

    if not np.all(assignment_count == 1):
        raise RuntimeError(
            "Each train sequence must receive exactly one OOF score. "
            f"Got assignment counts ranging from {int(assignment_count.min())} to {int(assignment_count.max())}."
        )
    if np.isnan(train_oof_scores).any():
        raise RuntimeError("Train OOF scores still contain missing values.")

    validation_scores = validation_score_sums / N_SPLITS
    test_scores = test_score_sums / N_SPLITS
    validation_labels = np.load(source_paths["y_val"]).astype(int)
    test_labels = np.load(source_paths["y_test"]).astype(int)

    results = {
        "train": (train_oof_scores, *screen_by_label_conflict(train_labels, train_oof_scores)),
        "val": (validation_scores, *screen_by_label_conflict(validation_labels, validation_scores)),
        "test": (test_scores, *screen_by_label_conflict(test_labels, test_scores)),
    }

    screened_tables = [
        save_screened_split(source_paths, paths, split, results[split][1])
        for split in ("train", "val", "test")
    ]

    save_concatenated_npy([paths["x_train"], paths["x_val"], paths["x_test"]], paths["x_all"])
    np.save(
        paths["y_all"],
        np.concatenate(
            [np.load(paths["y_train"]), np.load(paths["y_val"]), np.load(paths["y_test"])]
        ).astype(np.float32),
    )
    pd.concat(screened_tables, ignore_index=True).to_excel(
        paths["screened_dataset"],
        index=False,
        sheet_name="Dataset",
        engine="openpyxl",
    )

    print("Leakage-safe screening complete:", flush=True)
    for split, (scores, keep, l_to_d, d_to_l) in results.items():
        score_range = "empty" if len(scores) == 0 else f"{float(np.min(scores)):.4f}..{float(np.max(scores)):.4f}"
        print(
            f"  {split}: kept {int(keep.sum())}/{len(keep)}, "
            f"conflict L->D={int(l_to_d.sum())}, conflict D->L={int(d_to_l.sum())}, "
            f"score range={score_range}",
            flush=True,
        )
    print(f"  combined x: {paths['x_all']}", flush=True)
    print(f"  combined y: {paths['y_all']}", flush=True)
    print(f"  screened dataset: {paths['screened_dataset']}", flush=True)


if __name__ == "__main__":
    main()
