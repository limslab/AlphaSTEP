"""Step 11 - Five-fold cross-validation of the classifier on the screened dataset.

Purpose
-------
Train five independent models from scratch and evaluate each on its held-out
fold (no existing checkpoint is used).
* Outer split: StratifiedGroupKFold (5 folds) grouped by sequence, so the same
  sequence never appears in two folds. Conflicting labels raise an error.
* Inner split: from the four training folds, about INNER_VALIDATION_FRACTION
  is held out (again grouped and stratified) for early stopping only.
* Each held-out fold is used only for the final evaluation.

Note: the screened dataset was already produced by the upstream screening
(step 06). This step evaluates retraining on the screened population; it is
not an unbiased cross-validation of the whole pipeline including screening.

Inputs
------
outputs/06_screened_dataset_charge<g>.xlsx         Step 06 (default INPUT_FILE; columns x, y)

Outputs
-------
outputs/11_cv_oof_predictions_charge<g>.csv        Out-of-fold D probability of every row
outputs/11_cv_split_manifest_charge<g>.csv         Fold and role (fit/validation/test) of every row
outputs/11_cv_fold_metrics_charge<g>.csv           Metrics per fold
outputs/11_cv_summary_charge<g>.csv                Mean, SD, and pooled OOF value of each metric
outputs/11_cv_run_metadata_charge<g>.json          Configuration and provenance
outputs/training_logs/11_training_log_charge<g>/fold_<k>/version_*/metrics.csv   Training curves per fold
intermediate_files/checkpoints/11_cross_validation_charge<g>/fold_<k>/  Best checkpoint per fold
intermediate_files/11_cv_*_partial_charge<g>.csv   Results saved after each fold

Usage
-----
python 11_cross_validation.py
"""

import gc
import json
import re
from pathlib import Path

# Import torch before scikit-learn to avoid DLL conflicts on Windows.
import torch
from torch.utils.data import DataLoader, Dataset

import lightning.pytorch as pl
import numpy as np
import pandas as pd
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from alphastep.config import (
    IMBALANCE_STRATEGY,
    LEARNING_RATE,
    MAX_EPOCHS,
    PATIENCE,
    PROJECT_ROOT,
    RANDOM_SEED,
    VALID_IMBALANCE_STRATEGIES,
    WEIGHT_DECAY,
    current_charge_group,
    ensure_directories,
)
from alphastep.model import EnsembleClassifier, build_classifier
from alphastep.paths import step11_paths
from alphastep.sequences import AA_ALPHABET, fit_sequence_encoder
from alphastep.training import make_torch_generator, set_global_seed

# =============================================================================
# Configuration
# =============================================================================

CHARGE_GROUP = current_charge_group()
INPUT_FILE = step11_paths(CHARGE_GROUP)["input"]  # default: step-06 screened dataset
SEQUENCE_COLUMN = "x"
LABEL_COLUMN = "y"                # ground truth 0=L, 1=D (never model predictions)
N_FOLDS = 5
SEED = RANDOM_SEED
INNER_VALIDATION_FRACTION = 0.20  # share of the outer training part used for early stopping
BATCH_SIZE = 512                  # reduce if GPU memory is insufficient
PREDICTION_BATCH_SIZE = 512
NUM_WORKERS = 0                   # 0 avoids copying the data to worker processes on Windows
DEVICE = "auto"                   # "auto" / "cpu" / "gpu"
SAVE_CHECKPOINTS = True           # keep the best checkpoint of each fold

METRIC_NAMES = ["accuracy", "balanced_accuracy", "precision_D", "recall_D", "f1_D", "roc_auc_D"]

# =============================================================================
# Configuration handling
# =============================================================================


def build_config(overrides=None):
    """Collect and validate the configuration; ``overrides`` is for programmatic use and tests."""
    config = {
        "input": INPUT_FILE,
        "sequence_column": SEQUENCE_COLUMN,
        "label_column": LABEL_COLUMN,
        "seed": SEED,
        "inner_validation_fraction": INNER_VALIDATION_FRACTION,
        "batch_size": BATCH_SIZE,
        "prediction_batch_size": PREDICTION_BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "device": DEVICE,
        "save_checkpoints": SAVE_CHECKPOINTS,
    }
    if overrides is not None:
        unknown = set(overrides) - set(config)
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        config.update(overrides)
    if not isinstance(config["input"], (str, Path)) or not str(config["input"]).strip():
        raise ValueError("input must be a path")
    path = Path(config["input"]).expanduser()
    config["input"] = path if path.is_absolute() else PROJECT_ROOT / path
    for name in ("sequence_column", "label_column"):
        if not isinstance(config[name], str) or not config[name].strip():
            raise ValueError(f"{name} must be a column name")
    for name in ("seed", "batch_size", "prediction_batch_size", "num_workers", "max_epochs", "patience"):
        value = config[name]
        minimum = 0 if name in ("seed", "num_workers") else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    for name in ("inner_validation_fraction", "learning_rate", "weight_decay"):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if not 0 < config["inner_validation_fraction"] < 0.5:
        raise ValueError("inner_validation_fraction must be in (0, 0.5)")
    if config["learning_rate"] <= 0 or config["weight_decay"] < 0:
        raise ValueError("learning_rate must be > 0 and weight_decay >= 0")
    if config["device"] not in ("auto", "cpu", "gpu"):
        raise ValueError("device must be auto, cpu or gpu")
    if not isinstance(config["save_checkpoints"], bool):
        raise ValueError("save_checkpoints must be boolean")
    return config


# =============================================================================
# Data and splits
# =============================================================================


def read_dataset(path, sequence_column, label_column):
    """Read and validate the labeled dataset; record the Excel row of every sample."""
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_excel(path, usecols=[sequence_column, label_column], engine="openpyxl")
    frame["input_row"] = np.arange(2, len(frame) + 2)
    frame = frame.rename(columns={sequence_column: "Sequence", label_column: "Label"})
    if frame["Sequence"].isna().any() or frame["Label"].isna().any():
        raise ValueError("Missing sequence/label: fix dataset before cross-validation.")
    frame["Sequence"] = frame["Sequence"].astype(str).str.strip().str.upper()
    if (frame["Sequence"] == "").any() or (frame["Sequence"].str.len() == 0).any():
        raise ValueError("Empty sequence in input dataset.")
    labels = pd.to_numeric(frame["Label"], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("Labels must be actual binary ground truth 0=L, 1=D (not probabilities).")
    frame["Label"] = labels.astype(int)
    illegal = sorted(set("".join(frame["Sequence"])) - (set(AA_ALPHABET) - {"*"}))
    if illegal:
        raise ValueError(f"Unsupported residue characters: {illegal}. Correct data, do not silently encode as zero.")
    contradictory = frame.groupby("Sequence")["Label"].nunique()
    if (contradictory > 1).any():
        examples = contradictory[contradictory > 1].index[:5].tolist()
        raise ValueError(f"Same sequence has conflicting labels; resolve before CV: {examples}")
    counts = frame["Label"].value_counts()
    if any(counts.get(label, 0) < 5 for label in (0, 1)):
        raise ValueError("At least five samples from each label are required.")
    if frame.groupby("Label")["Sequence"].nunique().min() < 5:
        raise ValueError("At least five unique sequences per label are required for group-safe CV.")
    return frame.reset_index(drop=True)


def make_splits(frame, seed, inner_fraction):
    """Group-safe outer 5-fold and independent inner validation split."""
    labels = frame["Label"].to_numpy()
    groups = frame["Sequence"].to_numpy()
    outer = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    splits = []
    for fold, (outer_train, test) in enumerate(outer.split(np.zeros(len(frame)), labels, groups), 1):
        inner_folds = round(1 / inner_fraction)
        inner = StratifiedGroupKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
        # Choose the inner fold that contains both classes and is closest to the requested fraction.
        candidates = []
        for fit_local, val_local in inner.split(np.zeros(len(outer_train)), labels[outer_train], groups[outer_train]):
            fit, val = outer_train[fit_local], outer_train[val_local]
            if len(np.unique(labels[fit])) == 2 and len(np.unique(labels[val])) == 2:
                candidates.append((abs(len(val) / len(outer_train) - inner_fraction), fit, val))
        if not candidates:
            raise ValueError(f"Fold {fold}: cannot make a class-complete inner validation split.")
        _, fit, val = min(candidates, key=lambda item: item[0])
        if len(np.unique(labels[test])) != 2:
            raise ValueError(f"Fold {fold}: held-out fold lacks a class; cannot report ROC-AUC.")
        ensure_disjoint(frame, fit, val, test)
        splits.append((fit, val, test))
    assert np.array_equal(np.sort(np.concatenate([test for _, _, test in splits])), np.arange(len(frame)))
    return splits


def ensure_disjoint(frame, fit, val, test):
    """Raise if any sample or sequence is shared between fit, validation, and test."""
    indices = [set(fit), set(val), set(test)]
    sequences = [set(frame.iloc[part]["Sequence"]) for part in (fit, val, test)]
    if any(indices[i] & indices[j] or sequences[i] & sequences[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Sample/sequence leakage between fit, validation and test splits.")


class SequenceDataset(Dataset):
    """Encode per item, avoiding an in-memory (N, length, 27) array per fold."""

    def __init__(self, frame, indices, encoder, max_length):
        self.sequences = frame.iloc[indices]["Sequence"].tolist()
        self.labels = frame.iloc[indices]["Label"].to_numpy(dtype=np.float32)
        self.max_length = max_length
        categories = list(encoder.categories_[0])
        self.aa_index = {aa: i for i, aa in enumerate(categories)}
        self.channels = len(categories)
        self.eye = np.eye(self.channels, dtype=np.float32)
        self.padding_index = self.aa_index["*"]

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        sequence = self.sequences[index]
        length = len(sequence)
        tokens = np.full(self.max_length, self.padding_index, dtype=np.intp)
        tokens[:length] = [self.aa_index[aa] for aa in sequence]
        mask = np.arange(self.max_length) >= length
        return {"x_onehot": torch.from_numpy(self.eye[tokens].copy()),
                "padding_mask": torch.from_numpy(mask),
                "y": torch.tensor(self.labels[index])}


# =============================================================================
# Evaluation
# =============================================================================


def metrics_for(y, probabilities):
    """Unweighted classification metrics at threshold 0.5 plus ROC-AUC."""
    predicted = (probabilities >= 0.5).astype(int)
    return {
        "n_test": int(len(y)), "n_L": int(np.sum(y == 0)), "n_D": int(np.sum(y == 1)),
        "accuracy": accuracy_score(y, predicted),
        "balanced_accuracy": balanced_accuracy_score(y, predicted),
        "precision_D": precision_score(y, predicted, zero_division=0),
        "recall_D": recall_score(y, predicted, zero_division=0),
        "f1_D": f1_score(y, predicted, zero_division=0),
        "roc_auc_D": roc_auc_score(y, probabilities),
    }


def predict(model, loader):
    """Return sigmoid(logit) for every sample of ``loader``."""
    model.eval()
    device = next(model.parameters()).device
    values = []
    with torch.inference_mode():
        for batch in loader:
            logits = model(batch["x_onehot"].to(device), padding_mask=batch["padding_mask"].to(device))
            values.append(logits.flatten().cpu().numpy())
    return 1 / (1 + np.exp(-np.clip(np.concatenate(values).astype(np.float64), -709, 709)))


# =============================================================================
# Main
# =============================================================================


def main(overrides=None):
    config = build_config(overrides)
    paths = step11_paths(CHARGE_GROUP)
    frame = read_dataset(config["input"], config["sequence_column"], config["label_column"])
    splits = make_splits(frame, config["seed"], config["inner_validation_fraction"])
    checkpoint_root = Path(paths["checkpoint_dir"])
    log_root = Path(paths["log_dir"]) / paths["log_name"]
    # Do not accidentally mix checkpoints or logs from an older run.
    for directory in (checkpoint_root, log_root):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Directory of a previous run is not empty: {directory}. Delete or move it first.")
    if config["device"] == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("DEVICE = 'gpu' but CUDA is unavailable")
    accelerator = config["device"]
    ensure_directories(checkpoint_root, log_root, paths["oof_predictions"], paths["oof_predictions_partial"])
    seed = config["seed"]
    print(f"Data: {config['input']}; n={len(frame)}; labels={frame['Label'].value_counts().to_dict()}; "
          f"unique sequences={frame['Sequence'].nunique()}; charge group tag={CHARGE_GROUP}", flush=True)
    print("Five independent models will be trained. The step-07 checkpoint is not used.", flush=True)
    all_predictions, fold_metrics = [], []
    split_rows = []
    max_length = int(frame["Sequence"].str.len().max())  # fixed input shape across folds; labels not involved
    for fold, (fit, val, test) in enumerate(splits, 1):
        set_global_seed(seed)
        # The fixed alphabet keeps the channel order independent of the residues seen in training.
        _, encoder = fit_sequence_encoder(frame.iloc[fit[:1]]["Sequence"].values, max_length)
        if IMBALANCE_STRATEGY not in VALID_IMBALANCE_STRATEGIES:
            raise ValueError(f"Unsupported IMBALANCE_STRATEGY: {IMBALANCE_STRATEGY}")
        fit_labels = frame.iloc[fit]["Label"].to_numpy()
        if IMBALANCE_STRATEGY == "undersample_l":
            rng = np.random.default_rng(seed)
            zero, one = fit[fit_labels == 0], fit[fit_labels == 1]
            if len(zero) > len(one):
                fit = np.concatenate((rng.choice(zero, size=len(one), replace=False), one))
                rng.shuffle(fit)
            print(f"Fold {fold}: undersampled fit set to {len(fit)}", flush=True)
        fit_labels = frame.iloc[fit]["Label"].to_numpy()
        for name, indices in (("fit", fit), ("validation", val), ("test", test)):
            split_rows.extend({"fold": fold, "role": name, "input_row": int(row)}
                              for row in frame.iloc[indices]["input_row"])
        pos_weight = (float(np.sum(fit_labels == 0)) / np.sum(fit_labels == 1)
                      if IMBALANCE_STRATEGY == "weighted_loss" else None)
        datasets = [SequenceDataset(frame, part, encoder, max_length) for part in (fit, val, test)]
        loaders = [DataLoader(datasets[0], batch_size=config["batch_size"], shuffle=True,
                              generator=make_torch_generator(seed),
                              num_workers=config["num_workers"], pin_memory=torch.cuda.is_available()),
                   DataLoader(datasets[1], batch_size=config["prediction_batch_size"], shuffle=False,
                              num_workers=config["num_workers"], pin_memory=torch.cuda.is_available()),
                   DataLoader(datasets[2], batch_size=config["prediction_batch_size"], shuffle=False,
                              num_workers=config["num_workers"], pin_memory=torch.cuda.is_available())]
        # Same architecture and hyperparameters as steps 04 and 07.
        model = build_classifier(len(AA_ALPHABET), max_length, pos_weight,
                                 config["learning_rate"], config["weight_decay"])
        checkpoint = ModelCheckpoint(dirpath=checkpoint_root / f"fold_{fold}", filename="best-{epoch:03d}-{val_weighted_f1:.4f}",
                                     monitor="val_weighted_f1", mode="max", save_top_k=1)
        callbacks = [checkpoint, EarlyStopping(monitor="val_weighted_f1", mode="max", patience=config["patience"])]
        trainer = pl.Trainer(max_epochs=config["max_epochs"], accelerator=accelerator, devices=1,
                             callbacks=callbacks, logger=CSVLogger(str(log_root), name=f"fold_{fold}"),
                             enable_progress_bar=False, gradient_clip_val=1.0, log_every_n_steps=1)
        print(f"Fold {fold}/{N_FOLDS}: fit={len(fit)}, early-stop validation={len(val)}, test={len(test)}, "
              f"pos_weight={pos_weight}; max_length={max_length}", flush=True)
        trainer.fit(model, loaders[0], loaders[1])
        if not checkpoint.best_model_path:
            raise RuntimeError(f"Fold {fold}: no best checkpoint saved")
        # Only load the checkpoint just written by this run. PyTorch >= 2.6 defaults to
        # weights_only=True, which rejects Lightning's numpy metadata.
        best_model = EnsembleClassifier.load_from_checkpoint(
            checkpoint.best_model_path, map_location="cpu", weights_only=False,
        )
        eval_device = torch.device("cuda:0" if config["device"] != "cpu" and torch.cuda.is_available() else "cpu")
        best_model.to(eval_device).eval()
        probabilities = predict(best_model, loaders[2])
        held_out = frame.iloc[test].copy()
        held_out.insert(0, "fold", fold)
        held_out["D_probability"] = probabilities
        held_out["predicted_label"] = (probabilities >= 0.5).astype(int)
        all_predictions.append(held_out)
        epoch_match = re.search(r"epoch=(\d+)", Path(checkpoint.best_model_path).stem)
        result = {"fold": fold, "n_fit": len(fit), "n_validation": len(val),
                  "best_epoch": int(epoch_match.group(1)) + 1 if epoch_match else None,
                  "pos_weight": pos_weight, **metrics_for(held_out["Label"].to_numpy(), probabilities)}
        fold_metrics.append(result)
        print(f"Fold {fold} results: {result}", flush=True)
        # Save after each fold so long jobs keep partial results if interrupted.
        pd.concat(all_predictions).sort_values("input_row").to_csv(paths["oof_predictions_partial"], index=False, encoding="utf-8-sig")
        pd.DataFrame(fold_metrics).to_csv(paths["fold_metrics_partial"], index=False, encoding="utf-8-sig")
        if not config["save_checkpoints"]:
            Path(checkpoint.best_model_path).unlink()
        del trainer, model, best_model, datasets, loaders
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    predictions = pd.concat(all_predictions).sort_values("input_row")
    if len(predictions) != len(frame) or predictions["input_row"].nunique() != len(frame):
        raise RuntimeError("Out-of-fold predictions do not cover each input row exactly once")
    predictions.to_csv(paths["oof_predictions"], index=False, encoding="utf-8-sig")
    pd.DataFrame(split_rows).to_csv(paths["split_manifest"], index=False, encoding="utf-8-sig")
    per_fold = pd.DataFrame(fold_metrics)
    per_fold.to_csv(paths["fold_metrics"], index=False, encoding="utf-8-sig")
    overall = pd.DataFrame([{"metric": metric, "mean": float(per_fold[metric].mean()),
                             "std": float(per_fold[metric].std(ddof=1)),
                             "oof_pooled": metrics_for(predictions["Label"].to_numpy(), predictions["D_probability"].to_numpy())[metric]}
                            for metric in METRIC_NAMES])
    overall.to_csv(paths["summary"], index=False, encoding="utf-8-sig")
    metadata = {"input": str(config["input"]), "outputs": {key: str(value) for key, value in paths.items()},
                "charge_group_tag": CHARGE_GROUP, "folds": N_FOLDS,
                "note": "CV of retraining on already-screened dataset; upstream screening not nested in CV.",
                "imbalance_strategy": IMBALANCE_STRATEGY,
                "config": {key: str(value) if isinstance(value, Path) else value for key, value in config.items()}}
    Path(paths["metadata"]).write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Completed {N_FOLDS} folds. Summary: {paths['summary']}\n{overall.to_string(index=False)}", flush=True)


if __name__ == "__main__":
    main()
