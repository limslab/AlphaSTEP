"""Seeding, training callbacks, class weights, and evaluation metrics."""

import os
import random
import sys

# Import torch before scikit-learn to avoid DLL conflicts on Windows.
import torch

import lightning.pytorch as pl
import numpy as np
import pandas as pd
from tqdm import tqdm

# Metrics printed by PrintMetricsCallback after every validation run.
EPOCH_METRIC_NAMES = (
    "train_epoch_loss",
    "train_epoch_weighted_accuracy",
    "train_epoch_weighted_precision",
    "train_epoch_weighted_recall",
    "train_epoch_weighted_f1",
    "val_loss",
    "val_weighted_accuracy",
    "val_weighted_precision",
    "val_weighted_recall",
    "val_weighted_f1",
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
# Class weights
# =============================================================================


def compute_pos_weight(labels):
    """Return n_L / n_D for the BCE loss; raise if a class is missing."""
    labels = np.asarray(labels)
    l_count = int(np.sum(labels == 0))
    d_count = int(np.sum(labels == 1))
    if l_count == 0 or d_count == 0:
        raise ValueError("Training labels must contain both L(0) and D(1) peptides.")
    return l_count / d_count


def compute_metric_pos_weight(labels):
    """Return n_L / n_D used to weight evaluation metrics; 1.0 if a class is missing."""
    labels = np.asarray(labels).astype(int)
    l_count = int(np.sum(labels == 0))
    d_count = int(np.sum(labels == 1))
    if l_count == 0 or d_count == 0:
        return 1.0
    return l_count / d_count


# =============================================================================
# Evaluation
# =============================================================================


def prediction_table(y_true, logits):
    """Build a per-sample table of true labels, D probabilities, and predicted labels."""
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    predictions = (probabilities >= 0.5).astype(int)

    df = pd.DataFrame(
        {
            "SampleIndex": np.arange(len(y_true)),
            "TrueLabel": y_true,
            "TrueType": np.where(y_true == 0, "L", "D"),
            "DProbability": probabilities,
            "PredictedLabel": predictions,
            "PredictedType": np.where(predictions == 0, "L", "D"),
        }
    )
    df["Correct"] = df["TrueLabel"] == df["PredictedLabel"]
    return df


def weighted_binary_metrics(y_true, y_pred, pos_weight):
    """Confusion-matrix metrics in which every D sample counts ``pos_weight`` times."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    weights = np.where(y_true == 1, float(pos_weight), 1.0)
    tp = float(np.sum(weights * ((y_true == 1) & (y_pred == 1))))
    tn = float(np.sum(weights * ((y_true == 0) & (y_pred == 0))))
    fp = float(np.sum(weights * ((y_true == 0) & (y_pred == 1))))
    fn = float(np.sum(weights * ((y_true == 1) & (y_pred == 0))))
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1.0)
    precision = tp / max(tp + fp, 1.0)
    recall = tp / max(tp + fn, 1.0)
    specificity = tn / max(tn + fp, 1.0)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "WeightedAccuracy": accuracy,
        "WeightedPrecision_D": precision,
        "WeightedRecall_D": recall,
        "WeightedSpecificity_L": specificity,
        "WeightedF1_D": f1,
        "WeightedTP": tp,
        "WeightedTN": tn,
        "WeightedFP": fp,
        "WeightedFN": fn,
    }
