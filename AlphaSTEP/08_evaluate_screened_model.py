"""Step 08 - Evaluate the final classifier on the screened test split.

Purpose
-------
Predict the screened test split of step 06 with the best checkpoint of
step 07. A peptide is predicted as D if sigmoid(logit) >= 0.5. Metrics are
weighted so that every D peptide counts n_L / n_D times (n from the screened
training split). The summary also reports how much of the original test
split survived screening (ScreeningCoverage).

Inputs
------
intermediate_files/06_{x,y,padding_mask}_test_charge<g>.npy    Step 06
intermediate_files/06_y_train_charge<g>.npy                     Step 06 (metric weight)
intermediate_files/06_split_test_charge<g>.xlsx                 Step 06 (test sequences)
intermediate_files/03_split_test_charge<g>.xlsx                 Step 03 (original test size)
intermediate_files/07_preprocessing_charge<g>.pkl               Step 07
intermediate_files/07_best_checkpoint_charge<g>.txt             Step 07

Outputs
-------
outputs/08_evaluation_summary_charge<g>.xlsx                    Weighted accuracy, precision, recall, F1, ...
outputs/08_test_predictions_charge<g>.xlsx                      Per-peptide D probability and prediction

Usage
-----
python 08_evaluate_screened_model.py
"""

from pathlib import Path

import torch

import numpy as np
import pandas as pd

from alphastep.config import RANDOM_SEED, current_charge_group, ensure_directories
from alphastep.model import EnsembleClassifier, predict_in_batches, read_best_checkpoint
from alphastep.paths import step03_paths, step06_paths, step07_paths, step08_paths
from alphastep.sequences import load_preprocessing
from alphastep.training import (
    compute_metric_pos_weight,
    prediction_table,
    progress_factory,
    set_global_seed,
    weighted_binary_metrics,
)

# =============================================================================
# Configuration
# =============================================================================

BATCH_SIZE = 4096
DATASET_NAME = "screened_test_split"

# =============================================================================
# Functions
# =============================================================================


def evaluate_test_split(model, x_test_path, y_test_path, mask_test_path):
    """Predict the screened test split and return the per-sample prediction table."""
    print(f"Reading screened test arrays from {x_test_path}, {y_test_path}, and {mask_test_path}", flush=True)

    x_test = np.load(x_test_path, mmap_mode="r")
    y_test = np.load(y_test_path, mmap_mode="r").astype(int)
    mask_test = np.load(mask_test_path, mmap_mode="r")

    if x_test.ndim != 3:
        raise ValueError(f"Screened test x must have shape (N, length, features), got {x_test.shape}")
    if y_test.ndim != 1 or len(x_test) != len(y_test):
        raise ValueError(f"Screened test x/y row mismatch: x={x_test.shape}, y={y_test.shape}")
    if mask_test.ndim != 2 or mask_test.shape != (len(y_test), x_test.shape[1]):
        raise ValueError(
            f"Screened test padding mask must have shape {(len(y_test), x_test.shape[1])}, "
            f"got {mask_test.shape}"
        )
    if len(y_test) == 0:
        raise ValueError("Step 06 produced an empty screened test split; nothing can be evaluated.")
    print(f"Screened test rows: {len(y_test)}", flush=True)

    logits = predict_in_batches(
        model,
        x_test,
        padding_mask=mask_test,
        batch_size=BATCH_SIZE,
        progress=progress_factory("predict screened test npy"),
    )
    return prediction_table(y_test, logits)


def main():
    set_global_seed(RANDOM_SEED)
    charge_group = current_charge_group()
    original_split_test = step03_paths(charge_group)["split_test"]
    data_paths = step06_paths(charge_group)
    model_paths = step07_paths(charge_group)
    paths = step08_paths(charge_group)
    ensure_directories(paths["summary"])

    required_inputs = [
        data_paths["x_test"],
        data_paths["y_test"],
        data_paths["mask_test"],
        data_paths["split_test"],
        original_split_test,
        model_paths["preprocessing"],
        model_paths["best_checkpoint"],
    ]
    missing_inputs = [str(path) for path in required_inputs if not Path(path).exists()]
    if missing_inputs:
        raise FileNotFoundError(
            "Missing screened training outputs. Run 07_train_screened_model.py first:\n"
            + "\n".join(missing_inputs)
        )

    best_model_path = read_best_checkpoint(model_paths["checkpoint_dir"], model_paths["best_checkpoint"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"Screened charge group: {charge_group}", flush=True)
    print(f"Using screened checkpoint: {best_model_path}", flush=True)
    print(f"Using device: {device}", flush=True)

    model = EnsembleClassifier.load_from_checkpoint(best_model_path, map_location=device)
    model.to(device)
    model.eval()

    preprocessing = load_preprocessing(model_paths["preprocessing"])
    target_name = preprocessing.get("target_name", "PeptideType")

    predictions_df = evaluate_test_split(
        model,
        data_paths["x_test"],
        data_paths["y_test"],
        data_paths["mask_test"],
    )
    predictions_df.insert(0, "Dataset", DATASET_NAME)

    test_info = pd.read_excel(data_paths["split_test"])
    original_test_info = pd.read_excel(original_split_test)
    if len(test_info) != len(predictions_df):
        raise ValueError(
            "Screened test sequence count and prediction count do not match: "
            f"{len(test_info)} vs {len(predictions_df)}."
        )
    if not np.array_equal(test_info["Label"].to_numpy(dtype=int), predictions_df["TrueLabel"].values):
        raise ValueError("Screened split labels do not match the screened test labels.")
    predictions_df.insert(1, "Sequence", test_info["Sequence"].values)
    predictions_df.insert(2, "Charge", test_info["Charge"].values)

    pos_weight = compute_metric_pos_weight(np.load(data_paths["y_train"]))
    original_test_rows = len(original_test_info)
    summary_df = pd.DataFrame(
        [
            {
                "Dataset": DATASET_NAME,
                "ChargeGroup": charge_group,
                "Target": target_name,
                "N": len(predictions_df),
                "OriginalTestN": original_test_rows,
                "ScreeningCoverage": len(predictions_df) / max(original_test_rows, 1),
                "MetricPosWeight": pos_weight,
                **weighted_binary_metrics(
                    predictions_df["TrueLabel"].values,
                    predictions_df["PredictedLabel"].values,
                    pos_weight,
                ),
            }
        ]
    )

    summary_df.to_excel(paths["summary"], index=False)
    predictions_df.to_excel(paths["predictions"], index=False)

    print(f"{target_name} screened classification summary:", flush=True)
    print(summary_df.to_string(index=False), flush=True)
    print(f"Saved screened summary to {paths['summary']}", flush=True)
    print(f"Saved screened predictions to {paths['predictions']}", flush=True)


if __name__ == "__main__":
    main()
