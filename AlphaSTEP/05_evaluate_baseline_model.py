"""Step 05 - Evaluate the baseline classifier on the held-out test split.

Purpose
-------
Predict the test split of step 03 with the best checkpoint of step 04.
A peptide is predicted as D if sigmoid(logit) >= 0.5. Metrics are weighted
so that every D peptide counts n_L / n_D times (n from the training split),
which balances the two classes.

Inputs
------
intermediate_files/03_{x,y,padding_mask}_test_charge<g>.npy    Step 03
intermediate_files/03_y_train_charge<g>.npy                     Step 03 (metric weight)
intermediate_files/03_split_test_charge<g>.xlsx                 Step 03 (test sequences)
intermediate_files/03_preprocessing_charge<g>.pkl               Step 03
intermediate_files/04_best_checkpoint_charge<g>.txt             Step 04

Outputs
-------
outputs/05_evaluation_summary_charge<g>.xlsx                    Weighted accuracy, precision, recall, F1, ...
outputs/05_test_predictions_charge<g>.xlsx                      Per-peptide D probability and prediction

Usage
-----
python 05_evaluate_baseline_model.py
"""

from pathlib import Path

import torch

import numpy as np
import pandas as pd

from alphastep.config import RANDOM_SEED, current_charge_group, ensure_directories
from alphastep.model import EnsembleClassifier, predict_in_batches, read_best_checkpoint
from alphastep.paths import step03_paths, step04_paths, step05_paths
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
DATASET_NAME = "test_split"

# =============================================================================
# Functions
# =============================================================================


def evaluate_test_split(model, x_test_path, y_test_path, mask_test_path):
    """Predict the encoded test split and return the per-sample prediction table."""
    print(f"Reading test arrays from {x_test_path}, {y_test_path}, and {mask_test_path}", flush=True)

    x_test = np.load(x_test_path)
    y_test = np.load(y_test_path).astype(int)
    mask_test = np.load(mask_test_path)
    print(f"Test rows: {len(y_test)}", flush=True)

    logits = predict_in_batches(
        model,
        x_test,
        padding_mask=mask_test,
        batch_size=BATCH_SIZE,
        progress=progress_factory("predict test npy"),
    )
    return prediction_table(y_test, logits)


def main():
    set_global_seed(RANDOM_SEED)
    charge_group = current_charge_group()
    data_paths = step03_paths(charge_group)
    model_paths = step04_paths(charge_group)
    paths = step05_paths(charge_group)
    ensure_directories(paths["summary"])

    best_model_path = read_best_checkpoint(model_paths["checkpoint_dir"], model_paths["best_checkpoint"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"Charge group: {charge_group}", flush=True)
    print(f"Using checkpoint: {best_model_path}", flush=True)
    print(f"Using device: {device}", flush=True)

    model = EnsembleClassifier.load_from_checkpoint(best_model_path, map_location=device)
    model.to(device)
    model.eval()

    preprocessing = load_preprocessing(data_paths["preprocessing"])
    target_name = preprocessing.get("target_name", "PeptideType")

    predictions_df = evaluate_test_split(
        model,
        data_paths["x_test"],
        data_paths["y_test"],
        data_paths["mask_test"],
    )
    predictions_df.insert(0, "Dataset", DATASET_NAME)

    split_test_file = Path(data_paths["split_test"])
    if not split_test_file.exists():
        raise FileNotFoundError(
            f"Cannot find {split_test_file}\n"
            "Run 03_preprocess_dataset.py first so the test sequences are saved."
        )
    test_info = pd.read_excel(split_test_file)
    if len(test_info) != len(predictions_df):
        raise ValueError(
            f"Test sequence count and prediction count do not match: "
            f"{len(test_info)} vs {len(predictions_df)}. "
            "Make sure the split table and .npy files come from the same preprocessing run."
        )
    predictions_df.insert(1, "Sequence", test_info["Sequence"].values)
    predictions_df.insert(2, "Charge", test_info["Charge"].values)

    pos_weight = compute_metric_pos_weight(np.load(data_paths["y_train"]))
    summary_df = pd.DataFrame(
        [
            {
                "Dataset": DATASET_NAME,
                "ChargeGroup": charge_group,
                "Target": target_name,
                "N": len(predictions_df),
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

    print(f"{target_name} classification summary:", flush=True)
    print(summary_df.to_string(index=False), flush=True)
    print(f"Saved summary to {paths['summary']}", flush=True)
    print(f"Saved predictions to {paths['predictions']}", flush=True)


if __name__ == "__main__":
    main()
