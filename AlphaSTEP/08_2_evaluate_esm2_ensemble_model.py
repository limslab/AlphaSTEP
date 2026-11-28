"""Step 08_2 - Evaluate the ESM2 + ensemble classifier on the screened test split.

Purpose
-------
Same evaluation as step 08, for the model of step 07_2. A peptide is predicted
as D if sigmoid(logit) >= 0.5. The summary reports the plain accuracy and the
metrics in which every D peptide counts n_L / n_D times (n from the screened
training split), exactly as in step 08.

Inputs
------
intermediate_files/06_{x,y,padding_mask}_test_charge<g>.npy    Step 06
intermediate_files/06_y_train_charge<g>.npy                     Step 06 (metric weight)
intermediate_files/06_split_test_charge<g>.xlsx                 Step 06 (test sequences)
intermediate_files/03_split_test_charge<g>.xlsx                 Step 03 (original test size)
intermediate_files/03_preprocessing_charge<g>.pkl               Step 03 (target name)
intermediate_files/07_2_esm2_features_test_charge<g>.npy        Step 07_2
intermediate_files/07_2_best_checkpoint_charge<g>.txt           Step 07_2

Outputs
-------
outputs/08_2_evaluation_summary_charge<g>.xlsx                  Accuracy, weighted accuracy, precision, recall, F1, ...
outputs/08_2_test_predictions_charge<g>.xlsx                    Per-peptide D probability and prediction

Usage
-----
python 08_2_evaluate_esm2_ensemble_model.py
"""

from pathlib import Path

import torch

import numpy as np
import pandas as pd

from alphastep.config import RANDOM_SEED, current_charge_group, ensure_directories
from alphastep.model import EnsembleClassifier, predict_in_batches, read_best_checkpoint
from alphastep.paths import ESM_ENSEMBLE_MODEL_TAG, step03_paths, step06_paths, step07_2_paths, step08_2_paths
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


def main():
    set_global_seed(RANDOM_SEED)
    charge_group = current_charge_group()
    source_paths = step03_paths(charge_group)
    data_paths = step06_paths(charge_group)
    model_paths = step07_2_paths(charge_group)
    paths = step08_2_paths(charge_group)
    ensure_directories(paths["summary"])

    required_inputs = [
        data_paths["x_test"],
        data_paths["y_test"],
        data_paths["mask_test"],
        data_paths["split_test"],
        data_paths["y_train"],
        source_paths["split_test"],
        source_paths["preprocessing"],
        model_paths["esm_test"],
        model_paths["best_checkpoint"],
    ]
    missing_inputs = [str(path) for path in required_inputs if not Path(path).exists()]
    if missing_inputs:
        raise FileNotFoundError(
            "Missing inputs. Run 07_2_train_esm2_ensemble_model.py first:\n" + "\n".join(missing_inputs)
        )

    best_model_path = read_best_checkpoint(model_paths["checkpoint_dir"], model_paths["best_checkpoint"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using checkpoint: {best_model_path}", flush=True)
    print(f"Using device: {device}", flush=True)

    model = EnsembleClassifier.load_from_checkpoint(best_model_path, map_location=device)
    model.to(device)
    model.eval()

    x_test = np.load(data_paths["x_test"], mmap_mode="r")
    y_test = np.load(data_paths["y_test"]).astype(int)
    mask_test = np.load(data_paths["mask_test"], mmap_mode="r")
    esm_test = np.load(model_paths["esm_test"], mmap_mode="r")
    if not (len(x_test) == len(y_test) == len(mask_test) == len(esm_test)):
        raise ValueError("Test arrays have different numbers of rows.")
    if esm_test.shape[1] != x_test.shape[1] or esm_test.shape[2] != model.hparams.esm_feature_size:
        raise ValueError(
            f"ESM2 test features {esm_test.shape} do not match the one-hot data {x_test.shape} "
            f"or the model (esm_feature_size={model.hparams.esm_feature_size})."
        )
    if len(y_test) == 0:
        raise ValueError("The screened test split is empty; nothing can be evaluated.")
    print(f"Screened test rows: {len(y_test)}", flush=True)

    logits = predict_in_batches(
        model,
        x_test,
        padding_mask=mask_test,
        batch_size=BATCH_SIZE,
        progress=progress_factory("predict screened test (ESM2 + ensemble)"),
        x_esm=esm_test,
    )
    predictions_df = prediction_table(y_test, logits)
    predictions_df.insert(0, "Dataset", DATASET_NAME)

    test_info = pd.read_excel(data_paths["split_test"])
    if len(test_info) != len(predictions_df):
        raise ValueError(
            f"Screened test sequence count and prediction count do not match: {len(test_info)} vs {len(predictions_df)}."
        )
    if not np.array_equal(test_info["Label"].to_numpy(dtype=int), predictions_df["TrueLabel"].values):
        raise ValueError("Screened split labels do not match the screened test labels.")
    predictions_df.insert(1, "Sequence", test_info["Sequence"].values)
    predictions_df.insert(2, "Charge", test_info["Charge"].values)

    target_name = load_preprocessing(source_paths["preprocessing"]).get("target_name", "PeptideType")
    original_test_rows = len(pd.read_excel(source_paths["split_test"]))
    pos_weight = compute_metric_pos_weight(np.load(data_paths["y_train"]))
    summary_df = pd.DataFrame(
        [
            {
                "Dataset": DATASET_NAME,
                "Model": ESM_ENSEMBLE_MODEL_TAG,
                "ChargeGroup": charge_group,
                "Target": target_name,
                "N": len(predictions_df),
                "OriginalTestN": original_test_rows,
                "ScreeningCoverage": len(predictions_df) / max(original_test_rows, 1),
                "Accuracy": float(predictions_df["Correct"].mean()),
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

    print("ESM2 + ensemble screened test summary:", flush=True)
    print(summary_df.to_string(index=False), flush=True)
    print(f"Saved summary to {paths['summary']}", flush=True)
    print(f"Saved predictions to {paths['predictions']}", flush=True)


if __name__ == "__main__":
    main()
