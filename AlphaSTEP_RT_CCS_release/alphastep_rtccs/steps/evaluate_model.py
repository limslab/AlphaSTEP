"""Steps 04 and 09 - Evaluate the main model (step 09: with ESM2 features) on the test split."""

import numpy as np
import pandas as pd
import torch

from ..config import ensure_directories, normalize_charge_groups, require_file
from ..esm import check_features_current
from ..evaluation import inverse_standardize, prediction_table, regression_summary
from ..model import load_regressor, predict_in_batches
from ..paths import (
    ESM_MODEL_TAG,
    MAIN_MODEL_TAG,
    step02_paths,
    step03_paths,
    step04_paths,
    step07_paths,
    step08_paths,
    step09_paths,
)
from ..sequences import load_preprocessing
from ..targets import get_target
from ..training import free_gpu_memory, progress_factory, read_best_checkpoint, set_global_seed


def evaluate_one_charge(spec, charge_group, use_esm, batch_size):
    data_paths = step02_paths(spec, charge_group)
    if use_esm:
        train_paths, out_paths, model_tag, train_step = (
            step08_paths(spec, charge_group), step09_paths(spec, charge_group), ESM_MODEL_TAG, "08")
    else:
        train_paths, out_paths, model_tag, train_step = (
            step03_paths(spec, charge_group), step04_paths(spec, charge_group), MAIN_MODEL_TAG, "03")
    for key in ("preprocessing", "x_test", "y_test", "mask_test", "split_test"):
        require_file(data_paths[key], "Run step 02 first, with this charge state in CHARGE_GROUPS (or remove it from CHARGE_GROUPS here).")
    ensure_directories(out_paths["summary"])

    checkpoint = read_best_checkpoint(
        train_paths["best_checkpoint"], train_paths["checkpoint_dir"], spec.root, f"Run step {train_step} first."
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Charge group: {charge_group}", flush=True)
    print(f"Using checkpoint: {checkpoint}", flush=True)
    print(f"Using device: {device}", flush=True)
    model = load_regressor(checkpoint, device)

    preprocessing = load_preprocessing(data_paths["preprocessing"])
    target_name = preprocessing.get("target_name", spec.target_name)
    target_mean, target_std = preprocessing["target_mean"], preprocessing["target_std"]

    x_test = np.load(data_paths["x_test"])
    y_test = inverse_standardize(np.load(data_paths["y_test"]), target_mean, target_std)
    mask_test = np.load(data_paths["mask_test"])
    x_test_esm = None
    if use_esm:
        esm_file = step07_paths(spec, charge_group)["esm_test"]
        check_features_current([esm_file], [data_paths["split_test"]])
        x_test_esm = np.load(esm_file)
        if x_test_esm.shape[:2] != x_test.shape[:2]:
            raise ValueError(
                f"ESM2 test features {x_test_esm.shape} do not match the one-hot test array {x_test.shape}. "
                "Run step 07 again."
            )
    print(f"Test rows: {len(y_test)}", flush=True)

    predictions_standard = predict_in_batches(
        model,
        x_test,
        x_esm=x_test_esm,
        padding_mask=mask_test,
        batch_size=batch_size,
        progress=progress_factory("predict test split"),
    )
    predictions = inverse_standardize(predictions_standard, target_mean, target_std)
    predictions_df = prediction_table(y_test, predictions, target_name)
    predictions_df.insert(0, "Dataset", "test_split")
    predictions_df.insert(1, "Model", model_tag)

    test_info = pd.read_excel(data_paths["split_test"])
    if len(test_info) != len(predictions_df):
        raise ValueError(
            f"Test sequence count and prediction count do not match: "
            f"{len(test_info)} vs {len(predictions_df)}. "
            "The split table and the .npy files must come from the same run of step 02."
        )
    predictions_df.insert(2, "Sequence", test_info["Sequence"].values)
    predictions_df.insert(3, "Charge", test_info["Charge"].values)

    summary_df = regression_summary(predictions_df, charge_group, target_name, model_tag)
    summary_df.to_excel(out_paths["summary"], index=False)
    predictions_df.to_excel(out_paths["predictions"], index=False)

    print(f"{target_name} summary:", flush=True)
    print(summary_df.to_string(index=False), flush=True)
    print(f"Saved {out_paths['summary']}", flush=True)
    print(f"Saved {out_paths['predictions']}", flush=True)

    del model
    free_gpu_memory()
    return summary_df, predictions_df


def run(target, charge_groups, use_esm=False, batch_size=2048):
    set_global_seed(0)
    spec = get_target(target)
    charge_groups = normalize_charge_groups(charge_groups)
    kind = "ESM2-augmented" if use_esm else "main"
    summaries, predictions = [], []
    for charge_group in charge_groups:
        print(f"\n=== Evaluating the {kind} {spec.display_name} model for charge {charge_group}+ ===", flush=True)
        summary_df, predictions_df = evaluate_one_charge(spec, charge_group, use_esm, batch_size)
        summaries.append(summary_df)
        predictions.append(predictions_df)

    combined = step09_paths(spec) if use_esm else step04_paths(spec)
    combined_summary = pd.concat(summaries, ignore_index=True)
    pd.concat(predictions, ignore_index=True).to_excel(combined["predictions"], index=False)
    combined_summary.to_excel(combined["summary"], index=False)

    print("\nTest-split summary (one row per charge state):", flush=True)
    print(combined_summary.to_string(index=False), flush=True)
    print(f"Saved {combined['summary']}", flush=True)
    print(f"Saved {combined['predictions']}", flush=True)
