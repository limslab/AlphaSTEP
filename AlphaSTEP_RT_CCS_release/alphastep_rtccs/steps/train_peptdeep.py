"""Step 05 - Train an AlphaPeptDeep baseline model from scratch for each charge state."""

import json
import os

import numpy as np
import pandas as pd

from .. import peptdeep
from ..config import ensure_directories, normalize_charge_groups, require_file
from ..paths import step02_paths, step05_paths
from ..sequences import load_preprocessing
from ..targets import get_target
from ..training import free_gpu_memory, set_global_seed


def read_split(path, charge_group, spec):
    return peptdeep.prepare_dataframe(
        pd.read_excel(path, engine="openpyxl"), str(path), expected_charge=charge_group, spec=spec
    )


def train_one_charge(spec, charge_group, settings):
    set_global_seed(settings["random_seed"])

    data_paths = step02_paths(spec, charge_group)
    paths = step05_paths(spec, charge_group)
    use_val = settings["use_val_split_for_training"]
    for key in ("preprocessing", "split_train", "split_test") + (("split_val",) if use_val else ()):
        require_file(data_paths[key], "Run steps 01 and 02 first.")
    ensure_directories(paths["model_file"], paths["internal_test"])
    target_name = peptdeep.validate_target(spec, load_preprocessing(data_paths["preprocessing"]))

    model_file = str(paths["model_file"])
    if settings["forbid_overwrite_old_model"]:
        existing = [f for f in peptdeep.sidecar_files(model_file) if os.path.exists(f)]
        if existing:
            raise FileExistsError(
                "Model files of an earlier run exist. Delete or move them before retraining "
                "(or set FORBID_OVERWRITE_OLD_MODEL = False):\n" + "\n".join(existing)
            )

    train_df = read_split(data_paths["split_train"], charge_group, spec)
    if use_val:
        val_df = read_split(data_paths["split_val"], charge_group, spec)
        train_df = pd.concat([train_df, val_df], ignore_index=True)
    test_df = read_split(data_paths["split_test"], charge_group, spec)
    if len(train_df) < 5:
        raise ValueError(f"Training data is too small: {len(train_df)} rows.")
    if test_df.empty:
        raise ValueError("The test split is empty after data cleaning.")

    print("AlphaPeptDeep training configuration:", flush=True)
    print(f"  model: {spec.peptdeep_class} (trained from scratch, no pretrained weights)", flush=True)
    print(f"  device: {peptdeep.DEVICE}", flush=True)
    print(f"  target: {target_name}", flush=True)
    print(f"  charge group: {charge_group}", flush=True)
    print(f"  training source: {data_paths['split_train']}", flush=True)
    if use_val:
        print(f"  additional training source: {data_paths['split_val']}", flush=True)
    print(f"  test source: {data_paths['split_test']}", flush=True)
    print(f"  training rows: {len(train_df)}", flush=True)
    print(f"  test rows: {len(test_df)}", flush=True)
    print(f"  epochs: {settings['epochs']}", flush=True)
    print(f"  batch size: {settings['batch_size']}", flush=True)
    print(f"  learning rate: {settings['learning_rate']}", flush=True)

    # A new model is created and NOT loaded from pretrained weights.
    model = peptdeep.create_model(spec)
    model.train(
        train_df,
        epoch=settings["epochs"],
        batch_size=settings["batch_size"],
        lr=settings["learning_rate"],
        verbose=True,
    )

    value_col, pred_col = spec.peptdeep_value_column, spec.peptdeep_prediction_column
    test_pred_df = peptdeep.predict(model, test_df, spec, settings["batch_size"])
    test_pred_df["abs_error"] = np.abs(test_pred_df[pred_col] - test_pred_df[value_col])
    test_pred_df["squared_error"] = (test_pred_df[pred_col] - test_pred_df[value_col]) ** 2
    test_pred_df["relative_error"] = test_pred_df["abs_error"] / np.clip(
        np.abs(test_pred_df[value_col]), 1e-6, None
    )
    test_pred_df["mre_percent"] = test_pred_df["relative_error"] * 100.0
    metrics = peptdeep.calculate_metrics(test_pred_df[value_col], test_pred_df[pred_col])

    model.save(model_file)
    test_pred_df.to_excel(paths["internal_test"], index=False)

    root = spec.root
    training_info = {
        "mode": "from_scratch",
        "model_class": spec.peptdeep_class,
        "used_pretrained_model": False,
        "charge_group": int(charge_group),
        "target_name": target_name,
        "target_column_to_train": value_col,
        "target_column_to_predict": pred_col,
        "split_train_file": data_paths["split_train"].relative_to(root).as_posix(),
        "split_val_file": data_paths["split_val"].relative_to(root).as_posix() if use_val else None,
        "split_test_file": data_paths["split_test"].relative_to(root).as_posix(),
        "used_val_split_for_training": use_val,
        "model_file": paths["model_file"].relative_to(root).as_posix(),
        "internal_test_file": paths["internal_test"].relative_to(root).as_posix(),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "epoch": settings["epochs"],
        "batch_size": settings["batch_size"],
        "lr": settings["learning_rate"],
        "random_seed": settings["random_seed"],
        "test_mae": metrics["mae"],
        "test_rmse": metrics["rmse"],
        "test_r": metrics["r"],
        "test_r2": metrics["r2"],
        "test_mre": metrics["mre"],
        "test_mre_percent": metrics["mre_percent"],
    }
    with open(paths["training_info"], "w", encoding="utf-8") as handle:
        json.dump(training_info, handle, indent=2)

    print("AlphaPeptDeep training finished", flush=True)
    print(f"  MAE: {metrics['mae']:.6f}", flush=True)
    print(f"  RMSE: {metrics['rmse']:.6f}", flush=True)
    print("  R: " + ("nan" if metrics["r"] is None else f"{metrics['r']:.6f}"), flush=True)
    print("  R2: " + ("nan" if metrics["r2"] is None else f"{metrics['r2']:.6f}"), flush=True)
    print(f"  MRE: {metrics['mre']:.6f} ({metrics['mre_percent']:.4f}%)", flush=True)
    print(f"Model file: {model_file}", flush=True)
    print(f"Internal test result: {paths['internal_test']}", flush=True)
    print(f"Training info: {paths['training_info']}", flush=True)

    del model
    free_gpu_memory()


def run(target, charge_groups, **settings):
    """Train one AlphaPeptDeep model per charge group.

    ``settings``: random_seed, epochs, batch_size, learning_rate,
    use_val_split_for_training, forbid_overwrite_old_model.
    """
    spec = get_target(target)
    charge_groups = normalize_charge_groups(charge_groups)
    # Import AlphaPeptDeep before the random seed is set (as at module import).
    peptdeep.load_model_class(spec)
    for charge_group in charge_groups:
        print(f"\n=== Training {spec.peptdeep_class} for charge {charge_group}+ ===", flush=True)
        train_one_charge(spec, charge_group, settings)
    print(f"\nAll {spec.peptdeep_class} models finished.", flush=True)
