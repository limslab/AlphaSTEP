"""Helpers for the AlphaPeptDeep baseline models (steps 05 and 06).

AlphaPeptDeep (package ``peptdeep``) provides AlphaRTModel and AlphaCCSModel.
Here they are trained from scratch on exactly the same charge-specific splits
as the main model, so that both models can be compared on the same test set.
"""

import importlib

import numpy as np
import pandas as pd
import torch

from .columns import find_column_in_order, normalize_column_key
from .sequences import INVALID_SEQUENCES

# AlphaPeptDeep expects "gpu" or "cpu".
DEVICE = "gpu" if torch.cuda.is_available() else "cpu"

# Extensions of the files written by ModelInterface.save() next to the model file.
SIDECAR_SUFFIXES = ("", ".txt", ".model.py", ".model_const.yaml", ".param.yaml")


def load_model_class(spec):
    """Import and return AlphaRTModel or AlphaCCSModel."""
    try:
        module = importlib.import_module(spec.peptdeep_module)
        return getattr(module, spec.peptdeep_class)
    except (ImportError, AttributeError) as exc:
        raise ImportError(
            f"Cannot import {spec.peptdeep_class} from {spec.peptdeep_module}. "
            "Install AlphaPeptDeep (pip install peptdeep) in the active Python environment."
        ) from exc


def create_model(spec):
    """Create a new, randomly initialized AlphaPeptDeep model for ``spec``."""
    model = load_model_class(spec)(device=DEVICE)
    model.min_pred_value = spec.peptdeep_min_pred_value
    return model


def sidecar_files(model_file):
    """All files written by ModelInterface.save(model_file)."""
    return [f"{model_file}{suffix}" for suffix in SIDECAR_SUFFIXES]


def validate_target(spec, preprocessing):
    """Check that the step-02 preprocessing belongs to the target of ``spec``."""
    target_name = str(preprocessing.get("target_name", spec.target_name))
    if normalize_column_key(target_name) not in spec.target_name_keys:
        raise ValueError(
            f"The preprocessing target is {target_name!r}, not {spec.display_name}. "
            f"Rerun steps 01 and 02 of the {spec.directory} pipeline."
        )
    return target_name


def prepare_dataframe(df, source_name, expected_charge, spec):
    """Convert one charge-specific split table into the input format of AlphaPeptDeep.

    Output columns: _input_order, sequence, charge, <target>, mods, mod_sites, nAA.
    Peptides are unmodified unless the table has "mods" and "mod_sites" columns.
    """
    df = df.copy()
    value_column = spec.peptdeep_value_column
    sequence_col = find_column_in_order(df, ("sequence",), "sequence", source_name)
    charge_col = find_column_in_order(df, ("charge",), "charge", source_name)
    target_col = find_column_in_order(df, spec.peptdeep_column_aliases, spec.display_name, source_name)

    prepared = pd.DataFrame(
        {
            "_input_order": np.arange(len(df), dtype=np.int64),
            "sequence": df[sequence_col].astype(str).str.strip().str.upper(),
            "charge": pd.to_numeric(df[charge_col], errors="coerce"),
            value_column: pd.to_numeric(df[target_col], errors="coerce"),
        }
    )
    prepared[["charge", value_column]] = prepared[["charge", value_column]].replace(
        [np.inf, -np.inf], np.nan
    )

    normalized_columns = {normalize_column_key(column): column for column in df.columns}
    mods_col = normalized_columns.get(normalize_column_key("mods"))
    mod_sites_col = normalized_columns.get(normalize_column_key("mod_sites"))
    prepared["mods"] = df[mods_col].fillna("").astype(str) if mods_col is not None else ""
    prepared["mod_sites"] = (
        df[mod_sites_col].fillna("").astype(str) if mod_sites_col is not None else ""
    )

    rows_before = len(prepared)
    prepared = prepared.dropna(subset=["sequence", "charge", value_column]).copy()
    prepared = prepared[~prepared["sequence"].isin(INVALID_SEQUENCES)].copy()

    invalid_charge = (prepared["charge"] % 1 != 0) | (prepared["charge"] <= 0)
    if invalid_charge.any():
        bad_values = sorted(prepared.loc[invalid_charge, "charge"].astype(str).unique().tolist())
        raise ValueError(f"{source_name} contains invalid charge values: {bad_values}")
    prepared["charge"] = prepared["charge"].astype(int)

    expected_charge = int(expected_charge)
    observed_charges = sorted(prepared["charge"].unique().tolist())
    if observed_charges != [expected_charge]:
        raise ValueError(
            f"{source_name} does not match the selected charge group. "
            f"Expected only Charge={expected_charge}, observed {observed_charges}. "
            "Rerun step 02 to regenerate the charge-specific splits."
        )

    if spec.require_positive_target and (prepared[value_column] <= 0).any():
        invalid_count = int((prepared[value_column] <= 0).sum())
        raise ValueError(
            f"{source_name} contains {invalid_count} non-positive {spec.display_name} values. "
            f"{spec.display_name} must be greater than zero."
        )

    prepared["mods"] = prepared["mods"].fillna("").astype(str)
    prepared["mod_sites"] = prepared["mod_sites"].fillna("").astype(str)
    prepared["nAA"] = prepared["sequence"].str.len().astype(int)
    prepared = prepared.reset_index(drop=True)

    removed = rows_before - len(prepared)
    if removed:
        print(f"Removed invalid rows from {source_name}: {removed}", flush=True)
    return prepared


def predict(model, df, spec, batch_size):
    """Predict ``df`` and return the result in the original row order."""
    pred_df = model.predict(df.copy(), batch_size=batch_size)
    required = {"sequence", "charge", spec.peptdeep_value_column, spec.peptdeep_prediction_column}
    missing = required - set(pred_df.columns)
    if missing:
        raise RuntimeError(
            f"{spec.peptdeep_class} prediction did not return the expected columns: "
            + ", ".join(sorted(missing))
        )
    if "_input_order" in pred_df.columns:
        pred_df = pred_df.sort_values("_input_order").reset_index(drop=True)
    return pred_df


def calculate_metrics(true_values, predicted_values):
    """MAE, RMSE, Pearson R, R2, and mean relative error (fraction and percent)."""
    true_values = np.asarray(true_values, dtype=float)
    predicted_values = np.asarray(predicted_values, dtype=float)

    errors = predicted_values - true_values
    abs_errors = np.abs(errors)
    squared_errors = errors**2
    relative_errors = abs_errors / np.clip(np.abs(true_values), 1e-6, None)

    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(squared_errors)))
    mre = float(np.mean(relative_errors))

    if len(true_values) > 1 and np.std(true_values) > 0 and np.std(predicted_values) > 0:
        corr = float(np.corrcoef(true_values, predicted_values)[0, 1])
    else:
        corr = np.nan

    ss_res = float(np.sum(squared_errors))
    ss_tot = float(np.sum((true_values - np.mean(true_values)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return {
        "mae": mae,
        "rmse": rmse,
        "r": None if np.isnan(corr) else corr,
        "r2": None if np.isnan(r2) else float(r2),
        "mre": mre,
        "mre_percent": mre * 100.0,
    }


def prediction_table(pred_df, target_name, spec):
    """Per-peptide test table: sequence, charge, true value, prediction, and errors."""
    output_df = pd.DataFrame(
        {
            "Dataset": "test_split",
            "Sequence": pred_df["sequence"].values,
            "Charge": pred_df["charge"].values,
            target_name: pred_df[spec.peptdeep_value_column].values,
            "Prediction": pred_df[spec.peptdeep_prediction_column].values,
        }
    )
    if "mods" in pred_df.columns:
        output_df.insert(3, "Mods", pred_df["mods"].values)
    if "mod_sites" in pred_df.columns:
        insert_at = 4 if "Mods" in output_df.columns else 3
        output_df.insert(insert_at, "ModSites", pred_df["mod_sites"].values)

    output_df["Residual"] = output_df["Prediction"] - output_df[target_name]
    output_df["AbsError"] = np.abs(output_df["Residual"])
    output_df["SquaredError"] = output_df["Residual"] ** 2
    output_df["RE"] = output_df["AbsError"] / np.clip(np.abs(output_df[target_name]), 1e-6, None)
    output_df["MRE_percent"] = output_df["RE"] * 100.0
    return output_df


def summary_table(predictions_df, charge_group, target_name, spec):
    """One-row test summary of an AlphaPeptDeep model."""
    target_true = predictions_df[target_name].to_numpy(dtype=float)
    target_pred = predictions_df["Prediction"].to_numpy(dtype=float)

    mae = float(predictions_df["AbsError"].mean())
    rmse = float(np.sqrt(predictions_df["SquaredError"].mean()))

    if len(target_true) > 1 and np.std(target_true) > 0 and np.std(target_pred) > 0:
        corr = float(np.corrcoef(target_true, target_pred)[0, 1])
    else:
        corr = np.nan

    ss_res = float(np.sum((target_pred - target_true) ** 2))
    ss_tot = float(np.sum((target_true - np.mean(target_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return pd.DataFrame(
        [
            {
                "Dataset": "test_split",
                "Model": spec.peptdeep_class,
                "ChargeGroup": int(charge_group),
                "Target": target_name,
                "N": len(predictions_df),
                "MAE": mae,
                "RMSE": rmse,
                "R": corr,
                "R2": r2,
                "MRE": float(predictions_df["RE"].mean()),
                "MRE_percent": float(predictions_df["MRE_percent"].mean()),
                "Median_RE": float(predictions_df["RE"].median()),
                "Median_RE_percent": float(predictions_df["MRE_percent"].median()),
                "P90_RE_percent": float(predictions_df["MRE_percent"].quantile(0.90)),
            }
        ]
    )
