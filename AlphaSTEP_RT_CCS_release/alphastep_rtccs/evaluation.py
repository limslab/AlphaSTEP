"""Regression metrics and result tables of the evaluation steps 04 and 09."""

import numpy as np
import pandas as pd


def inverse_standardize(values, target_mean, target_std):
    """Convert standardized values back to the original target scale."""
    return values * target_std + target_mean


def prediction_table(y_true, predictions, target_name):
    """Per-sample table with true value, prediction, and absolute/squared/relative errors."""
    df = pd.DataFrame(
        {
            "SampleIndex": np.arange(len(y_true)),
            target_name: y_true,
            "Prediction": predictions,
        }
    )
    df["AbsError"] = np.abs(df["Prediction"] - df[target_name])
    df["SquaredError"] = (df["Prediction"] - df[target_name]) ** 2
    df["RE"] = df["AbsError"] / np.clip(np.abs(df[target_name]), 1e-6, None)
    df["MRE_percent"] = df["RE"] * 100
    return df


def regression_summary(predictions_df, charge_group, target_name, model_tag):
    """One-row summary: N, MAE, RMSE, Pearson R, R2, and mean relative error (MRE)."""
    target_true = predictions_df[target_name].values
    target_pred = predictions_df["Prediction"].values

    mae = predictions_df["AbsError"].mean()
    rmse = np.sqrt(predictions_df["SquaredError"].mean())

    if len(target_true) > 1 and np.std(target_true) > 0 and np.std(target_pred) > 0:
        r = np.corrcoef(target_true, target_pred)[0, 1]
    else:
        r = np.nan

    ss_res = np.sum((target_pred - target_true) ** 2)
    ss_tot = np.sum((target_true - np.mean(target_true)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return pd.DataFrame(
        [
            {
                "Dataset": "test_split",
                "Model": model_tag,
                "ChargeGroup": int(charge_group),
                "Target": target_name,
                "N": len(predictions_df),
                "MAE": mae,
                "RMSE": rmse,
                "R": r,
                "R2": r2,
                "MRE": predictions_df["RE"].mean(),
                "MRE_percent": predictions_df["MRE_percent"].mean(),
            }
        ]
    )
