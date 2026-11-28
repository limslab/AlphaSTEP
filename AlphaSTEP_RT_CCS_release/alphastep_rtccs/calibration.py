"""Retention-time calibration between two LC-MS runs (RT_calibration/ steps 01 and 02).

Retention times measured in two runs (or on two instruments) are not directly
comparable. Peptides identified in both runs ("shared peptides") are used to
learn a mapping RT2 -> RT1 that converts the retention times of run 2 to the
scale of the reference run 1. Three methods are fitted and compared:

1. Robust linear regression: least-squares line, refitted after removing
   outliers (modified z-score of the residuals > ``outlier_z_cutoff``).
2. PCHIP: monotonic piecewise-cubic interpolation through the median RT1 of
   RT2 bins (only inside the RT2 range covered by the anchors).
3. Neural network (MLP): predicts the normalized RT1 from the normalized RT2
   plus simple sequence features (length, mass, hydrophobicity, amino-acid
   composition, ...).

The shared peptides are split into train/validation/test sets (70/15/15).
Methods that need more data than available are skipped with a SKIPPED.txt
file instead of stopping the run ("fail-soft").
"""

import copy
from dataclasses import dataclass
from pathlib import Path

# Import torch before scikit-learn to avoid DLL conflicts on Windows.
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.interpolate import PchipInterpolator  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from .config import require_file  # noqa: E402

# Column names used throughout the calibration.
SEQ_COL = "Sequence"
RT_COL = "Retention time"
RT1_COL = "Retention time1"
RT2_COL = "Retention time2"


@dataclass
class CalibrationSettings:
    """Settings of step 02; the defaults are the published settings."""

    random_seed: int = 0
    test_size: float = 0.15
    val_size: float = 0.15
    # With fewer shared peptides, no train/validation/test split is made and
    # all peptides are evaluated together (Set = "all").
    min_n_for_train_val_test: int = 30
    best_criterion: str = "MAE_min"       # MAE_min, RMSE_min, or R2
    best_higher_is_better: bool = False    # True for R2
    charge_col: str = None                 # optional charge column used as an NN feature
    # Linear fit
    outlier_z_cutoff: float = 3.5
    # PCHIP
    bin_width: float = 5
    min_points_per_bin_for_anchor: int = 3
    min_pchip_anchors: int = 3
    min_points_per_bin_for_training: int = 5
    force_monotonic: bool = True
    # Neural network
    min_nn_total: int = 80
    min_nn_train: int = 40
    min_nn_val: int = 10
    min_nn_test: int = 10
    batch_size: int = 32
    max_epochs: int = 2000
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 120
    hidden_dim_1: int = 64
    hidden_dim_2: int = 32
    dropout: float = 0.15


# =============================================================================
# Step 01: merge the retention times of the two runs
# =============================================================================


def merge_retention_times(shared_file, rt1_file, rt2_file, output_file):
    """Add the RT of run 1 and run 2 to the list of shared peptides.

    Output columns: all columns of the shared peptide table (the shipped one has
    only Sequence), Retention time1 (run 1), Retention time2 (run 2).
    """
    for path in (shared_file, rt1_file, rt2_file):
        require_file(path, "Place the input tables in RT_calibration/data/ (see README).")
    main_df = pd.read_excel(shared_file)
    rt1_df = pd.read_excel(rt1_file)
    rt2_df = pd.read_excel(rt2_file)

    for name, df in {"shared peptide table": main_df, "RT table 1": rt1_df, "RT table 2": rt2_df}.items():
        if SEQ_COL not in df.columns:
            raise ValueError(f"The {name} has no sequence column {SEQ_COL!r}.")
    for name, df in {"RT table 1": rt1_df, "RT table 2": rt2_df}.items():
        if RT_COL not in df.columns:
            raise ValueError(f"{name} has no retention-time column {RT_COL!r}.")
    for name, df in {"shared peptide table": main_df, "RT table 1": rt1_df, "RT table 2": rt2_df}.items():
        if df[SEQ_COL].duplicated().any():
            raise ValueError(f"The {name} contains duplicated sequences; deduplicate it first.")

    rt1_df = rt1_df[[SEQ_COL, RT_COL]].rename(columns={RT_COL: RT1_COL})
    rt2_df = rt2_df[[SEQ_COL, RT_COL]].rename(columns={RT_COL: RT2_COL})
    result = main_df.merge(rt1_df, on=SEQ_COL, how="left")
    result = result.merge(rt2_df, on=SEQ_COL, how="left")

    missing_rt1 = result[result[RT1_COL].isna()][SEQ_COL].tolist()
    missing_rt2 = result[result[RT2_COL].isna()][SEQ_COL].tolist()
    if missing_rt1:
        print(f"{len(missing_rt1)} sequences were not found in RT table 1:", flush=True)
        print(missing_rt1, flush=True)
    if missing_rt2:
        print(f"{len(missing_rt2)} sequences were not found in RT table 2:", flush=True)
        print(missing_rt2, flush=True)
    if not missing_rt1 and not missing_rt2:
        print("All sequences were matched in both RT tables.", flush=True)

    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    result.to_excel(output_file, index=False)
    print(f"Saved {len(result)} rows to {output_file}", flush=True)
    return result


# =============================================================================
# Helpers
# =============================================================================


def set_random_seed(seed=0):
    import random as _random
    _random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def discard_metrics(all_metric_rows, method):
    """Remove the metrics of a method that failed after its evaluation (e.g. while saving)."""
    all_metric_rows[:] = [row for row in all_metric_rows if row["Method"] != method]


def write_skip_file(folder, method, reason):
    folder = ensure_dir(folder)
    with open(folder / "SKIPPED.txt", "w", encoding="utf-8") as f:
        f.write(f"{method} was skipped.\n")
        f.write(f"Reason: {reason}\n")
    print(f"[skipped] {method}: {reason}", flush=True)


def calculate_metrics(y_true, y_pred):
    """R2, RMSE, MAE, and median absolute error (minutes) over the finite pairs."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    if len(y_true) < 3:
        return {
            "R2": np.nan,
            "RMSE_min": np.nan,
            "MAE_min": np.nan,
            "Median_abs_error_min": np.nan,
            "N_used": len(y_true),
        }

    mse = mean_squared_error(y_true, y_pred)
    return {
        "R2": r2_score(y_true, y_pred),
        "RMSE_min": np.sqrt(mse),
        "MAE_min": mean_absolute_error(y_true, y_pred),
        "Median_abs_error_min": np.median(np.abs(y_true - y_pred)),
        "N_used": len(y_true),
    }


def mad_outlier_mask(residual, z_cutoff=3.5):
    """Outliers by the modified z-score 0.6745 * (r - median) / MAD."""
    residual = np.asarray(residual, dtype=float)
    median_res = np.nanmedian(residual)
    mad = np.nanmedian(np.abs(residual - median_res))
    if mad == 0 or np.isnan(mad):
        mad = np.nanstd(residual)
    if mad == 0 or np.isnan(mad):
        return np.zeros(len(residual), dtype=bool), np.zeros(len(residual))
    modified_z = 0.6745 * (residual - median_res) / mad
    outlier = np.abs(modified_z) > z_cutoff
    return outlier, modified_z


# =============================================================================
# Plots
# =============================================================================

SUBSET_STYLES = [("train", 0.35, 16), ("validation", 0.55, 20), ("test", 0.85, 24), ("all", 0.75, 20)]


def save_pred_true_plot(df, true_col, pred_col, set_col, output_file, title):
    plot_df = df.loc[np.isfinite(df[true_col]) & np.isfinite(df[pred_col])].copy()
    if len(plot_df) < 3:
        return
    plt.figure(figsize=(6, 6))
    for subset, alpha, size in SUBSET_STYLES:
        tmp = plot_df.loc[plot_df[set_col] == subset]
        if len(tmp) > 0:
            plt.scatter(tmp[true_col], tmp[pred_col], s=size, alpha=alpha, label=subset)
    min_rt = min(plot_df[true_col].min(), plot_df[pred_col].min())
    max_rt = max(plot_df[true_col].max(), plot_df[pred_col].max())
    plt.plot([min_rt, max_rt], [min_rt, max_rt], linestyle="--", linewidth=1)
    plt.xlabel("True RT1")
    plt.ylabel("Predicted RT1")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def save_residual_plot(df, x_col, residual_col, set_col, output_file, title):
    plot_df = df.loc[np.isfinite(df[residual_col])].copy()
    if len(plot_df) < 3:
        return
    plt.figure(figsize=(8, 5))
    for subset, alpha, size in SUBSET_STYLES:
        tmp = plot_df.loc[plot_df[set_col] == subset]
        if len(tmp) > 0:
            plt.scatter(tmp[x_col], tmp[residual_col], s=size, alpha=alpha, label=subset)
    plt.axhline(0, linestyle="--", linewidth=1)
    plt.xlabel(x_col)
    plt.ylabel("Residual: RT1 - predicted RT1")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def save_calibration_curve_plot(df, x_col, y_col, output_file, title, line_x=None, line_y=None, anchors=None, outlier_col=None):
    plt.figure(figsize=(8, 6))
    if outlier_col is not None and outlier_col in df.columns:
        normal = df.loc[~df[outlier_col].fillna(False)]
        outliers = df.loc[df[outlier_col].fillna(False)]
        plt.scatter(normal[x_col], normal[y_col], s=18, alpha=0.55, label="Used points")
        if len(outliers) > 0:
            plt.scatter(outliers[x_col], outliers[y_col], s=28, alpha=0.8, label="Outliers")
    else:
        plt.scatter(df[x_col], df[y_col], s=18, alpha=0.55, label="Shared peptides")
    if line_x is not None and line_y is not None:
        plt.plot(line_x, line_y, linewidth=2.5, label="Fitted curve")
    if anchors is not None:
        plt.scatter(anchors[0], anchors[1], s=55, marker="D", label="Anchors")
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


# =============================================================================
# Sequence features of the neural network
# =============================================================================

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
AA_MASS = {
    "A": 71.03711, "R": 156.10111, "N": 114.04293, "D": 115.02694,
    "C": 103.00919, "E": 129.04259, "Q": 128.05858, "G": 57.02146,
    "H": 137.05891, "I": 113.08406, "L": 113.08406, "K": 128.09496,
    "M": 131.04049, "F": 147.06841, "P": 97.05276, "S": 87.03203,
    "T": 101.04768, "W": 186.07931, "Y": 163.06333, "V": 99.06841,
}
AA_HYDRO = {  # Kyte-Doolittle hydropathy
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5,
    "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4,
    "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
    "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8,
    "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
HYDROPHOBIC = set("AILMFWVY")
AROMATIC = set("FWY")
ACIDIC = set("DE")
BASIC = set("KRH")
POLAR = set("STNQYC")
FEATURE_NAMES = (
    "length", "mass", "gravy", "hydrophobic_frac", "aromatic_frac", "acidic_frac",
    "basic_frac", "polar_frac", "proline_frac", "glycine_frac", "net_charge_approx",
)


def clean_sequence(seq):
    """Upper-case the sequence and drop all characters that are not standard amino acids."""
    seq = str(seq).upper()
    return "".join([aa for aa in seq if aa in AA_LIST])


def peptide_features(seq):
    """Sequence features of one peptide, or None for an empty sequence."""
    seq = clean_sequence(seq)
    length = len(seq)
    if length == 0:
        return None
    aa_counts = {aa: seq.count(aa) for aa in AA_LIST}
    aa_fracs = {f"frac_{aa}": aa_counts[aa] / length for aa in AA_LIST}
    mass = sum(AA_MASS[aa] for aa in seq)
    gravy = np.mean([AA_HYDRO[aa] for aa in seq])
    basic_count = seq.count("K") + seq.count("R") + seq.count("H")
    acidic_count = seq.count("D") + seq.count("E")
    features = {
        "length": length,
        "mass": mass,
        "gravy": gravy,
        "hydrophobic_frac": sum(1 for aa in seq if aa in HYDROPHOBIC) / length,
        "aromatic_frac": sum(1 for aa in seq if aa in AROMATIC) / length,
        "acidic_frac": sum(1 for aa in seq if aa in ACIDIC) / length,
        "basic_frac": sum(1 for aa in seq if aa in BASIC) / length,
        "polar_frac": sum(1 for aa in seq if aa in POLAR) / length,
        "proline_frac": seq.count("P") / length,
        "glycine_frac": seq.count("G") / length,
        "net_charge_approx": basic_count - acidic_count,
    }
    features.update(aa_fracs)
    return features


def empty_peptide_features():
    """Feature row filled with NaN for empty sequences (marked invalid later)."""
    features = {name: np.nan for name in FEATURE_NAMES}
    features.update({f"frac_{aa}": np.nan for aa in AA_LIST})
    return features


def build_feature_table(data, rt_col, seq_col=SEQ_COL, charge_col=None):
    """Sequence features plus the normalized input RT (and optionally the charge) of every row."""
    rows = []
    for _, row in data.iterrows():
        feats = peptide_features(row[seq_col])
        if feats is None:
            feats = empty_peptide_features()
        feats["RT_input"] = row[rt_col]
        if charge_col is not None and charge_col in data.columns:
            feats["Charge"] = row[charge_col]
        rows.append(feats)
    return pd.DataFrame(rows)


class RTCalibrationMLP(nn.Module):
    """Two hidden layers with batch normalization; sigmoid output = normalized RT1 in [0, 1]."""

    def __init__(self, input_dim, hidden_dim_1, hidden_dim_2, dropout):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim_1),
            nn.BatchNorm1d(hidden_dim_1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.BatchNorm1d(hidden_dim_2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim_2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.model(x)


# =============================================================================
# Data split
# =============================================================================


def safe_split(data, s):
    """Add a Set column (train/validation/test, or "all" if there are too few peptides)."""
    data = data.copy().reset_index(drop=True)
    if len(data) < s.min_n_for_train_val_test:
        data["Set"] = "all"
        return data

    idx = np.arange(len(data))
    train_val_idx, test_idx = train_test_split(idx, test_size=s.test_size, random_state=s.random_seed)
    val_fraction = s.val_size / (1 - s.test_size)
    train_idx, val_idx = train_test_split(train_val_idx, test_size=val_fraction, random_state=s.random_seed)
    data["Set"] = "none"
    data.loc[train_idx, "Set"] = "train"
    data.loc[val_idx, "Set"] = "validation"
    data.loc[test_idx, "Set"] = "test"
    return data


def get_eval_sets(data):
    if (data["Set"] == "all").all():
        return ["all"]
    return ["train", "validation", "test"]


def get_model_selection_set(data):
    return "all" if (data["Set"] == "all").all() else "test"


def evaluate_sets(df, pred_col, method, all_metric_rows):
    """Metrics of one method on every evaluation set; also appended to ``all_metric_rows``."""
    metric_rows = []
    for subset in get_eval_sets(df):
        tmp = df.loc[df["Set"] == subset]
        metrics = calculate_metrics(tmp[RT1_COL], tmp[pred_col])
        metric_rows.append({"Method": method, "Set": subset, **metrics})
        all_metric_rows.append({"Method": method, "Set": subset, **metrics})
    return pd.DataFrame(metric_rows)


# =============================================================================
# Method 1: robust linear fit
# =============================================================================


def fit_linear(df, s, out_dir, all_metric_rows):
    """Fit RT1 = a * RT2 + b on the training peptides without outliers; adds Linear_* columns to ``df``."""
    print("\n===== Method 1: robust linear fit =====", flush=True)
    fit_base = df.loc[df["Set"].isin(["train", "all"])].copy()
    if len(fit_base) < 2:
        raise ValueError("Fewer than 2 training points for the linear fit.")

    a0, b0 = np.polyfit(fit_base[RT2_COL].values, fit_base[RT1_COL].values, 1)
    res0 = fit_base[RT1_COL].values - (a0 * fit_base[RT2_COL].values + b0)
    outlier, z = mad_outlier_mask(res0, s.outlier_z_cutoff)
    train_detail = fit_base.copy()
    train_detail["Initial_linear_residual"] = res0
    train_detail["Modified_z"] = z
    train_detail["Outlier_for_linear_fit"] = outlier

    fit_clean = train_detail.loc[~train_detail["Outlier_for_linear_fit"]].copy()
    if len(fit_clean) < 2:
        fit_clean = train_detail.copy()
        note = "MAD filtering left fewer than 2 points; linear model used all fitting points."
    else:
        note = "OK"

    a, b = np.polyfit(fit_clean[RT2_COL].values, fit_clean[RT1_COL].values, 1)

    df["Linear_pred_RT1"] = a * df[RT2_COL] + b
    df["Linear_residual"] = df[RT1_COL] - df["Linear_pred_RT1"]
    df["Linear_abs_residual"] = df["Linear_residual"].abs()
    metrics_df = evaluate_sets(df, "Linear_pred_RT1", "Linear", all_metric_rows)

    formula = pd.DataFrame(
        {
            "Item": ["Formula", "Slope", "Intercept", "Initial_outliers", "N_fit_used", "Note"],
            "Value": [f"RT1 = {a:.10f} * RT2 + {b:.10f}", a, b, int(outlier.sum()), len(fit_clean), note],
        }
    )
    with pd.ExcelWriter(out_dir / "linear_fitting_result.xlsx", engine="openpyxl") as writer:
        formula.to_excel(writer, sheet_name="Formula", index=False)
        metrics_df.to_excel(writer, sheet_name="Metrics", index=False)
        df[[SEQ_COL, RT1_COL, RT2_COL, "Set", "Linear_pred_RT1", "Linear_residual", "Linear_abs_residual"]].to_excel(
            writer, sheet_name="Predictions", index=False
        )
        train_detail.to_excel(writer, sheet_name="Outlier_diagnostic", index=False)

    x_line = np.linspace(df[RT2_COL].min(), df[RT2_COL].max(), 500)
    y_line = a * x_line + b
    save_calibration_curve_plot(df, RT2_COL, RT1_COL, out_dir / "linear_calibration_curve.png", "Robust linear RT calibration", x_line, y_line)
    save_pred_true_plot(df, RT1_COL, "Linear_pred_RT1", "Set", out_dir / "linear_predicted_vs_true.png", "Linear: predicted vs true")
    save_residual_plot(df, RT2_COL, "Linear_residual", "Set", out_dir / "linear_residual_plot.png", "Linear residuals")
    print(metrics_df, flush=True)
    return {"a": a, "b": b}, note


# =============================================================================
# Method 2: PCHIP
# =============================================================================


def fit_pchip(df, s, out_dir, all_metric_rows):
    """Monotonic PCHIP through binned medians; adds PCHIP_* columns to ``df``."""
    print("\n===== Method 2: PCHIP nonlinear fit =====", flush=True)
    fit_base = df.loc[df["Set"].isin(["train", "all"])].copy()
    if len(fit_base) < 6:
        raise ValueError(
            f"Only {len(fit_base)} shared/training points; PCHIP needs at least 6 points "
            f"and at least {s.min_pchip_anchors} valid anchors."
        )

    # Outliers are identified from the residuals of an initial linear fit.
    a0, b0 = np.polyfit(fit_base[RT2_COL].values, fit_base[RT1_COL].values, 1)
    fit_base["Initial_linear_pred"] = a0 * fit_base[RT2_COL] + b0
    fit_base["Initial_linear_residual"] = fit_base[RT1_COL] - fit_base["Initial_linear_pred"]
    outlier, z = mad_outlier_mask(fit_base["Initial_linear_residual"].values, s.outlier_z_cutoff)
    fit_base["Outlier_for_PCHIP"] = outlier
    fit_base["Modified_z"] = z
    clean = fit_base.loc[~fit_base["Outlier_for_PCHIP"]].copy()
    if len(clean) < 6:
        clean = fit_base.copy()

    rt2_min_bin = np.floor(clean[RT2_COL].min() / s.bin_width) * s.bin_width
    rt2_max_bin = np.ceil(clean[RT2_COL].max() / s.bin_width) * s.bin_width
    bins = np.arange(rt2_min_bin, rt2_max_bin + s.bin_width, s.bin_width)
    if len(bins) < 3:
        raise ValueError("The RT2 range is too narrow to build PCHIP anchor bins.")

    clean["RT2_bin"] = pd.cut(clean[RT2_COL], bins=bins, include_lowest=True)
    bin_df = (
        clean.groupby("RT2_bin", observed=True)
        .agg(
            n=(SEQ_COL, "count"),
            RT2_min=(RT2_COL, "min"),
            RT2_max=(RT2_COL, "max"),
            RT2_median=(RT2_COL, "median"),
            RT1_median=(RT1_COL, "median"),
            RT1_mean=(RT1_COL, "mean"),
            RT1_std=(RT1_COL, "std"),
        )
        .reset_index()
    )

    anchor = bin_df.loc[bin_df["n"] >= s.min_points_per_bin_for_anchor].copy()
    anchor = anchor.sort_values("RT2_median").reset_index(drop=True)
    if len(anchor) < s.min_pchip_anchors:
        raise ValueError(
            f"Only {len(anchor)} PCHIP anchors (minimum {s.min_pchip_anchors}). "
            "Reduce bin_width or min_points_per_bin_for_anchor in SETTINGS; PCHIP is skipped."
        )

    if s.force_monotonic:
        anchor["RT1_anchor"] = np.maximum.accumulate(anchor["RT1_median"].values)
    else:
        anchor["RT1_anchor"] = anchor["RT1_median"]

    anchor_x = anchor["RT2_median"].values
    anchor_y = anchor["RT1_anchor"].values
    model = PchipInterpolator(anchor_x, anchor_y, extrapolate=False)

    df["PCHIP_in_range"] = (df[RT2_COL] >= anchor_x.min()) & (df[RT2_COL] <= anchor_x.max())
    df["PCHIP_pred_RT1"] = np.nan
    mask = df["PCHIP_in_range"].to_numpy()
    df.loc[mask, "PCHIP_pred_RT1"] = model(df.loc[mask, RT2_COL].values)
    df["PCHIP_residual"] = df[RT1_COL] - df["PCHIP_pred_RT1"]
    df["PCHIP_abs_residual"] = df["PCHIP_residual"].abs()

    df["RT2_bin"] = pd.cut(df[RT2_COL], bins=bins, include_lowest=True)
    bin_count_map = bin_df.set_index("RT2_bin")["n"].to_dict()
    df["PCHIP_RT2_bin_n"] = df["RT2_bin"].map(bin_count_map)
    metrics_df = evaluate_sets(df, "PCHIP_pred_RT1", "PCHIP", all_metric_rows)

    curve_x = np.arange(anchor_x.min(), anchor_x.max(), 0.1)
    curve_y = model(curve_x)
    curve_points = pd.DataFrame({"RT2": curve_x, "PCHIP_pred_RT1": curve_y})

    formula_rows = []
    for i in range(len(model.x) - 1):
        x_left, x_right = model.x[i], model.x[i + 1]
        c0, c1, c2, c3 = model.c[0, i], model.c[1, i], model.c[2, i], model.c[3, i]
        formula_rows.append(
            {
                "segment": i + 1,
                "RT2_left": x_left,
                "RT2_right": x_right,
                "c0_cubic": c0,
                "c1_quadratic": c1,
                "c2_linear": c2,
                "c3_intercept": c3,
                "formula": (
                    f"For {x_left:.6f} <= RT2 <= {x_right:.6f}: RT1 = ({c0:.10f})*(RT2 - {x_left:.6f})^3 "
                    f"+ ({c1:.10f})*(RT2 - {x_left:.6f})^2 + ({c2:.10f})*(RT2 - {x_left:.6f}) + ({c3:.10f})"
                ),
            }
        )

    residual_by_bin = (
        df.groupby("RT2_bin", observed=True)
        .agg(
            n=(SEQ_COL, "count"),
            RT2_median=(RT2_COL, "median"),
            RT1_median=(RT1_COL, "median"),
            PCHIP_pred_median=("PCHIP_pred_RT1", "median"),
            residual_median=("PCHIP_residual", "median"),
            abs_residual_median=("PCHIP_abs_residual", "median"),
            abs_residual_mean=("PCHIP_abs_residual", "mean"),
        )
        .reset_index()
    )

    with pd.ExcelWriter(out_dir / "pchip_fitting_result.xlsx", engine="openpyxl") as writer:
        metrics_df.to_excel(writer, sheet_name="Metrics", index=False)
        bin_df.to_excel(writer, sheet_name="All_RT2_bins", index=False)
        anchor.to_excel(writer, sheet_name="PCHIP_anchor_bins", index=False)
        curve_points.to_excel(writer, sheet_name="PCHIP_curve_points", index=False)
        pd.DataFrame(formula_rows).to_excel(writer, sheet_name="PCHIP_piecewise_formula", index=False)
        residual_by_bin.to_excel(writer, sheet_name="Residual_by_bin", index=False)
        df[[SEQ_COL, RT1_COL, RT2_COL, "Set", "PCHIP_in_range", "PCHIP_pred_RT1", "PCHIP_residual", "PCHIP_abs_residual", "PCHIP_RT2_bin_n"]].to_excel(
            writer, sheet_name="Predictions", index=False
        )

    save_calibration_curve_plot(df, RT2_COL, RT1_COL, out_dir / "pchip_calibration_curve.png", "PCHIP nonlinear RT calibration", curve_x, curve_y, anchors=(anchor_x, anchor_y))
    save_pred_true_plot(df, RT1_COL, "PCHIP_pred_RT1", "Set", out_dir / "pchip_predicted_vs_true.png", "PCHIP: predicted vs true")
    save_residual_plot(df, RT2_COL, "PCHIP_residual", "Set", out_dir / "pchip_residual_plot.png", "PCHIP residuals")
    print(metrics_df, flush=True)
    return {"model": model, "anchor": anchor, "bins": bins, "bin_df": bin_df}


# =============================================================================
# Method 3: neural network
# =============================================================================


def fit_neural_network(df, s, out_dir, all_metric_rows):
    """Train the MLP on the training peptides with early stopping; adds NN_* columns to ``df``."""
    print("\n===== Method 3: neural network (MLP) =====", flush=True)
    if (df["Set"] == "all").all():
        raise ValueError(
            f"Only {len(df)} shared peptides and no train/validation/test split; "
            "the neural network is skipped to avoid overfitting."
        )
    if len(df) < s.min_nn_total:
        raise ValueError(f"Only {len(df)} shared peptides; the neural network needs at least {s.min_nn_total}.")

    train_base = df.loc[df["Set"] == "train"].copy()
    val_base = df.loc[df["Set"] == "validation"].copy()
    test_base = df.loc[df["Set"] == "test"].copy()
    if len(train_base) < s.min_nn_train or len(val_base) < s.min_nn_val or len(test_base) < s.min_nn_test:
        raise ValueError(
            f"Too few peptides for the neural network: train={len(train_base)}, "
            f"validation={len(val_base)}, test={len(test_base)}; required train>={s.min_nn_train}, "
            f"validation>={s.min_nn_val}, test>={s.min_nn_test}."
        )

    # Min-max normalization with the RT range of the training peptides.
    rt1_min, rt1_max = train_base[RT1_COL].min(), train_base[RT1_COL].max()
    rt2_min, rt2_max = train_base[RT2_COL].min(), train_base[RT2_COL].max()
    rt1_range, rt2_range = rt1_max - rt1_min, rt2_max - rt2_min
    if rt1_range == 0 or rt2_range == 0:
        raise ValueError("The training RT range is zero; cannot normalize for the neural network.")

    df["RT1_norm"] = (df[RT1_COL] - rt1_min) / rt1_range
    df["RT2_norm"] = (df[RT2_COL] - rt2_min) / rt2_range

    feature_df = build_feature_table(df, "RT2_norm", SEQ_COL, s.charge_col)
    valid_mask = feature_df.notna().all(axis=1).to_numpy()
    nn_df = df.loc[valid_mask].copy().reset_index(drop=True)
    feature_df = feature_df.loc[valid_mask].copy().reset_index(drop=True)
    if len(nn_df) < s.min_nn_total:
        raise ValueError(
            f"Only {len(nn_df)} peptides have valid sequence features; the neural network needs at least {s.min_nn_total}."
        )

    feature_cols = feature_df.columns.tolist()
    X = feature_df.values.astype(np.float32)
    y = nn_df["RT1_norm"].values.astype(np.float32).reshape(-1, 1)
    train_mask = nn_df["Set"].eq("train").to_numpy()
    val_mask = nn_df["Set"].eq("validation").to_numpy()
    n_train = int(train_mask.sum())
    if n_train % s.batch_size == 1:
        raise ValueError(
            f"{n_train} training peptides leave a last batch of 1 peptide (batch_size={s.batch_size}), "
            "which BatchNorm cannot train on. Change batch_size in SETTINGS."
        )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X[train_mask])
    X_val_scaled = scaler.transform(X[val_mask])
    X_all_scaled = scaler.transform(X)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    model = RTCalibrationMLP(X_train_scaled.shape[1], s.hidden_dim_1, s.hidden_dim_2, s.dropout).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=s.learning_rate, weight_decay=s.weight_decay)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32), torch.tensor(y[train_mask], dtype=torch.float32)),
        batch_size=s.batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val_scaled, dtype=torch.float32), torch.tensor(y[val_mask], dtype=torch.float32)),
        batch_size=s.batch_size,
        shuffle=False,
        drop_last=False,
    )

    best_val_loss = np.inf
    best_state = None
    patience_counter = 0
    training_log = []
    for epoch in range(1, s.max_epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        train_loss = float(np.mean(train_losses))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_losses.append(criterion(model(xb), yb).item())
        val_loss = float(np.mean(val_losses))
        training_log.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
        if epoch % 100 == 0:
            print(f"Epoch {epoch:4d} | train loss = {train_loss:.6f} | val loss = {val_loss:.6f}", flush=True)
        if patience_counter >= s.patience:
            print(f"Early stopping at epoch {epoch}", flush=True)
            break

    if best_state is None:
        raise ValueError("The neural network did not produce a valid best state.")
    model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred_norm = model(torch.tensor(X_all_scaled, dtype=torch.float32).to(device)).cpu().numpy().reshape(-1)
    nn_df["NN_pred_RT1_norm"] = pred_norm
    nn_df["NN_pred_RT1"] = nn_df["NN_pred_RT1_norm"] * rt1_range + rt1_min
    nn_df["NN_residual"] = nn_df[RT1_COL] - nn_df["NN_pred_RT1"]
    nn_df["NN_abs_residual"] = nn_df["NN_residual"].abs()

    for column in ("NN_pred_RT1", "NN_residual", "NN_abs_residual"):
        df[column] = np.nan
        df.loc[valid_mask, column] = nn_df[column].values
    metrics_df = evaluate_sets(df, "NN_pred_RT1", "Neural_network_MLP", all_metric_rows)

    hyper = pd.DataFrame(
        {
            "Parameter": ["input_dim", "hidden_dim_1", "hidden_dim_2", "dropout", "batch_size", "max_epochs", "learning_rate", "weight_decay", "patience", "optimizer", "loss_function", "device"],
            "Value": [len(feature_cols), s.hidden_dim_1, s.hidden_dim_2, s.dropout, s.batch_size, s.max_epochs, s.learning_rate, s.weight_decay, s.patience, "AdamW", "MSELoss", str(device)],
        }
    )
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": len(feature_cols),
            "hidden_dim_1": s.hidden_dim_1,
            "hidden_dim_2": s.hidden_dim_2,
            "dropout": s.dropout,
            "feature_cols": feature_cols,
        },
        out_dir / "nn_rt_calibration_model.pt",
    )
    norm = {
        "RT1_MIN": rt1_min, "RT1_MAX": rt1_max, "RT1_RANGE": rt1_range,
        "RT2_MIN": rt2_min, "RT2_MAX": rt2_max, "RT2_RANGE": rt2_range,
    }
    joblib.dump(
        {"scaler": scaler, "feature_cols": feature_cols, **norm, "SEQ_COL": SEQ_COL, "RT2_ALL_RT_COL": RT_COL, "CHARGE_COL": s.charge_col},
        out_dir / "nn_rt_feature_scaler.pkl",
    )
    with pd.ExcelWriter(out_dir / "nn_fitting_result.xlsx", engine="openpyxl") as writer:
        metrics_df.to_excel(writer, sheet_name="Metrics", index=False)
        hyper.to_excel(writer, sheet_name="NN_hyperparameters", index=False)
        pd.DataFrame(training_log).to_excel(writer, sheet_name="NN_training_log", index=False)
        pd.DataFrame({"Feature": feature_cols}).to_excel(writer, sheet_name="Feature_columns", index=False)
        df[[SEQ_COL, RT1_COL, RT2_COL, "Set", "NN_pred_RT1", "NN_residual", "NN_abs_residual"]].to_excel(
            writer, sheet_name="Predictions", index=False
        )

    save_pred_true_plot(df, RT1_COL, "NN_pred_RT1", "Set", out_dir / "nn_predicted_vs_true.png", "Neural network: predicted vs true")
    save_residual_plot(df, RT2_COL, "NN_residual", "Set", out_dir / "nn_residual_plot.png", "Neural network residuals")
    print(metrics_df, flush=True)
    return {"model": model, "scaler": scaler, "feature_cols": feature_cols, **norm}


# =============================================================================
# Comparison and calibration of the full run-2 table
# =============================================================================


def write_comparison(df, status_df, metrics_all, selection_set, s, out_dir):
    """Choose the best method on the selection set and write the comparison table and plots."""
    if len(metrics_all) == 0:
        best_model = None
        best_reason = "No method produced valid metrics."
    else:
        available = metrics_all.loc[metrics_all["Set"] == selection_set].copy()
        available = available[np.isfinite(available[s.best_criterion])]
        if len(available) == 0:
            best_model = None
            best_reason = f"No model has finite {s.best_criterion} on {selection_set}."
        else:
            available = available.sort_values(s.best_criterion, ascending=not s.best_higher_is_better)
            best_model = available.iloc[0]["Method"]
            best_reason = f"Best by {s.best_criterion} on {selection_set}: {best_model}"

    summary = pd.DataFrame(
        {
            "Item": ["Total shared peptides", "Evaluation set for model selection", "Best criterion", "Best higher is better", "Best model", "Reason"],
            "Value": [len(df), selection_set, s.best_criterion, s.best_higher_is_better, best_model, best_reason],
        }
    )
    with pd.ExcelWriter(out_dir / "model_comparison_summary.xlsx", engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False)
        status_df.to_excel(writer, sheet_name="Method_status", index=False)
        metrics_all.to_excel(writer, sheet_name="All_metrics", index=False)
        df.to_excel(writer, sheet_name="All_predictions", index=False)

    # Combined plots of the methods that produced predictions.
    plot_df = df.loc[df["Set"] == selection_set].copy()
    if len(plot_df) >= 3:
        plt.figure(figsize=(6, 6))
        pred_cols = [("Linear", "Linear_pred_RT1"), ("PCHIP", "PCHIP_pred_RT1"), ("Neural_network_MLP", "NN_pred_RT1")]
        min_list = [plot_df[RT1_COL].min()]
        max_list = [plot_df[RT1_COL].max()]
        for label, col in pred_cols:
            if col in plot_df.columns and np.isfinite(plot_df[col]).sum() >= 3:
                plt.scatter(plot_df[RT1_COL], plot_df[col], s=22, alpha=0.45, label=label)
                min_list.append(plot_df[col].min())
                max_list.append(plot_df[col].max())
        min_rt, max_rt = min(min_list), max(max_list)
        plt.plot([min_rt, max_rt], [min_rt, max_rt], linestyle="--", linewidth=1)
        plt.xlabel("True RT1")
        plt.ylabel("Predicted RT1")
        plt.title(f"Model comparison: predicted vs true ({selection_set})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "comparison_predicted_vs_true.png", dpi=300)
        plt.close()

        plt.figure(figsize=(8, 5))
        residual_cols = [("Linear", "Linear_residual"), ("PCHIP", "PCHIP_residual"), ("Neural_network_MLP", "NN_residual")]
        for label, col in residual_cols:
            if col in plot_df.columns and np.isfinite(plot_df[col]).sum() >= 3:
                plt.scatter(plot_df[RT2_COL], plot_df[col], s=22, alpha=0.45, label=label)
        plt.axhline(0, linestyle="--", linewidth=1)
        plt.xlabel("Retention time2")
        plt.ylabel("Residual: RT1 - predicted RT1")
        plt.title(f"Model comparison residuals ({selection_set})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "comparison_residuals.png", dpi=300)
        plt.close()
    return best_reason


def calibrate_full_table(rt2_all_file, status_df, linear, pchip, nn_result, s, dirs):
    """Convert every RT of the full run-2 table with each successful method.

    Each method is wrapped separately, so a failure of one method does not
    hide the results of the others.
    """
    try:
        rt2_all = pd.read_excel(rt2_all_file)
        if SEQ_COL not in rt2_all.columns or RT_COL not in rt2_all.columns:
            raise ValueError(f"The full RT2 table must contain {SEQ_COL} and {RT_COL}.")
        rt2_all[RT_COL] = pd.to_numeric(rt2_all[RT_COL], errors="coerce")
        rt2_all = rt2_all.dropna(subset=[SEQ_COL, RT_COL]).copy().reset_index(drop=True)
    except Exception as e:
        with open(dirs["comparison"] / "RT2_all_read_failed.txt", "w", encoding="utf-8") as f:
            f.write(str(e))
        print(f"[full RT2 table could not be read] {e}", flush=True)
        return

    combined = rt2_all.copy()

    # A method whose fit failed is not applied to the full table.
    try:
        if "Linear" in status_df.loc[status_df["Status"] == "OK", "Method"].values:
            tmp = rt2_all.copy()
            tmp["Linear_calibrated_RT_to_RT1"] = linear["a"] * tmp[RT_COL] + linear["b"]
            tmp.to_excel(dirs["linear"] / "RT2_all_linear_calibrated.xlsx", index=False)
            combined["Linear_calibrated_RT_to_RT1"] = tmp["Linear_calibrated_RT_to_RT1"]
    except Exception as e:
        with open(dirs["linear"] / "RT2_all_linear_calibration_failed.txt", "w", encoding="utf-8") as f:
            f.write(str(e))
        print(f"[full RT2 calibration failed] Linear: {e}", flush=True)

    try:
        if pchip is not None:
            tmp = rt2_all.copy()
            anchor_x = pchip["anchor"]["RT2_median"].values
            tmp["PCHIP_in_anchor_range"] = (tmp[RT_COL] >= anchor_x.min()) & (tmp[RT_COL] <= anchor_x.max())
            tmp["PCHIP_calibrated_RT_to_RT1"] = np.nan
            mask = tmp["PCHIP_in_anchor_range"].to_numpy()
            if mask.sum() > 0:
                tmp.loc[mask, "PCHIP_calibrated_RT_to_RT1"] = pchip["model"](tmp.loc[mask, RT_COL].values)
            tmp["RT2_bin"] = pd.cut(tmp[RT_COL], bins=pchip["bins"], include_lowest=True)
            bin_count_map = pchip["bin_df"].set_index("RT2_bin")["n"].to_dict()
            tmp["RT2_bin_n"] = pd.to_numeric(tmp["RT2_bin"].map(bin_count_map), errors="coerce")
            tmp["RT2_bin"] = tmp["RT2_bin"].astype(str)
            # Suggested filter: inside the anchor range and in a well-populated RT2 bin.
            tmp["Use_for_RT_training"] = tmp["PCHIP_in_anchor_range"] & (tmp["RT2_bin_n"] >= s.min_points_per_bin_for_training)
            tmp.to_excel(dirs["pchip"] / "RT2_all_PCHIP_calibrated.xlsx", index=False)
            combined["PCHIP_in_anchor_range"] = tmp["PCHIP_in_anchor_range"]
            combined["PCHIP_calibrated_RT_to_RT1"] = tmp["PCHIP_calibrated_RT_to_RT1"]
    except Exception as e:
        with open(dirs["pchip"] / "RT2_all_PCHIP_calibration_failed.txt", "w", encoding="utf-8") as f:
            f.write(str(e))
        print(f"[full RT2 calibration failed] PCHIP: {e}", flush=True)

    try:
        if nn_result is not None:
            model, scaler = nn_result["model"], nn_result["scaler"]
            tmp = rt2_all.copy()
            tmp["RT2_norm"] = (tmp[RT_COL] - nn_result["RT2_MIN"]) / nn_result["RT2_RANGE"]
            if s.charge_col is not None and s.charge_col not in tmp.columns:
                raise ValueError(f"charge_col={s.charge_col!r} is set, but RT2_ALL_FILE has no such column.")
            feat = build_feature_table(tmp, "RT2_norm", SEQ_COL, s.charge_col)
            valid = feat.notna().all(axis=1).to_numpy()
            tmp["NN_calibrated_RT_to_RT1"] = np.nan
            tmp["RT2_in_training_range"] = (tmp[RT_COL] >= nn_result["RT2_MIN"]) & (tmp[RT_COL] <= nn_result["RT2_MAX"])
            tmp["NN_valid_sequence_feature"] = valid
            if valid.sum() > 0:
                X_new_scaled = scaler.transform(feat.loc[valid].values.astype(np.float32))
                device = next(model.parameters()).device
                model.eval()
                with torch.no_grad():
                    pred_norm = model(torch.tensor(X_new_scaled, dtype=torch.float32).to(device)).cpu().numpy().reshape(-1)
                tmp.loc[np.where(valid)[0], "NN_calibrated_RT_to_RT1"] = pred_norm * nn_result["RT1_RANGE"] + nn_result["RT1_MIN"]
            tmp["Use_for_RT_training"] = tmp["RT2_in_training_range"] & valid
            tmp.to_excel(dirs["nn"] / "RT2_all_NN_calibrated.xlsx", index=False)
            combined["RT2_in_NN_training_range"] = tmp["RT2_in_training_range"]
            combined["NN_valid_sequence_feature"] = tmp["NN_valid_sequence_feature"]
            combined["NN_calibrated_RT_to_RT1"] = tmp["NN_calibrated_RT_to_RT1"]
    except Exception as e:
        with open(dirs["nn"] / "RT2_all_NN_calibration_failed.txt", "w", encoding="utf-8") as f:
            f.write(str(e))
        print(f"[full RT2 calibration failed] Neural_network_MLP: {e}", flush=True)

    try:
        combined.to_excel(dirs["comparison"] / "RT2_all_three_methods_calibrated_combined.xlsx", index=False)
    except Exception as e:
        with open(dirs["comparison"] / "RT2_all_combined_output_failed.txt", "w", encoding="utf-8") as f:
            f.write(str(e))
        print(f"[combined full RT2 table could not be written] {e}", flush=True)


# =============================================================================
# Step 02 entry point
# =============================================================================


def run_calibration(anchor_file, rt2_all_file, output_root, settings=None):
    """Fit, compare, and apply the three calibration methods (see module docstring)."""
    s = settings or CalibrationSettings()
    set_random_seed(s.random_seed)

    root = ensure_dir(output_root)
    dirs = {
        "comparison": ensure_dir(root / "00_model_comparison"),
        "linear": ensure_dir(root / "01_linear"),
        "pchip": ensure_dir(root / "02_pchip"),
        "nn": ensure_dir(root / "03_neural_network"),
    }
    # Remove SKIPPED/failure notes of an earlier run.
    for folder in dirs.values():
        for note in list(folder.glob("SKIPPED.txt")) + list(folder.glob("*_failed.txt")):
            note.unlink()

    status_rows = []
    all_metric_rows = []

    require_file(anchor_file, "Run RT_calibration/01_merge_retention_times.py first.")
    if rt2_all_file is not None:
        require_file(rt2_all_file, "Correct RT2_ALL_FILE or set it to None.")
    df_raw = pd.read_excel(anchor_file)
    use_cols = [SEQ_COL, RT1_COL, RT2_COL]
    missing_cols = [c for c in use_cols if c not in df_raw.columns]
    if missing_cols:
        raise ValueError(f"The input table is missing these columns: {missing_cols}")
    if s.charge_col is not None:
        if s.charge_col not in df_raw.columns:
            raise ValueError(
                f"charge_col={s.charge_col!r} is set, but {anchor_file} has no such column. "
                "The step-01 table has a charge column only if the shared-peptide table has one; "
                "otherwise set charge_col=None."
            )
        use_cols.append(s.charge_col)

    df = df_raw[use_cols].copy()
    df[RT1_COL] = pd.to_numeric(df[RT1_COL], errors="coerce")
    df[RT2_COL] = pd.to_numeric(df[RT2_COL], errors="coerce")
    df = df.dropna(subset=[SEQ_COL, RT1_COL, RT2_COL]).copy()
    df = df.drop_duplicates(subset=[SEQ_COL], keep="first").copy().reset_index(drop=True)
    if len(df) < 2:
        raise ValueError("Fewer than 2 valid shared peptides; not even a linear fit is possible.")

    print("===== Input =====", flush=True)
    print(f"Shared peptides: {len(df)}", flush=True)
    print(f"RT1 range: {df[RT1_COL].min():.2f} - {df[RT1_COL].max():.2f} min", flush=True)
    print(f"RT2 range: {df[RT2_COL].min():.2f} - {df[RT2_COL].max():.2f} min", flush=True)

    df = safe_split(df, s)
    selection_set = get_model_selection_set(df)
    print(f"Set used for model selection: {selection_set}", flush=True)

    linear = None
    try:
        linear, note = fit_linear(df, s, dirs["linear"], all_metric_rows)
        status_rows.append({"Method": "Linear", "Status": "OK", "Reason": note})
    except Exception as e:
        discard_metrics(all_metric_rows, "Linear")
        write_skip_file(dirs["linear"], "Linear", str(e))
        status_rows.append({"Method": "Linear", "Status": "FAILED", "Reason": str(e)})

    pchip = None
    try:
        pchip = fit_pchip(df, s, dirs["pchip"], all_metric_rows)
        status_rows.append({"Method": "PCHIP", "Status": "OK", "Reason": "OK"})
    except Exception as e:
        discard_metrics(all_metric_rows, "PCHIP")
        write_skip_file(dirs["pchip"], "PCHIP", str(e))
        status_rows.append({"Method": "PCHIP", "Status": "SKIPPED_OR_FAILED", "Reason": str(e)})
        df["PCHIP_in_range"] = False
        for column in ("PCHIP_pred_RT1", "PCHIP_residual", "PCHIP_abs_residual"):
            df[column] = np.nan

    nn_result = None
    try:
        nn_result = fit_neural_network(df, s, dirs["nn"], all_metric_rows)
        status_rows.append({"Method": "Neural_network_MLP", "Status": "OK", "Reason": "OK"})
    except Exception as e:
        discard_metrics(all_metric_rows, "Neural_network_MLP")
        write_skip_file(dirs["nn"], "Neural_network_MLP", str(e))
        status_rows.append({"Method": "Neural_network_MLP", "Status": "SKIPPED_OR_FAILED", "Reason": str(e)})
        for column in ("NN_pred_RT1", "NN_residual", "NN_abs_residual"):
            df[column] = np.nan

    metrics_all = pd.DataFrame(all_metric_rows)
    status_df = pd.DataFrame(status_rows)
    best_reason = write_comparison(df, status_df, metrics_all, selection_set, s, dirs["comparison"])

    if rt2_all_file is not None:
        calibrate_full_table(rt2_all_file, status_df, linear, pchip, nn_result, s, dirs)

    print("\n===== Summary =====", flush=True)
    print(status_df, flush=True)
    print(metrics_all, flush=True)
    print(best_reason, flush=True)
    print(f"\nAll results were written to {root}", flush=True)
