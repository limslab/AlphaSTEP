"""Step 02 - Calibrate the retention times of run 2 to the scale of run 1.

Purpose
-------
Learn the mapping RT2 -> RT1 from the shared peptides with three methods and
compare them on a held-out test set (70/15/15 train/validation/test split):

1. robust linear regression (outliers removed by modified z-score),
2. PCHIP: monotonic piecewise-cubic curve through binned medians,
3. a small neural network (MLP) using RT2 plus sequence features.

The best method (lowest test MAE by default) is reported, and every method
that succeeded is applied to all peptides of run 2. Methods that need more
peptides than available are skipped and leave a SKIPPED.txt note.

Inputs
------
RT_calibration/intermediate_files/01_shared_peptides_rt.xlsx   Step 01
RT_calibration/data/rt2_all_peptides.xlsx                      all rows of run 2 (Sequence, Retention time)

Outputs (RT_calibration/outputs/02_calibration/)
-------
00_model_comparison/model_comparison_summary.xlsx    best method, status, metrics, predictions
00_model_comparison/comparison_*.png                 predicted vs true and residuals of all methods
00_model_comparison/RT2_all_three_methods_calibrated_combined.xlsx
01_linear/   linear_fitting_result.xlsx (formula, metrics), plots, RT2_all_linear_calibrated.xlsx
02_pchip/    pchip_fitting_result.xlsx (anchors, piecewise formula), plots, RT2_all_PCHIP_calibrated.xlsx
03_neural_network/  nn_fitting_result.xlsx, nn_rt_calibration_model.pt, nn_rt_feature_scaler.pkl,
                    plots, RT2_all_NN_calibrated.xlsx

Calibrated retention times are in the columns *_calibrated_RT_to_RT1.
In the PCHIP and neural-network files, Use_for_RT_training marks the rows that
lie inside the RT2 range supported by the method (see README).

Usage
-----
python RT_calibration/02_calibrate_retention_time.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))  # repository root

from alphastep_rtccs.calibration import CalibrationSettings, run_calibration  # noqa: E402

# =============================================================================
# Configuration
# =============================================================================

# Relative paths are resolved against the RT_calibration/ directory.
ANCHOR_FILE = "intermediate_files/01_shared_peptides_rt.xlsx"
RT2_ALL_FILE = "data/rt2_all_peptides.xlsx"   # set to None to skip calibrating the full table
OUTPUT_ROOT = "outputs/02_calibration"

SETTINGS = CalibrationSettings(
    random_seed=0,
    test_size=0.15,
    val_size=0.15,
    min_n_for_train_val_test=30,     # fewer shared peptides: no split, evaluate on all
    best_criterion="MAE_min",        # MAE_min, RMSE_min, or R2
    best_higher_is_better=False,     # True if best_criterion is R2
    charge_col=None,                 # e.g. "Charge": NN feature; needs a Charge column in both input tables
    # Linear fit
    outlier_z_cutoff=3.5,
    # PCHIP
    bin_width=5,                     # RT2 bin width (min)
    min_points_per_bin_for_anchor=3,
    min_pchip_anchors=3,
    min_points_per_bin_for_training=5,
    force_monotonic=True,
    # Neural network
    min_nn_total=80,
    min_nn_train=40,
    min_nn_val=10,
    min_nn_test=10,
    batch_size=32,
    max_epochs=2000,
    learning_rate=1e-3,
    weight_decay=1e-4,
    patience=120,
    hidden_dim_1=64,
    hidden_dim_2=32,
    dropout=0.15,
)


def main():
    run_calibration(
        ROOT / ANCHOR_FILE,
        None if RT2_ALL_FILE is None else ROOT / RT2_ALL_FILE,
        ROOT / OUTPUT_ROOT,
        SETTINGS,
    )


if __name__ == "__main__":
    main()
