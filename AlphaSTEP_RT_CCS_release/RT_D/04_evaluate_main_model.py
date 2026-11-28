"""Step 04 - Evaluate the main retention time models on the test split.

Purpose
-------
Predict the test split of every charge state with the best model of step 03
and report MAE, RMSE, Pearson R, R2, and the mean relative error (MRE).

Inputs
------
RT_D/intermediate_files/02_*_charge<g>.*                                 Step 02
RT_D/intermediate_files/03_best_checkpoint_charge<g>.txt                 Step 03

Outputs
-------
RT_D/outputs/04_test_predictions_charge<g>.xlsx      per-peptide predictions and errors
RT_D/outputs/04_test_summary_charge<g>.xlsx          metrics of one charge state
RT_D/outputs/04_test_summary_all_charges.xlsx        metrics, one row per charge state
RT_D/outputs/04_test_predictions_all_charges.xlsx    predictions of all charge states

Usage
-----
python RT_D/04_evaluate_main_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root

from alphastep_rtccs.steps import evaluate_model  # noqa: E402

# =============================================================================
# Configuration
# =============================================================================

TARGET = "rt_d"
CHARGE_GROUPS = ("2", "3", "4")
BATCH_SIZE = 2048


def main():
    evaluate_model.run(TARGET, CHARGE_GROUPS, use_esm=False, batch_size=BATCH_SIZE)


if __name__ == "__main__":
    main()
