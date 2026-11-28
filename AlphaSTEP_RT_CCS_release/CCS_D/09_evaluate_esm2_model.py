"""Step 09 (optional) - Evaluate the ESM2-augmented CCS models on the test split.

Purpose
-------
Same evaluation as step 04 for the models of step 08.

Inputs
------
CCS_D/intermediate_files/02_*_charge<g>.*                                Step 02
CCS_D/intermediate_files/07_esm2_test_charge<g>.npy                      Step 07
CCS_D/intermediate_files/08_best_checkpoint_charge<g>.txt                Step 08

Outputs
-------
CCS_D/outputs/09_esm2_test_predictions_charge<g>.xlsx
CCS_D/outputs/09_esm2_test_summary_charge<g>.xlsx
CCS_D/outputs/09_esm2_test_summary_all_charges.xlsx
CCS_D/outputs/09_esm2_test_predictions_all_charges.xlsx

Usage
-----
python CCS_D/09_evaluate_esm2_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root

from alphastep_rtccs.steps import evaluate_model  # noqa: E402

# =============================================================================
# Configuration
# =============================================================================

TARGET = "ccs_d"
CHARGE_GROUPS = ("2", "3", "4")
BATCH_SIZE = 1024


def main():
    evaluate_model.run(TARGET, CHARGE_GROUPS, use_esm=True, batch_size=BATCH_SIZE)


if __name__ == "__main__":
    main()
