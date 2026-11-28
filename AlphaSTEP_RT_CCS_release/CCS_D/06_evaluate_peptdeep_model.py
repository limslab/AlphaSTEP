"""Step 06 - Evaluate the AlphaPeptDeep baseline (AlphaCCSModel) on the test split.

Purpose
-------
Reload the models of step 05, predict the test split of every charge state,
and report the same metrics as step 04 plus the median and 90th percentile of
the relative error.

Inputs
------
CCS_D/intermediate_files/02_split_test_charge<g>.xlsx                    Step 02
CCS_D/intermediate_files/02_preprocessing_charge<g>.pkl                  Step 02
CCS_D/intermediate_files/05_peptdeep_model_charge<g>.pth                 Step 05

Outputs
-------
CCS_D/outputs/06_peptdeep_test_predictions_charge<g>.xlsx
CCS_D/outputs/06_peptdeep_test_summary_charge<g>.xlsx
CCS_D/outputs/06_peptdeep_test_summary_all_charges.xlsx
CCS_D/outputs/06_peptdeep_test_predictions_all_charges.xlsx

Usage
-----
python CCS_D/06_evaluate_peptdeep_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root

from alphastep_rtccs.steps import evaluate_peptdeep  # noqa: E402

# =============================================================================
# Configuration
# =============================================================================

TARGET = "ccs_d"
CHARGE_GROUPS = ("2", "3", "4")
BATCH_SIZE = 64


def main():
    evaluate_peptdeep.run(TARGET, CHARGE_GROUPS, batch_size=BATCH_SIZE)


if __name__ == "__main__":
    main()
