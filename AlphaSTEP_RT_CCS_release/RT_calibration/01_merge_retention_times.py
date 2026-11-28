"""Step 01 - Collect the retention times of the shared peptides of two LC-MS runs.

Purpose
-------
For every peptide identified in both runs, look up its retention time in
run 1 (reference) and run 2 (the run to be calibrated). Step 02 learns the
mapping RT2 -> RT1 from this table.

Inputs
------
RT_calibration/data/shared_peptides.xlsx       Sequence of every shared peptide
RT_calibration/data/rt1_reference_run.xlsx     Sequence, Retention time (run 1, one row per sequence)
RT_calibration/data/rt2_run_to_calibrate.xlsx  Sequence, Retention time (run 2, one row per sequence)

Outputs
-------
RT_calibration/intermediate_files/01_shared_peptides_rt.xlsx
    Sequence, Retention time1 (run 1), Retention time2 (run 2)

Usage
-----
python RT_calibration/01_merge_retention_times.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))  # repository root

from alphastep_rtccs.calibration import merge_retention_times  # noqa: E402

# =============================================================================
# Configuration
# =============================================================================

# Relative paths are resolved against the RT_calibration/ directory.
SHARED_PEPTIDES_FILE = "data/shared_peptides.xlsx"
RT1_FILE = "data/rt1_reference_run.xlsx"
RT2_FILE = "data/rt2_run_to_calibrate.xlsx"
OUTPUT_FILE = "intermediate_files/01_shared_peptides_rt.xlsx"


def main():
    merge_retention_times(
        ROOT / SHARED_PEPTIDES_FILE,
        ROOT / RT1_FILE,
        ROOT / RT2_FILE,
        ROOT / OUTPUT_FILE,
    )


if __name__ == "__main__":
    main()
