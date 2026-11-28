"""Step 01 - Clean the raw retention time table and keep one row per peptide precursor.

Purpose
-------
Read the raw table, keep the columns Sequence, Charge, Retention time, and
Intensity, drop rows with missing values or zero intensity, keep charge states
2-4, and keep only the most intense row of every (Sequence, Charge) pair.

Inputs
------
RT_D/data/D_peptides.xlsx            raw table (one row per identification)

Outputs
-------
RT_D/intermediate_files/01_train_set.xlsx    deduplicated table

Usage
-----
python RT_D/01_deduplicate_data.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root

from alphastep_rtccs.steps import deduplicate  # noqa: E402

# =============================================================================
# Configuration
# =============================================================================

TARGET = "rt_d"
# Relative paths are resolved against the RT_D/ directory.
INPUT_FILE = "data/D_peptides.xlsx"
CHARGES = (2, 3, 4)                        # precursor charge states to keep
GROUP_BY_CHARGE = True                     # duplicates = same Sequence AND Charge
DROP_ROWS_WITH_MISSING_REQUIRED_VALUES = True  # False: keep rows without Retention time until step 02 (such a row can win the deduplication)


def main():
    deduplicate.run(
        TARGET,
        input_file=INPUT_FILE,
        charges=CHARGES,
        group_by_charge=GROUP_BY_CHARGE,
        drop_rows_with_missing_values=DROP_ROWS_WITH_MISSING_REQUIRED_VALUES,
    )


if __name__ == "__main__":
    main()
