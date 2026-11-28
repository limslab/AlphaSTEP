"""Step 10 - Predict the retention time of new peptides with the main models.

Purpose
-------
Read a table with the columns Sequence and Charge (2, 3, or 4) and predict
every row with the step-03 model of its own charge state. Sequences longer
than the longest sequence of that charge state in step 02 are truncated (column
WasTruncated). Peptides must be unmodified.

Inputs
------
INPUT_FILE (default RT_L/data/predict_input_example.xlsx)
RT_L/intermediate_files/02_preprocessing_charge<g>.pkl                   Step 02
RT_L/intermediate_files/03_best_checkpoint_charge<g>.txt                 Step 03

Outputs
-------
OUTPUT_FILE (default RT_L/outputs/10_predictions.xlsx): the input columns plus
SequenceNormalized, ChargeUsed, AssignedModel, RetentionTime_Prediction,
SequenceLength, ModelMaxLength, and WasTruncated.

Usage
-----
python RT_L/10_predict_peptides.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root

from alphastep_rtccs.steps import predict  # noqa: E402

# =============================================================================
# Configuration
# =============================================================================

TARGET = "rt_l"
# Relative paths are resolved against the RT_L/ directory.
INPUT_FILE = "data/predict_input_example.xlsx"
OUTPUT_FILE = "outputs/10_predictions.xlsx"
BATCH_SIZE = 2048


def main():
    predict.run(TARGET, INPUT_FILE, OUTPUT_FILE, batch_size=BATCH_SIZE)


if __name__ == "__main__":
    main()
