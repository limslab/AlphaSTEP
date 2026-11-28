"""Step 02 - Split every charge state 70/20/10 and one-hot encode the sequences.

Purpose
-------
For each charge state separately: random 70/20/10 train/validation/test
split, standardization of the retention time with the mean and standard deviation of
the training split, one-hot encoding of the sequences (padded to the longest
sequence of the charge state), and padding masks. All later steps use these
splits, so every model of a charge state is tested on the same peptides.

Inputs
------
RT_L/intermediate_files/01_train_set.xlsx                               Step 01

Outputs (g = charge state 2, 3, 4)
-------
RT_L/intermediate_files/02_split_{train,val,test}_charge<g>.xlsx        Sequence, Charge, RetentionTime
RT_L/intermediate_files/02_{x,y,padding_mask}_{train,val,test}_charge<g>.npy   encoded arrays
RT_L/intermediate_files/02_preprocessing_charge<g>.pkl                  encoder, max length, target mean/std
RT_L/intermediate_files/02_one_hot_mapping_charge<g>.txt                one-hot channel of every character
RT_L/outputs/02_preprocessing_summary_all_charges.xlsx                   rows per split and target statistics

Usage
-----
python RT_L/02_split_and_encode.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root

from alphastep_rtccs.steps import preprocess  # noqa: E402

# =============================================================================
# Configuration
# =============================================================================

TARGET = "rt_l"
CHARGE_GROUPS = ("2", "3", "4")
RANDOM_SEED = 0
TEST_SIZE_TOTAL = 0.30          # 70 % train, 30 % validation + test
TEST_FRACTION_OF_TEMP = 1 / 3   # the 30 % are split into 20 % validation and 10 % test


def main():
    preprocess.run(
        TARGET,
        CHARGE_GROUPS,
        random_seed=RANDOM_SEED,
        test_size_total=TEST_SIZE_TOTAL,
        test_fraction_of_temp=TEST_FRACTION_OF_TEMP,
    )


if __name__ == "__main__":
    main()
