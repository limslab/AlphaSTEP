"""Step 05 - Train the AlphaPeptDeep baseline (AlphaCCSModel) for every charge state.

Purpose
-------
Train AlphaCCSModel of AlphaPeptDeep (package peptdeep) from scratch, without
pretrained weights, on the same training split as the main model, so that
both models can be compared on the same test peptides (step 06).

Inputs
------
CCS_D/intermediate_files/02_split_{train,test}_charge<g>.xlsx            Step 02 (also _val_ if USE_VAL_SPLIT_FOR_TRAINING)
CCS_D/intermediate_files/02_preprocessing_charge<g>.pkl                  Step 02

Outputs
-------
CCS_D/intermediate_files/05_peptdeep_model_charge<g>.pth (+ 4 files written by AlphaPeptDeep)
CCS_D/outputs/05_peptdeep_internal_test_charge<g>.xlsx   test predictions right after training
CCS_D/outputs/05_peptdeep_training_info_charge<g>.json   settings and test metrics

Usage
-----
python CCS_D/05_train_peptdeep_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root

from alphastep_rtccs.steps import train_peptdeep  # noqa: E402

# =============================================================================
# Configuration
# =============================================================================

TARGET = "ccs_d"
CHARGE_GROUPS = ("2", "3", "4")
RANDOM_SEED = 0
EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.0001
USE_VAL_SPLIT_FOR_TRAINING = False   # True: train on train + validation splits
FORBID_OVERWRITE_OLD_MODEL = True    # stop if model files of an earlier run exist


def main():
    train_peptdeep.run(
        TARGET,
        CHARGE_GROUPS,
        random_seed=RANDOM_SEED,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        use_val_split_for_training=USE_VAL_SPLIT_FOR_TRAINING,
        forbid_overwrite_old_model=FORBID_OVERWRITE_OLD_MODEL,
    )


if __name__ == "__main__":
    main()
