"""Step 08 (optional) - Train the main retention time model with additional ESM2 features.

Purpose
-------
Same model and training procedure as step 03, but the ESM2 features of step
07 are projected to the residue-embedding size and added to the learned
one-hot residue embedding. ESM2 itself stays frozen.

Inputs
------
RT_L/intermediate_files/02_*_charge<g>.*                                 Step 02
RT_L/intermediate_files/07_esm2_{train,val}_charge<g>.npy               Step 07
RT_L/intermediate_files/07_esm2_metadata_charge<g>.json                  Step 07

Outputs
-------
RT_L/intermediate_files/checkpoints/08_esm2_model_charge<g>/*.ckpt
RT_L/intermediate_files/08_best_checkpoint_charge<g>.txt
RT_L/outputs/training_logs/08_training_log_charge<g>/version_*/metrics.csv

Usage
-----
python RT_L/08_train_esm2_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root

from alphastep_rtccs.steps import train_model  # noqa: E402

# =============================================================================
# Configuration
# =============================================================================

TARGET = "rt_l"
CHARGE_GROUPS = ("2", "3", "4")
RANDOM_SEED = 0
BATCH_SIZE = 64
NUM_WORKERS = 2
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 1e-4
ESM_DROPOUT = 0.10              # dropout after the ESM2 projection
PATIENCE = 30
MAX_EPOCHS = 5000
PRINT_EVERY_N_BATCHES = 50


def main():
    train_model.run(
        TARGET,
        CHARGE_GROUPS,
        use_esm=True,
        random_seed=RANDOM_SEED,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        esm_dropout=ESM_DROPOUT,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        print_every_n_batches=PRINT_EVERY_N_BATCHES,
    )


if __name__ == "__main__":
    main()
