"""Step 03 - Train the main retention time model, one independent model per charge state.

Purpose
-------
Train the Transformer/CNN/BiLSTM regression model (alphastep_rtccs/model.py)
on the training split of step 02 with early stopping on the validation mean
relative error (val_rmae). The architecture is set in alphastep_rtccs/config.py.

Inputs
------
RT_D/intermediate_files/02_*_charge<g>.*                                 Step 02

Outputs
-------
RT_D/intermediate_files/checkpoints/03_main_model_charge<g>/*.ckpt       best model
RT_D/intermediate_files/03_best_checkpoint_charge<g>.txt                 path of the best model
RT_D/outputs/training_logs/03_training_log_charge<g>/version_*/metrics.csv  training curves

Usage
-----
python RT_D/03_train_main_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root

from alphastep_rtccs.steps import train_model  # noqa: E402

# =============================================================================
# Configuration
# =============================================================================

TARGET = "rt_d"
CHARGE_GROUPS = ("2", "3", "4")
RANDOM_SEED = 0
BATCH_SIZE = 128
NUM_WORKERS = 2                 # DataLoader worker processes
LEARNING_RATE = 0.0004
WEIGHT_DECAY = 1e-4
PATIENCE = 30                   # early stopping: epochs without improvement of val_rmae
MAX_EPOCHS = 5000
PRINT_EVERY_N_BATCHES = 50


def main():
    train_model.run(
        TARGET,
        CHARGE_GROUPS,
        use_esm=False,
        random_seed=RANDOM_SEED,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        print_every_n_batches=PRINT_EVERY_N_BATCHES,
    )


if __name__ == "__main__":
    main()
