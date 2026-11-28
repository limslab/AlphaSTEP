"""Project directories, global settings, and shared hyperparameters.

Edit the values in this file to change settings that apply to every step of
the pipeline. Step-specific settings are defined at the top of each script.
"""

from pathlib import Path

# =============================================================================
# Directories
# =============================================================================

# All paths are resolved relative to the repository root, so the scripts can
# be started from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"                       # raw input files
INTERMEDIATE_DIR = PROJECT_ROOT / "intermediate_files"  # files passed between steps
OUTPUT_DIR = PROJECT_ROOT / "outputs"                   # results for reporting

# =============================================================================
# Global settings
# =============================================================================

# Charge-group tag ("2", "3", or "4"). It is used only to name output files;
# the input data are NOT filtered by precursor charge.
CHARGE_GROUP = "2"

# Strategy for the imbalanced L/D classification data:
#   "weighted_loss"  BCEWithLogitsLoss with pos_weight = n_L / n_D.
#   "undersample_l"  Randomly remove L peptides from the training split only.
#   "none"           Leave the training split unchanged and unweighted.
IMBALANCE_STRATEGY = "weighted_loss"

RANDOM_SEED = 0

# =============================================================================
# Model and training hyperparameters shared by all training steps
# =============================================================================

MODEL_TAG = "compact_aa_tri_branch_v1"

MODEL_ARCHITECTURE = {
    "trans_d_model": 96,
    "trans_nhead": 8,
    "trans_dim_feedforward": 192,
    "trans_dropout": 0.20,
    "residue_embedding_size": 64,
    "cnn_out_channels": 64,
    "lstm_hidden_size": 96,
    "dense_hidden_size": 128,
    "dense_dropout": 0.15,
    "kernel_size1": 3,
    "kernel_size2": 5,
}

LEARNING_RATE = 0.0002
WEIGHT_DECAY = 1e-4
MONITOR_METRIC = "val_weighted_f1"
MONITOR_MODE = "max"
PATIENCE = 30
MAX_EPOCHS = 5000

# =============================================================================
# Helpers
# =============================================================================

VALID_CHARGE_GROUPS = ("2", "3", "4")
VALID_IMBALANCE_STRATEGIES = ("weighted_loss", "undersample_l", "none")


def normalize_charge_group(charge_group):
    """Convert inputs such as 2, "2", or "charge2" to the canonical string "2"."""
    value = str(charge_group).strip().lower()
    if value.startswith("charge"):
        value = value.replace("charge", "").replace("_", "").replace("-", "")
    if value not in VALID_CHARGE_GROUPS:
        raise ValueError(
            f"charge_group must be one of {', '.join(VALID_CHARGE_GROUPS)}, got {charge_group!r}"
        )
    return value


def current_charge_group():
    """Return the normalized global charge-group tag."""
    return normalize_charge_group(CHARGE_GROUP)


def ensure_directories(*paths):
    """Create the parent directory of each file path (or the path itself if it is a directory)."""
    for path in paths:
        path = Path(path)
        target = path if path.suffix == "" else path.parent
        target.mkdir(parents=True, exist_ok=True)
