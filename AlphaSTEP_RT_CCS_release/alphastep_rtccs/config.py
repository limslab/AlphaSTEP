"""Project directories and settings shared by all steps.

Step-specific settings (batch size, learning rate, number of epochs, ...) are
defined at the top of each step script in RT_D/, RT_L/, CCS_D/, and CCS_L/.
"""

from pathlib import Path

# =============================================================================
# Directories
# =============================================================================

# All paths are resolved relative to the repository root, so the scripts can
# be started from any working directory.
REPO_ROOT = Path(__file__).resolve().parent.parent

# Optional local copy of the ESM2 model loaded by step 07 (see README).
ESM_LOCAL_DIR = REPO_ROOT / "models" / "esm2_t12_35M_UR50D"

# =============================================================================
# Charge states
# =============================================================================

# One independent model is trained for each precursor charge state. The charge
# is used only to split the data; it is not an input feature of the main model.
VALID_CHARGE_GROUPS = ("2", "3", "4")

# =============================================================================
# Architecture of the main model (steps 03 and 08)
# =============================================================================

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

# Weights of the two terms of the training loss (relative MAE + SmoothL1).
RMAE_LOSS_WEIGHT = 0.8
SMOOTH_L1_LOSS_WEIGHT = 0.2

# Validation metric used for early stopping and checkpoint selection (mean
# relative absolute error; lower is better). The learning-rate scheduler
# (model.py) and the checkpoint file names use val_rmae directly.
MONITOR_METRIC = "val_rmae"

# =============================================================================
# Helpers
# =============================================================================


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


def normalize_charge_groups(charge_groups):
    """Normalize a sequence of charge groups and check that it is not empty."""
    groups = tuple(normalize_charge_group(group) for group in charge_groups)
    if not groups:
        raise ValueError("CHARGE_GROUPS must contain at least one of 2, 3, 4.")
    return groups


def ensure_directories(*paths):
    """Create the parent directory of each file path (or the path itself if it is a directory)."""
    for path in paths:
        path = Path(path)
        target = path if path.suffix == "" else path.parent
        target.mkdir(parents=True, exist_ok=True)


def require_file(path, hint):
    """Raise FileNotFoundError with a hint if ``path`` does not exist."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Cannot find {path}\n{hint}")
