"""Sequence encoding, padding masks, preprocessing metadata, and datasets."""

import pickle

# Import torch before scikit-learn to avoid DLL conflicts on Windows.
import torch
from torch.utils.data import Dataset

import numpy as np
from sklearn.preprocessing import OneHotEncoder

from .config import IMBALANCE_STRATEGY, normalize_charge_group

# =============================================================================
# Alphabet
# =============================================================================

PADDING_TOKEN = "*"
TARGET_TRANSFORM = "standard"

# A fixed alphabet keeps the one-hot channel order identical for every split,
# even if a residue does not occur in the training split.
AA_ALPHABET = list(PADDING_TOKEN + "ACDEFGHIKLMNPQRSTVWYUXOBZJ")

# Column-name aliases used to detect the sequence column in user tables.
SEQUENCE_COLUMN_ALIASES = ("sequence",)
FALLBACK_SEQUENCE_ALIASES = ("x", "sequence", "seq", "peptide", "peptidesequence")

# =============================================================================
# Column detection
# =============================================================================


def normalize_column_key(column_name):
    """Lower-case a column name and keep only alphanumeric characters."""
    return "".join(ch for ch in str(column_name).strip().lower() if ch.isalnum())


def find_sequence_column(df, fallback_to_first=False):
    """Return the name of the sequence column of ``df``.

    Matching order: (1) a column whose normalized name is "sequence";
    (2) a column named x, sequence, seq, peptide, or peptidesequence
    (case-insensitive); (3) the first column if ``fallback_to_first`` is True.
    Returns None if no column matches and no fallback is allowed.
    """
    normalized_aliases = {normalize_column_key(alias) for alias in SEQUENCE_COLUMN_ALIASES}
    for column in df.columns:
        if normalize_column_key(column) in normalized_aliases:
            return column

    lower_map = {str(column).strip().lower(): column for column in df.columns}
    for alias in FALLBACK_SEQUENCE_ALIASES:
        if alias in lower_map:
            return lower_map[alias]

    return df.columns[0] if fallback_to_first else None


# =============================================================================
# Encoding
# =============================================================================


def sequence_matrix(x, max_length, padding_token=PADDING_TOKEN):
    """Right-pad (or truncate) sequences to ``max_length`` and split them into characters."""
    padded_sequences = [str(seq).ljust(max_length, padding_token)[:max_length] for seq in x]
    return np.array([list(seq) for seq in padded_sequences])


def padding_mask(x, max_length):
    """Boolean mask of shape (N, max_length); True marks padding positions."""
    lengths = np.array([min(len(str(seq)), max_length) for seq in x])
    positions = np.arange(max_length)
    return positions[None, :] >= lengths[:, None]


def fit_sequence_encoder(x, max_length, padding_token=PADDING_TOKEN):
    """Fit a one-hot encoder on the fixed alphabet and encode ``x``."""
    sequences_array = sequence_matrix(x, max_length, padding_token)
    encoder = OneHotEncoder(
        categories=[AA_ALPHABET],
        sparse_output=False,
        dtype=np.float32,
        handle_unknown="ignore",
    )
    x_encoded = encoder.fit_transform(sequences_array.reshape(-1, 1))
    x_encoded = x_encoded.reshape(len(x), max_length, -1).astype(np.float32, copy=False)
    return x_encoded, encoder


def transform_sequences(x, encoder, max_length, padding_token=PADDING_TOKEN):
    """Encode sequences with an already fitted one-hot encoder; shape (N, max_length, channels)."""
    sequences_array = sequence_matrix(x, max_length, padding_token)
    x_encoded = encoder.transform(sequences_array.reshape(-1, 1))
    return x_encoded.reshape(len(x), max_length, -1).astype(np.float32, copy=False)


# =============================================================================
# Preprocessing metadata
# =============================================================================


def save_preprocessing(
    path,
    encoder,
    max_length,
    charge_group,
    target_name="Target",
    padding_token=PADDING_TOKEN,
    target_transform=TARGET_TRANSFORM,
    target_mean=0.0,
    target_std=1.0,
    use_esm=False,
    esm_model_name=None,
    esm_hidden_size=None,
    task_type="binary_classification",
    class_labels=None,
    imbalance_strategy=IMBALANCE_STRATEGY,
):
    """Pickle the fitted encoder together with the metadata needed for inference."""
    with open(path, "wb") as f:
        pickle.dump(
            {
                "encoder": encoder,
                "max_length": int(max_length),
                "charge_group": normalize_charge_group(charge_group),
                "target_name": str(target_name),
                "padding_token": padding_token,
                "target_transform": target_transform,
                "target_mean": float(target_mean),
                "target_std": float(target_std),
                "alphabet": AA_ALPHABET,
                "use_esm": bool(use_esm),
                "esm_model_name": esm_model_name,
                "esm_hidden_size": None if esm_hidden_size is None else int(esm_hidden_size),
                "task_type": str(task_type),
                "class_labels": {0: "L", 1: "D"} if class_labels is None else class_labels,
                "imbalance_strategy": str(imbalance_strategy),
            },
            f,
        )


def load_preprocessing(path):
    """Load preprocessing metadata written by :func:`save_preprocessing`."""
    with open(path, "rb") as f:
        preprocessing = pickle.load(f)

    old_keys = {"X_seq_predict_encoded", "X_num_predict_scaled"}
    if old_keys.intersection(preprocessing):
        raise RuntimeError(
            f"{path} was created by an obsolete preprocessing format. "
            "Run 03_preprocess_dataset.py again first."
        )
    if preprocessing.get("use_esm", False):
        raise RuntimeError(
            f"{path} was created with ESM settings by an older pipeline version. "
            "Run 03_preprocess_dataset.py again (ESM2 features are handled by steps 07_2-08_3)."
        )
    return preprocessing


# =============================================================================
# Dataset
# =============================================================================


class PeptideDataset(Dataset):
    """Memory-mapped one-hot sequences, labels, and padding masks saved as .npy files."""

    def __init__(self, x_file, y_file, mask_file=None):
        self.x = np.load(x_file, mmap_mode="c")
        self.y = np.load(y_file, mmap_mode="c")
        self.padding_mask = np.load(mask_file, mmap_mode="c") if mask_file is not None else None

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        sample = {
            "x_onehot": torch.from_numpy(np.asarray(self.x[idx])).to(torch.float32),
            "y": torch.as_tensor(self.y[idx], dtype=torch.float32),
        }
        if self.padding_mask is not None:
            sample["padding_mask"] = torch.from_numpy(np.asarray(self.padding_mask[idx])).bool()
        return sample
