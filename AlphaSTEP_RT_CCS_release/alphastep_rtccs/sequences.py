"""Sequence encoding, padding masks, preprocessing metadata, and datasets."""

import pickle

# Import torch before scikit-learn to avoid DLL conflicts on Windows.
import torch
from torch.utils.data import Dataset

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from .config import normalize_charge_group

# =============================================================================
# Alphabet
# =============================================================================

PADDING_TOKEN = "*"
TARGET_TRANSFORM = "standard"

# A fixed alphabet keeps the one-hot channel order identical for every split,
# even if a residue does not occur in the training split.
AA_ALPHABET = list(PADDING_TOKEN + "ACDEFGHIKLMNPQRSTVWYUXOBZJ")

# Sequence strings treated as missing.
INVALID_SEQUENCES = ("", "NAN", "NONE")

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


def unknown_characters(sequences):
    """Return the sorted characters of ``sequences`` that are not in AA_ALPHABET."""
    used = set("".join(str(seq) for seq in sequences))
    return sorted(used - set(AA_ALPHABET))


def filter_by_charge(df, charge_group, charge_column="Charge"):
    """Return the rows of ``df`` whose charge equals ``charge_group``; raise if there are none."""
    charge_group = normalize_charge_group(charge_group)
    if charge_column not in df.columns:
        raise ValueError(f"Cannot filter by charge. Missing column: {charge_column}")
    charge = int(charge_group)
    filtered = df[pd.to_numeric(df[charge_column], errors="coerce") == charge].copy()
    if filtered.empty:
        raise ValueError(f"No rows found for Charge={charge}")
    return filtered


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
            },
            f,
        )


def load_preprocessing(path):
    """Load preprocessing metadata written by :func:`save_preprocessing`."""
    with open(path, "rb") as f:
        return pickle.load(f)


# =============================================================================
# Dataset
# =============================================================================


class PeptideDataset(Dataset):
    """One-hot sequences, standardized targets, padding masks, and optional ESM2
    features stored as .npy files.

    The arrays are memory-mapped on first access. Only the file names are sent
    to DataLoader worker processes, so large arrays are never copied into each
    worker (which would happen on Windows, where workers are spawned).
    """

    def __init__(self, x_file, y_file, mask_file=None, x_esm_file=None):
        self.files = {"x": x_file, "y": y_file, "mask": mask_file, "x_esm": x_esm_file}
        self._arrays = None
        self._length = int(np.load(x_file, mmap_mode="r").shape[0])

    def _load(self):
        if self._arrays is None:
            self._arrays = {
                name: None if path is None else np.load(path, mmap_mode="c")
                for name, path in self.files.items()
            }
        return self._arrays

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_arrays"] = None
        return state

    def __len__(self):
        return self._length

    def __getitem__(self, idx):
        arrays = self._load()
        sample = {
            "x_onehot": torch.from_numpy(np.asarray(arrays["x"][idx])).to(torch.float32),
            "y": torch.as_tensor(arrays["y"][idx], dtype=torch.float32),
        }
        if arrays["x_esm"] is not None:
            sample["x_esm"] = torch.from_numpy(np.asarray(arrays["x_esm"][idx])).to(torch.float32)
        if arrays["mask"] is not None:
            sample["padding_mask"] = torch.from_numpy(np.asarray(arrays["mask"][idx])).bool()
        return sample
