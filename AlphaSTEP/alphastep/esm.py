"""ESM2 feature extraction and the ESM2-based model variants (steps 07_2-08_3).

The pretrained protein language model ESM2 (35M parameters, 480 features per
residue) is used as a frozen feature extractor: every peptide is passed once
through ESM2 and the per-residue embeddings of the last layer are stored.
ESM2 itself is never trained.

* Steps 07_2/08_2 add these embeddings to the one-hot residue embedding of the
  existing Transformer/CNN/BiLSTM ensemble (``EnsembleClassifier`` with
  ``esm_feature_size``).
* Steps 07_3/08_3 average the embeddings over the residues of each peptide and
  classify the 480-dimensional vector with a small fully connected network
  (:class:`EsmMlpClassifier`).
"""

import os
from pathlib import Path

# Import torch before scikit-learn to avoid DLL conflicts on Windows.
import torch
import torch.nn as nn
from torch.utils.data import Dataset

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT
from .model import EnsembleClassifier
from .sequences import PeptideDataset

# =============================================================================
# ESM2 model
# =============================================================================

# Hugging Face model id; downloaded automatically on first use.
ESM_MODEL_ID = "facebook/esm2_t12_35M_UR50D"
# A local copy in this directory is used instead of downloading, if present.
ESM_LOCAL_DIR = PROJECT_ROOT / "models" / "esm2_t12_35M_UR50D"
ESM_FEATURE_DTYPE = np.float16  # halves disk space; the models convert to float32


def esm_model_source():
    """Return the local ESM2 directory if it exists, otherwise the Hugging Face model id."""
    return str(ESM_LOCAL_DIR) if ESM_LOCAL_DIR.exists() else ESM_MODEL_ID


def load_esm_model(device):
    """Load the frozen ESM2 tokenizer and model."""
    try:
        from transformers import AutoTokenizer, EsmModel
    except ImportError as exc:
        raise ImportError("ESM2 feature extraction requires the 'transformers' package.") from exc

    source = esm_model_source()
    local = Path(source).exists()
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=local)
    model = EsmModel.from_pretrained(source, local_files_only=local, add_pooling_layer=False)
    model.eval()
    model.to(device)
    return tokenizer, model, source


def extract_residue_embeddings(sequences, padding_mask, output_file, tokenizer, model, device, batch_size):
    """Write the last-layer ESM2 embedding of every residue to ``output_file``.

    Shape (N, max_length, hidden_size). Positions 1..L of the ESM2 token
    sequence (after the <cls> start token) are the residues; the <eos> token
    and padding positions (``padding_mask`` True) are set to zero.
    """
    n, max_length = padding_mask.shape
    hidden_size = int(model.config.hidden_size)
    tmp_file = Path(str(output_file) + ".partial.npy")
    out = np.lib.format.open_memmap(tmp_file, mode="w+", dtype=ESM_FEATURE_DTYPE, shape=(n, max_length, hidden_size))

    with torch.inference_mode():
        for start in range(0, n, batch_size):
            batch = [str(seq) for seq in sequences[start : start + batch_size]]
            tokens = tokenizer(
                batch,
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=max_length + 2,  # + <cls> and <eos>
            )
            # The tokenizer merges runs of unknown characters into one <unk> token, which would
            # shift all later residues; require exactly one token per residue (+ <cls>, <eos>).
            token_counts = tokens["attention_mask"].sum(dim=1).tolist()
            for seq, count in zip(batch, token_counts):
                if count != len(seq) + 2:
                    raise ValueError(f"ESM2 tokenization does not give one token per residue for {seq!r}.")
            tokens = {key: value.to(device) for key, value in tokens.items()}
            hidden = model(**tokens).last_hidden_state[:, 1 : 1 + max_length, :]
            valid = ~torch.from_numpy(np.array(padding_mask[start : start + len(batch)], dtype=bool)).to(device)
            hidden = hidden * valid.unsqueeze(-1).to(hidden.dtype)
            out[start : start + len(batch)] = hidden.float().cpu().numpy().astype(ESM_FEATURE_DTYPE)
            done = start + len(batch)
            if done == n or (start // batch_size) % 20 == 0:
                print(f"    {done}/{n} sequences", flush=True)

    out.flush()
    del out
    os.replace(tmp_file, output_file)
    return hidden_size


def ensure_esm_features(data_paths, feature_paths, batch_size=1024):
    """Extract ESM2 residue embeddings for the train/val/test splits unless they are up to date.

    Existing feature files are reused only if they are newer than the step-06
    sequence table and padding mask of the same split (i.e. step 06 has not
    been rerun since the extraction).

    ``data_paths``: step-06 paths (sequence tables and padding masks).
    ``feature_paths``: dict with keys ``esm_train``, ``esm_val``, ``esm_test``.
    """

    def up_to_date(split):
        feature_file = Path(feature_paths[f"esm_{split}"])
        if not feature_file.exists():
            return False
        sources = (data_paths[f"split_{split}"], data_paths[f"mask_{split}"])
        return all(feature_file.stat().st_mtime >= Path(p).stat().st_mtime for p in sources)

    missing = [split for split in ("train", "val", "test") if not up_to_date(split)]
    if not missing:
        print("ESM2 residue features are up to date; reusing them.", flush=True)
        return

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tokenizer, model, source = load_esm_model(device)
    print(f"ESM2 model: {source} (hidden size {model.config.hidden_size}) on {device}", flush=True)
    for split in missing:
        table = pd.read_excel(data_paths[f"split_{split}"])
        sequences = table["Sequence"].astype(str).str.strip().str.upper().to_numpy()
        padding_mask = np.load(data_paths[f"mask_{split}"], mmap_mode="r")
        if len(sequences) != len(padding_mask):
            raise ValueError(f"{split}: {len(sequences)} sequences but {len(padding_mask)} padding-mask rows.")
        lengths = (~np.asarray(padding_mask)).sum(axis=1)
        if not np.array_equal(lengths, np.minimum([len(s) for s in sequences], padding_mask.shape[1])):
            raise ValueError(f"{split}: sequence lengths do not match the padding mask.")
        print(f"  extracting {split}: {len(sequences)} sequences", flush=True)
        extract_residue_embeddings(
            sequences, padding_mask, feature_paths[f"esm_{split}"], tokenizer, model, device, batch_size
        )
        print(f"  saved {feature_paths[f'esm_{split}']}", flush=True)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def mean_pool_features(esm_file, mask_file, chunk_size=8192):
    """Average the ESM2 residue embeddings over the non-padding positions of each peptide."""
    esm = np.load(esm_file, mmap_mode="r")
    mask = np.load(mask_file, mmap_mode="r")
    pooled = np.empty((esm.shape[0], esm.shape[2]), dtype=np.float32)
    for start in range(0, len(esm), chunk_size):
        values = np.asarray(esm[start : start + chunk_size], dtype=np.float32)
        valid = ~np.asarray(mask[start : start + chunk_size]).astype(bool)
        counts = np.maximum(valid.sum(axis=1, keepdims=True), 1)
        pooled[start : start + chunk_size] = (values * valid[:, :, None]).sum(axis=1) / counts
    return pooled


# =============================================================================
# Datasets
# =============================================================================


class PeptideEsmDataset(PeptideDataset):
    """:class:`PeptideDataset` plus the memory-mapped ESM2 residue embeddings.

    The ESM2 file (several GB) is opened lazily in each process. Pickling the
    dataset for DataLoader workers (Windows) therefore transfers only the file
    path, not a copy of the array.
    """

    def __init__(self, x_file, y_file, mask_file, esm_file):
        super().__init__(x_file, y_file, mask_file)
        self.esm_file = str(esm_file)
        self._x_esm = None
        esm_shape = np.load(self.esm_file, mmap_mode="r").shape
        if esm_shape[:2] != self.x.shape[:2]:
            raise ValueError(f"ESM2 features {esm_shape} do not match one-hot data {self.x.shape}.")

    @property
    def x_esm(self):
        if self._x_esm is None:
            self._x_esm = np.load(self.esm_file, mmap_mode="r")
        return self._x_esm

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_x_esm"] = None
        return state

    def __getitem__(self, idx):
        sample = super().__getitem__(idx)
        sample["x_esm"] = torch.from_numpy(np.asarray(self.x_esm[idx], dtype=np.float32))
        return sample


class PooledFeatureDataset(Dataset):
    """In-memory (features, label) pairs for :class:`EsmMlpClassifier`."""

    def __init__(self, features, labels):
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.labels = torch.as_tensor(np.asarray(labels), dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


# =============================================================================
# Fully connected classifier on mean-pooled ESM2 features
# =============================================================================


class EsmMlpClassifier(EnsembleClassifier):
    """Fully connected network on the mean-pooled ESM2 embedding of a peptide.

    standardize -> Linear(480, 256) -> GELU -> Dropout -> Linear(256, 128)
    -> GELU -> Dropout -> Linear(128, 1). The loss (weighted BCE), metrics,
    optimizer, learning-rate schedule, and logging are inherited unchanged
    from :class:`EnsembleClassifier`, so the two models are trained the same
    way. Features are standardized with the mean and standard deviation of
    the training split, which are stored in the checkpoint.
    """

    def __init__(
        self,
        input_size,
        learning_rate,
        weight_decay,
        hidden_sizes=(256, 128),
        dropout=0.15,
        pos_weight=None,
    ):
        # Skip EnsembleClassifier.__init__ (which builds the ensemble layers). Using super()
        # here also lets Lightning's save_hyperparameters() find the arguments above.
        super(EnsembleClassifier, self).__init__()
        self.save_hyperparameters()

        layers = []
        previous = int(input_size)
        for size in hidden_sizes:
            layers += [nn.Linear(previous, int(size)), nn.GELU(), nn.Dropout(dropout)]
            previous = int(size)
        layers.append(nn.Linear(previous, 1))
        self.network = nn.Sequential(*layers)

        self.register_buffer("feature_mean", torch.zeros(int(input_size)))
        self.register_buffer("feature_std", torch.ones(int(input_size)))
        pos_weight_tensor = None
        if pos_weight is not None:
            pos_weight_tensor = torch.tensor(float(pos_weight), dtype=torch.float32)
        self.register_buffer("pos_weight", pos_weight_tensor, persistent=False)

    def set_feature_scaling(self, features):
        """Store the per-feature mean and standard deviation of the training features."""
        features = np.asarray(features, dtype=np.float64)
        self.feature_mean.copy_(torch.as_tensor(features.mean(axis=0), dtype=torch.float32))
        self.feature_std.copy_(torch.as_tensor(np.maximum(features.std(axis=0), 1e-6), dtype=torch.float32))

    def forward(self, x, x_esm=None, padding_mask=None):
        # Signature kept compatible with EnsembleClassifier; x is the pooled feature vector.
        return self.network((x - self.feature_mean) / self.feature_std)
