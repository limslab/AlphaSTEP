"""ESM2 residue features for the optional ESM2-augmented model (steps 07-09).

The pretrained protein language model ESM2 (35M parameters, 480 features per
residue) is used as a frozen feature extractor: every peptide is passed once
through ESM2 and the last-layer embedding of every token position is stored.
ESM2 itself is never trained. Step 08 projects these embeddings and adds
them to the learned one-hot residue embedding of the main model.
"""

import json
import os
from pathlib import Path

# Import torch before scikit-learn to avoid DLL conflicts on Windows.
import torch

import numpy as np

from .config import ESM_LOCAL_DIR

# Hugging Face model id; downloaded automatically on first use unless a local
# copy exists in models/esm2_t12_35M_UR50D (see README).
ESM_MODEL_ID = "facebook/esm2_t12_35M_UR50D"
ESM_FEATURE_DTYPE = np.float16  # halves disk space; the model converts to float32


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


def extract_token_embeddings(sequences, max_length, output_file, tokenizer, model, device, batch_size):
    """Write the last-layer ESM2 embeddings of every peptide to ``output_file``.

    Array shape (N, max_length, hidden_size), float16. Position i holds the
    ESM2 output of token i + 1, i.e. residue i + 1 (the <cls> start token is
    skipped). For peptides shorter than ``max_length`` the position after the
    last residue holds the <eos> token and the remaining positions are zero.
    (The main model sets all padding positions, including <eos>, to zero.)
    The array is written through a memory map, so it never has to fit in RAM.
    """
    n = len(sequences)
    hidden_size = int(model.config.hidden_size)
    tmp_file = Path(str(output_file) + ".partial.npy")
    out = np.lib.format.open_memmap(
        tmp_file, mode="w+", dtype=ESM_FEATURE_DTYPE, shape=(n, max_length, hidden_size)
    )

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
            # The tokenizer merges runs of unknown characters into one <unk> token,
            # which would shift all later residues; require one token per residue.
            token_counts = tokens["attention_mask"].sum(dim=1).tolist()
            for seq, count in zip(batch, token_counts):
                if count != min(len(seq), max_length) + 2:
                    raise ValueError(
                        f"ESM2 tokenization does not give one token per residue for {seq!r}."
                    )
            tokens = {key: value.to(device) for key, value in tokens.items()}
            outputs = model(**tokens)
            token_embeddings = outputs.last_hidden_state[:, 1 : 1 + max_length, :]
            token_mask = tokens["attention_mask"][:, 1 : 1 + max_length].unsqueeze(-1)
            token_embeddings = token_embeddings * token_mask
            out[start : start + len(batch)] = (
                token_embeddings.detach().cpu().numpy().astype(ESM_FEATURE_DTYPE)
            )
            done = start + len(batch)
            if done == n or (start // batch_size) % 500 == 0:
                print(f"    {done}/{n} sequences", flush=True)

    out.flush()
    del out
    os.replace(tmp_file, output_file)
    return hidden_size


def write_metadata(path, model_source, hidden_size, max_length):
    """Save the ESM2 model name, hidden size, and sequence length used by step 07."""
    Path(path).write_text(
        json.dumps(
            {
                "esm_model": ESM_MODEL_ID,
                "loaded_from_local_copy": Path(model_source).exists(),
                "esm_hidden_size": int(hidden_size),
                "max_length": int(max_length),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def read_metadata(path):
    """Load the metadata written by :func:`write_metadata`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_features_current(feature_files, source_files):
    """Raise if an ESM2 feature file is missing or older than the step-02 files it was built from."""
    newest_source = max(Path(p).stat().st_mtime for p in source_files)
    for feature_file in feature_files:
        feature_file = Path(feature_file)
        if not feature_file.exists():
            raise FileNotFoundError(f"Cannot find {feature_file}\nRun step 07 first, with this charge state in CHARGE_GROUPS.")
        if feature_file.stat().st_mtime < newest_source:
            raise RuntimeError(
                f"{feature_file} is older than the step-02 splits; step 02 was rerun "
                "after the ESM2 features were extracted. Run step 07 again."
            )
