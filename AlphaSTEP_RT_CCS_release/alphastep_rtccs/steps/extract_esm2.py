"""Step 07 - Extract ESM2 residue features for the train/validation/test splits."""

import pandas as pd
import torch

from ..config import ensure_directories, normalize_charge_groups, require_file
from ..esm import extract_token_embeddings, load_esm_model, write_metadata
from ..paths import SPLITS, step02_paths, step07_paths
from ..sequences import load_preprocessing
from ..targets import get_target
from ..training import free_gpu_memory, set_global_seed


def extract_one_charge(spec, charge_group, tokenizer, model, model_source, device, batch_size):
    data_paths = step02_paths(spec, charge_group)
    paths = step07_paths(spec, charge_group)
    require_file(data_paths["preprocessing"], "Run step 02 first, with this charge state in CHARGE_GROUPS (or remove it from CHARGE_GROUPS here).")
    ensure_directories(paths["metadata"])
    max_length = int(load_preprocessing(data_paths["preprocessing"])["max_length"])
    print(f"  max sequence length: {max_length}", flush=True)

    hidden_size = None
    for split in SPLITS:
        split_file = data_paths[f"split_{split}"]
        require_file(split_file, "Run step 02 first, with this charge state in CHARGE_GROUPS (or remove it from CHARGE_GROUPS here).")
        df = pd.read_excel(split_file, engine="openpyxl")
        if "Sequence" not in df.columns:
            raise ValueError(f"{split_file} has no Sequence column. Columns: {list(df.columns)}")
        sequences = df["Sequence"].astype(str).str.strip().str.upper().values
        print(f"  extracting {split}: {len(sequences)} sequences", flush=True)
        hidden_size = extract_token_embeddings(
            sequences, max_length, paths[f"esm_{split}"], tokenizer, model, device, batch_size
        )
        print(f"  saved {paths[f'esm_{split}']}", flush=True)

    write_metadata(paths["metadata"], model_source, hidden_size, max_length)
    print(f"  saved {paths['metadata']}", flush=True)


def run(target, charge_groups, batch_size=16):
    set_global_seed(0)
    spec = get_target(target)
    charge_groups = normalize_charge_groups(charge_groups)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model, source = load_esm_model(device)
    print(f"ESM2 model: {source} (hidden size {model.config.hidden_size}) on {device}", flush=True)
    print(f"Batch size: {batch_size}", flush=True)

    for charge_group in charge_groups:
        print(f"\n=== ESM2 features for charge {charge_group}+ ===", flush=True)
        extract_one_charge(spec, charge_group, tokenizer, model, source, device, batch_size)

    del model
    free_gpu_memory()
    print("\nESM2 feature extraction finished.", flush=True)
