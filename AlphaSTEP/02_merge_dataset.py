"""Step 02 - Merge the cleaned D and L peptides into one labeled dataset.

Purpose
-------
Combine the cleaned D and L peptides into a two-column table
(x = sequence, y = label with L=0 and D=1):
* duplicated sequences within a class keep only their first occurrence;
* sequences present in both classes are ambiguous and removed from both.

Inputs
------
intermediate_files/01_D_peptides_cleaned.xlsx   Step 01
intermediate_files/01_L_peptides_cleaned.xlsx   Step 01

Outputs
-------
intermediate_files/02_labeled_dataset.xlsx      Columns x, y (L rows first, then D rows)

Usage
-----
python 02_merge_dataset.py
"""

from pathlib import Path

import pandas as pd

from alphastep.config import ensure_directories
from alphastep.paths import step02_paths

# =============================================================================
# Configuration
# =============================================================================

SEQUENCE_COLUMN = "Sequence"

# =============================================================================
# Functions
# =============================================================================


def load_sequences(path):
    """Read the sequence column and return normalized, non-empty sequences."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    frame = pd.read_excel(path, usecols=[SEQUENCE_COLUMN])
    sequences = frame[SEQUENCE_COLUMN].astype(str).str.strip().str.upper()
    sequences = sequences[sequences != ""]
    return sequences.reset_index(drop=True)


def main():
    paths = step02_paths()
    ensure_directories(paths["dataset"])

    d_raw = load_sequences(paths["d_input"])
    l_raw = load_sequences(paths["l_input"])
    print(f"{paths['d_input']}: {len(d_raw)} rows", flush=True)
    print(f"{paths['l_input']}: {len(l_raw)} rows", flush=True)

    # Drop duplicated sequences within each class, keeping one copy.
    d_unique = d_raw.drop_duplicates(keep="first").reset_index(drop=True)
    l_unique = l_raw.drop_duplicates(keep="first").reset_index(drop=True)
    print(f"D duplicates removed: {len(d_raw) - len(d_unique)}", flush=True)
    print(f"L duplicates removed: {len(l_raw) - len(l_unique)}", flush=True)

    # Sequences appearing in both classes are ambiguous; remove them from both.
    overlap = set(d_unique).intersection(set(l_unique))
    d_final = d_unique[~d_unique.isin(overlap)].reset_index(drop=True)
    l_final = l_unique[~l_unique.isin(overlap)].reset_index(drop=True)
    print(f"Sequences found in both D and L (removed): {len(overlap)}", flush=True)

    dataset = pd.concat(
        [
            pd.DataFrame({"x": l_final, "y": 0}),
            pd.DataFrame({"x": d_final, "y": 1}),
        ],
        ignore_index=True,
    )
    dataset.to_excel(paths["dataset"], index=False, sheet_name="Dataset", engine="openpyxl")

    print(f"Wrote {paths['dataset']}: {len(dataset)} rows total", flush=True)
    print(f"Final L samples (y=0): {len(l_final)}", flush=True)
    print(f"Final D samples (y=1): {len(d_final)}", flush=True)


if __name__ == "__main__":
    main()
