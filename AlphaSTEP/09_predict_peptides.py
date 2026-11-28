"""Step 09 - Predict the D probability of new peptides with the final model.

Purpose
-------
Encode the peptides of INPUT_FILE with the step-07 encoder and score them with
the best step-07 checkpoint. D_probability = sigmoid(logit);
predicted_label = 1 (D) if D_probability >= 0.5, else 0 (L).

The sequence column is detected automatically (a column named "Sequence",
otherwise x / seq / peptide / peptidesequence, otherwise the first column).
If the input has a label column (y / label / target / peptidetype), it is
copied to the output as "true_label".

Inputs
------
data/peptides_to_predict.xlsx                       Peptides to score (default INPUT_FILE)
intermediate_files/07_preprocessing_charge<g>.pkl   Step 07
intermediate_files/07_best_checkpoint_charge<g>.txt Step 07

Outputs
-------
outputs/09_predictions_charge<g>.xlsx               Sequence (or x), predicted_label, D_probability [, true_label]

Usage
-----
python 09_predict_peptides.py
To score another table, change INPUT_FILE below (relative paths are resolved
against the repository root).
"""

from pathlib import Path

import torch

import numpy as np
import pandas as pd

from alphastep.config import PROJECT_ROOT, RANDOM_SEED, current_charge_group, ensure_directories
from alphastep.model import EnsembleClassifier, predict_in_batches, read_best_checkpoint
from alphastep.paths import step03_paths, step07_paths, step09_paths
from alphastep.sequences import (
    find_sequence_column,
    load_preprocessing,
    padding_mask,
    transform_sequences,
)
from alphastep.training import progress_factory, set_global_seed

# =============================================================================
# Configuration
# =============================================================================

CHARGE_GROUP = current_charge_group()
INPUT_FILE = step09_paths(CHARGE_GROUP)["input"]  # replace with any Excel file to score it
OUTPUT_FILE = step09_paths(CHARGE_GROUP)["predictions"]
BATCH_SIZE = 4096
LABEL_COLUMN_ALIASES = ("y", "label", "target", "peptidetype")

# =============================================================================
# Functions
# =============================================================================


def main():
    set_global_seed(RANDOM_SEED)
    # Relative paths are resolved against the repository root, as in steps 10 and 11.
    input_path = Path(INPUT_FILE)
    input_path = input_path if input_path.is_absolute() else PROJECT_ROOT / input_path
    output_file = Path(OUTPUT_FILE)
    output_file = output_file if output_file.is_absolute() else PROJECT_ROOT / output_file
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}. Add data/peptides_to_predict.xlsx "
            "or set INPUT_FILE to an existing Excel file."
        )

    model_paths = step07_paths(CHARGE_GROUP)
    preprocessing_path = model_paths["preprocessing"]
    source_preprocessing = step03_paths(CHARGE_GROUP)["preprocessing"]

    # Step 07 copies the step-03 encoder; fall back to the original if the copy is missing.
    if not Path(preprocessing_path).exists() and Path(source_preprocessing).exists():
        print(f"{preprocessing_path} not found; using {source_preprocessing}", flush=True)
        preprocessing_path = source_preprocessing

    missing = [str(p) for p in (preprocessing_path, model_paths["best_checkpoint"]) if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing screened-model outputs. Run 03 -> 06 -> 07 first:\n" + "\n".join(missing)
        )

    best_model_path = read_best_checkpoint(model_paths["checkpoint_dir"], model_paths["best_checkpoint"])
    print(f"Charge group: {CHARGE_GROUP}", flush=True)
    print(f"Input: {input_path}", flush=True)
    print(f"Preprocessing: {preprocessing_path}", flush=True)
    print(f"Checkpoint: {best_model_path}", flush=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    preprocessing = load_preprocessing(preprocessing_path)
    encoder = preprocessing["encoder"]
    max_length = int(preprocessing["max_length"])
    print(f"max_length (from preprocessing): {max_length}", flush=True)

    # ---- Read and clean the input table ----
    print(f"Reading {input_path} ...", flush=True)
    df_raw = pd.read_excel(input_path, sheet_name=0, header=0)
    df_raw = df_raw.dropna(how="all")
    print(f"  columns: {list(df_raw.columns)}  rows: {len(df_raw)}", flush=True)

    seq_col = find_sequence_column(df_raw, fallback_to_first=True)
    print(f"  sequence column detected: {seq_col!r}", flush=True)

    sequences = df_raw[seq_col].astype(str).str.strip().str.upper()
    mask_valid = sequences.notna() & (sequences != "") & (sequences != "NAN") & (sequences != "NONE")
    if not mask_valid.all():
        print(f"  removed empty sequences: {len(sequences)} -> {int(mask_valid.sum())}", flush=True)
        sequences = sequences[mask_valid].reset_index(drop=True)
        df_raw = df_raw.loc[mask_valid].reset_index(drop=True)
    else:
        sequences = sequences.reset_index(drop=True)

    print(f"  valid sequences: {len(sequences)}", flush=True)
    if len(sequences) == 0:
        raise ValueError(f"No valid sequences found in {input_path}.")

    print("  first 5 sequences:", flush=True)
    for s in sequences.head(5):
        print(f"    {s[:60]}", flush=True)

    # ---- Encode ----
    print("Encoding sequences ...", flush=True)
    x_encoded = transform_sequences(sequences.values.astype(str), encoder, max_length)
    mask = padding_mask(sequences.values.astype(str), max_length)
    print(f"  x_encoded: {x_encoded.shape}  mask: {mask.shape}", flush=True)

    # ---- Load the model ----
    print(f"Loading model from {best_model_path} ...", flush=True)
    model = EnsembleClassifier.load_from_checkpoint(best_model_path, map_location=device)
    model.to(device)
    model.eval()

    # ---- Predict logits in batches ----
    print("Predicting ...", flush=True)
    logits = predict_in_batches(
        model,
        x_encoded,
        padding_mask=mask,
        batch_size=BATCH_SIZE,
        progress=progress_factory("predict"),
    )
    logits = np.asarray(logits, dtype=np.float64).flatten()
    if len(logits) != len(sequences):
        raise RuntimeError(f"Prediction count mismatch: logits={len(logits)} vs sequences={len(sequences)}")

    # Clipping only prevents overflow in np.exp for extreme logits.
    d_probability = 1.0 / (1.0 + np.exp(-np.clip(logits, -709.0, 709.0)))
    # sigmoid(logit) >= 0.5 is equivalent to logit >= 0.
    predicted_label = (d_probability >= 0.5).astype(int)

    # ---- Assemble the output table ----
    # Keep the column name "x" if the input used it, otherwise use "Sequence".
    out_seq_col = "x" if str(seq_col).strip().lower() == "x" else "Sequence"
    result = pd.DataFrame({
        out_seq_col: sequences.values,
        "predicted_label": predicted_label,
        "D_probability": d_probability,
    })

    # Copy a true-label column, if present, for comparison.
    lower_cols = {str(c).strip().lower(): c for c in df_raw.columns}
    true_col = None
    for alias in LABEL_COLUMN_ALIASES:
        if alias in lower_cols:
            true_col = lower_cols[alias]
            break
    if true_col is not None:
        try:
            true_vals = pd.to_numeric(df_raw[true_col], errors="coerce")
            if len(true_vals) == len(result) and true_vals.notna().any():
                result["true_label"] = true_vals.astype("Int64").values
                print(f"  label column {true_col!r} detected; added as true_label", flush=True)
        except Exception:
            pass

    n_pos = int((predicted_label == 1).sum())
    n_neg = int((predicted_label == 0).sum())
    print(f"Prediction complete: total={len(result)}  pred=1:{n_pos}  pred=0:{n_neg}", flush=True)
    print(
        f"D_probability range: [{float(d_probability.min()):.4f}, "
        f"{float(d_probability.max()):.4f}]  mean {float(d_probability.mean()):.4f}",
        flush=True,
    )

    # ---- Save ----
    ensure_directories(output_file)
    result.to_excel(output_file, index=False, engine="openpyxl")
    print(f"Saved {output_file}  (columns: {list(result.columns)})", flush=True)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
