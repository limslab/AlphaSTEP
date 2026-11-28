"""Step 03 - Split the labeled dataset and one-hot encode the sequences.

Purpose
-------
* Clean the labeled dataset (normalize sequences, validate 0/1 labels).
* Stratified split into train / validation / test = 70% / 20% / 10%.
* Optionally undersample L peptides in the training split
  (only if IMBALANCE_STRATEGY == "undersample_l" in alphastep/config.py).
* One-hot encode every split with a fixed amino-acid alphabet; sequences are
  right-padded to the longest sequence, and a boolean padding mask is saved.
* Save the fitted encoder and metadata for all later steps.

Inputs
------
intermediate_files/02_labeled_dataset.xlsx           Step 02 (columns x, y)

Outputs (all in intermediate_files/)
-------
03_x_{train,val,test}_charge<g>.npy                   One-hot arrays (N, max_length, 27)
03_y_{train,val,test}_charge<g>.npy                   Labels (0=L, 1=D)
03_padding_mask_{train,val,test}_charge<g>.npy        True at padding positions
03_split_{train,val,test}_charge<g>.xlsx              Sequences of each split
03_x_all_charge<g>.npy, 03_y_all_charge<g>.npy        Whole dataset, encoded
03_preprocessing_charge<g>.pkl                        Encoder and metadata
03_example_encoding_charge<g>.txt                     Encoding of the first training sequence
03_one_hot_mapping_charge<g>.txt                      Character -> one-hot vector table

Usage
-----
python 03_preprocess_dataset.py
"""

# Import torch (via alphastep) before scikit-learn to avoid DLL conflicts on Windows.
from alphastep.config import (
    IMBALANCE_STRATEGY,
    RANDOM_SEED,
    VALID_IMBALANCE_STRATEGIES,
    current_charge_group,
    ensure_directories,
)
from alphastep.paths import step03_paths
from alphastep.sequences import (
    AA_ALPHABET,
    fit_sequence_encoder,
    padding_mask,
    save_preprocessing,
    transform_sequences,
)
from alphastep.training import set_global_seed

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# =============================================================================
# Configuration
# =============================================================================

TEST_SIZE_TOTAL = 0.30          # 70% train, 30% temporary hold-out
TEST_FRACTION_OF_TEMP = 1 / 3   # hold-out 30% -> 20% validation + 10% test
FULL_DATASET_BATCH_SIZE = 8192  # rows encoded per chunk for the whole-dataset array

# =============================================================================
# Functions
# =============================================================================


def clean_training_dataframe(df):
    """Keep columns x/y, normalize sequences, and check that labels are 0 or 1."""
    df = df.copy()
    required_columns = {"x", "y"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset must contain exactly the input columns x and y. "
            f"Missing columns: {sorted(missing_columns)}; found: {list(df.columns)}"
        )

    df = df.loc[:, ["x", "y"]].rename(columns={"x": "Sequence"})

    df["Sequence"] = df["Sequence"].astype(str).str.strip().str.upper()
    df["y"] = pd.to_numeric(df["y"], errors="coerce")

    before = len(df)
    df = df.dropna(subset=["Sequence", "y"]).copy()
    df = df[~df["Sequence"].isin(["", "NAN", "NONE"])].copy()

    invalid_labels = ~df["y"].isin([0, 1])
    if invalid_labels.any():
        bad_labels = sorted(df.loc[invalid_labels, "y"].unique().tolist())
        raise ValueError(f"Column y may contain only binary labels 0 and 1; found: {bad_labels}")
    df["y"] = df["y"].astype(np.int64)

    after = len(df)
    if after < before:
        print(f"Removed invalid rows: {before - after}", flush=True)

    allowed = set(AA_ALPHABET)
    used_chars = set("".join(df["Sequence"].astype(str).tolist()))
    unknown_chars = sorted(used_chars - allowed)
    if unknown_chars:
        print(
            "Warning: these characters are not in AA_ALPHABET and will be encoded as all-zero: "
            + ", ".join(repr(c) for c in unknown_chars),
            flush=True,
        )

    return df.reset_index(drop=True)


def undersample_l_train_split(train_df, random_seed):
    """Randomly reduce the L peptides of the training split to the number of D peptides."""
    l_df = train_df[train_df["y"] == 0]
    d_df = train_df[train_df["y"] == 1]
    if l_df.empty or d_df.empty:
        raise ValueError("Cannot undersample: training split must contain both L and D peptides.")
    if len(l_df) <= len(d_df):
        return train_df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    sampled_l_df = l_df.sample(n=len(d_df), random_state=random_seed)
    return (
        pd.concat([sampled_l_df, d_df], axis=0)
        .sample(frac=1.0, random_state=random_seed)
        .reset_index(drop=True)
    )


def split_table(split_df, charge_group):
    """Sequence table of one split in the format read by later steps."""
    return pd.DataFrame(
        {
            "Sequence": split_df["Sequence"].values,
            "Charge": int(charge_group),
            "Label": split_df["y"].values,
            "PeptideType": np.where(split_df["y"].values == 0, "L", "D"),
        }
    )


def save_split_info(paths, charge_group, train_df, val_df, test_df):
    """Save the sequences of the train/validation/test splits as Excel files."""
    split_table(train_df, charge_group).to_excel(paths["split_train"], index=False)
    split_table(val_df, charge_group).to_excel(paths["split_val"], index=False)
    split_table(test_df, charge_group).to_excel(paths["split_test"], index=False)

    print("Saved original split files:", flush=True)
    print(f"  {paths['split_train']}", flush=True)
    print(f"  {paths['split_val']}", flush=True)
    print(f"  {paths['split_test']}", flush=True)


def save_full_dataset_arrays(paths, x_sequences, y_values, encoder, max_length):
    """Encode the whole dataset in chunks into a memory-mapped .npy file."""
    n_categories = len(encoder.categories_[0])

    x_memmap = np.lib.format.open_memmap(
        paths["x_all"],
        mode="w+",
        dtype=np.float32,
        shape=(len(x_sequences), max_length, n_categories),
    )
    try:
        for start in range(0, len(x_sequences), FULL_DATASET_BATCH_SIZE):
            end = min(start + FULL_DATASET_BATCH_SIZE, len(x_sequences))
            x_memmap[start:end] = transform_sequences(
                x_sequences[start:end],
                encoder,
                max_length,
            )
        x_memmap.flush()
    finally:
        del x_memmap

    np.save(paths["y_all"], y_values.astype(np.float32, copy=False))


def print_class_counts(title, labels):
    print(title, flush=True)
    print(
        pd.Series(labels).value_counts().sort_index().rename(index={0.0: "L", 1.0: "D"}).to_string(),
        flush=True,
    )


def main():
    set_global_seed(RANDOM_SEED)

    charge_group = current_charge_group()
    paths = step03_paths(charge_group)
    ensure_directories(paths["x_train"])

    print(f"Reading labeled dataset from {paths['dataset']}", flush=True)
    df_train = pd.read_excel(
        paths["dataset"],
        sheet_name=0,
        header=0,
        usecols=["x", "y"],
    )
    original_rows = len(df_train)

    df_train = clean_training_dataframe(df_train)
    cleaned_rows = len(df_train)

    print(f"Output group identifier: charge{charge_group} (not used to filter the dataset)", flush=True)
    print(f"Rows before cleaning: {original_rows}", flush=True)
    print(f"Rows after cleaning: {cleaned_rows}", flush=True)
    print("Label mapping: 0=L peptide, 1=D peptide", flush=True)
    print(f"Imbalance strategy: {IMBALANCE_STRATEGY}", flush=True)
    print("Class counts after dataset cleaning:", flush=True)
    print(df_train["y"].value_counts().sort_index().rename(index={0: "L", 1: "D"}).to_string(), flush=True)
    print("Training data head used by the model:", flush=True)
    print(
        df_train[["Sequence", "y"]]
        .rename(columns={"y": "Label"})
        .head()
        .to_string(index=False),
        flush=True,
    )

    if len(df_train) < 10:
        raise ValueError(
            f"Too few rows in the dataset: {len(df_train)}. "
            "Need at least 10 rows for a train/val/test split."
        )

    # Split the DataFrame (not separate arrays) so sequences and labels stay aligned.
    train_df, temp_df = train_test_split(
        df_train,
        test_size=TEST_SIZE_TOTAL,
        random_state=RANDOM_SEED,
        shuffle=True,
        stratify=df_train["y"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=TEST_FRACTION_OF_TEMP,
        random_state=RANDOM_SEED,
        shuffle=True,
        stratify=temp_df["y"],
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    if IMBALANCE_STRATEGY not in VALID_IMBALANCE_STRATEGIES:
        raise ValueError(f"IMBALANCE_STRATEGY must be one of {VALID_IMBALANCE_STRATEGIES}.")
    if IMBALANCE_STRATEGY == "undersample_l":
        before_undersample = len(train_df)
        train_df = undersample_l_train_split(train_df, RANDOM_SEED)
        print(
            f"Undersampled L peptides in train split: {before_undersample} -> {len(train_df)} rows",
            flush=True,
        )

    save_split_info(paths, charge_group, train_df, val_df, test_df)

    x_seq_train = train_df["Sequence"].values.astype(str)
    x_seq_val = val_df["Sequence"].values.astype(str)
    x_seq_test = test_df["Sequence"].values.astype(str)
    x_seq_dataset = df_train["Sequence"].values.astype(str)

    y_train = train_df["y"].values.astype(np.float32)
    y_val = val_df["y"].values.astype(np.float32)
    y_test = test_df["y"].values.astype(np.float32)
    y_dataset = df_train["y"].values.astype(np.float32)

    # Pad to the longest sequence of all splits so no sequence is truncated.
    max_length = max(
        max(len(seq) for seq in x_seq_train),
        max(len(seq) for seq in x_seq_val),
        max(len(seq) for seq in x_seq_test),
    )
    print(f"Max sequence length: {max_length}", flush=True)
    print_class_counts("Train split class counts:", y_train)
    print_class_counts("Validation split class counts:", y_val)
    print_class_counts("Test split class counts:", y_test)

    print("Fitting one-hot encoder and encoding train split", flush=True)
    x_train_encoded, encoder = fit_sequence_encoder(x_seq_train, max_length)

    print("Encoding validation split", flush=True)
    x_val_encoded = transform_sequences(x_seq_val, encoder, max_length)

    print("Encoding test split", flush=True)
    x_test_encoded = transform_sequences(x_seq_test, encoder, max_length)

    print("Encoding complete dataset", flush=True)
    save_full_dataset_arrays(paths, x_seq_dataset, y_dataset, encoder, max_length)

    mask_train = padding_mask(x_seq_train, max_length)
    mask_val = padding_mask(x_seq_val, max_length)
    mask_test = padding_mask(x_seq_test, max_length)

    np.save(paths["x_train"], x_train_encoded)
    np.save(paths["y_train"], y_train)
    np.save(paths["mask_train"], mask_train)

    np.save(paths["x_val"], x_val_encoded)
    np.save(paths["y_val"], y_val)
    np.save(paths["mask_val"], mask_val)

    np.save(paths["x_test"], x_test_encoded)
    np.save(paths["y_test"], y_test)
    np.save(paths["mask_test"], mask_test)

    save_preprocessing(
        paths["preprocessing"],
        encoder,
        max_length,
        charge_group,
        target_name="PeptideType",
        target_transform="none",
        target_mean=0.0,
        target_std=1.0,
        use_esm=False,
        task_type="binary_classification",
        class_labels={0: "L", 1: "D"},
        imbalance_strategy=IMBALANCE_STRATEGY,
    )

    np.savetxt(paths["example_encoding"], x_train_encoded[0])

    with open(paths["one_hot_mapping"], "w", encoding="utf-8") as f:
        categories = encoder.categories_[0]
        n_categories = len(categories)

        f.write(f"Total categories: {n_categories}\n")
        f.write("Character to One-Hot Mapping:\n")

        for i, char in enumerate(categories):
            one_hot_vector = np.zeros(n_categories, dtype=int)
            one_hot_vector[i] = 1
            line = f"'{char}': {one_hot_vector}\n"
            f.write(line)
            print(line.rstrip(), flush=True)

    print("Saved preprocessing outputs:", flush=True)
    for split, x_encoded, y_values, mask in (
        ("train", x_train_encoded, y_train, mask_train),
        ("val", x_val_encoded, y_val, mask_val),
        ("test", x_test_encoded, y_test, mask_test),
    ):
        print(f"  {paths[f'x_{split}']}: {x_encoded.shape}", flush=True)
        print(f"  {paths[f'y_{split}']}: {y_values.shape}", flush=True)
        print(f"  {paths[f'mask_{split}']}: {mask.shape}", flush=True)

    print(f"  {paths['x_all']}: ({len(x_seq_dataset)}, {max_length}, {len(encoder.categories_[0])})", flush=True)
    print(f"  {paths['y_all']}: {y_dataset.shape}", flush=True)
    print(f"  {paths['preprocessing']}", flush=True)
    print(f"  {paths['example_encoding']}", flush=True)
    print(f"  {paths['one_hot_mapping']}", flush=True)

    print(f"Train samples: {len(x_seq_train)}", flush=True)
    print(f"Validation samples: {len(x_seq_val)}", flush=True)
    print(f"Test samples: {len(x_seq_test)}", flush=True)


if __name__ == "__main__":
    main()
