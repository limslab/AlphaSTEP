"""Step 02 - Split each charge state 70/20/10 and encode the sequences."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..columns import select_training_columns
from ..config import ensure_directories, normalize_charge_groups, require_file
from ..paths import SPLITS, step01_paths, step02_paths, step02_summary_path
from ..sequences import (
    INVALID_SEQUENCES,
    filter_by_charge,
    fit_sequence_encoder,
    padding_mask,
    save_preprocessing,
    transform_sequences,
    unknown_characters,
)
from ..targets import get_target
from ..training import set_global_seed

MIN_ROWS_PER_CHARGE = 10


def normalize_target_name(column_name):
    """Map the target column name to "RetentionTime", "CCS", or a cleaned version of the name."""
    raw_name = str(column_name).strip()
    normalized = raw_name.lower().replace(" ", "").replace("_", "")
    if normalized in {"rt", "irt", "retentiontime", "rententiontime"}:
        return "RetentionTime"
    if "ccs" in normalized or normalized in {"collisioncrosssection", "collisionalcrosssection"}:
        return "CCS"
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in raw_name).strip("_")
    return cleaned or "Target"


def clean_training_dataframe(df):
    """Rename to Sequence/Charge/y, convert types, and drop rows with missing values."""
    df = df.copy()
    df.columns = ["Sequence", "Charge", "y"]

    df["Sequence"] = df["Sequence"].astype(str).str.strip().str.upper()
    df["Charge"] = pd.to_numeric(df["Charge"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")

    before = len(df)
    df = df.dropna(subset=["Sequence", "Charge", "y"]).copy()
    df = df[~df["Sequence"].isin(INVALID_SEQUENCES)].copy()

    after = len(df)
    if after < before:
        print(f"Removed invalid rows: {before - after}", flush=True)

    unknown = unknown_characters(df["Sequence"])
    if unknown:
        print(
            "Warning: these characters are not in the amino-acid alphabet and will be "
            "encoded as all-zero: " + ", ".join(repr(c) for c in unknown),
            flush=True,
        )
    return df.reset_index(drop=True)


def save_split_tables(paths, charge_group, target_name, splits):
    """Write the Sequence/Charge/target table of every split."""
    charge_int = int(charge_group)
    for split, split_df in splits.items():
        pd.DataFrame(
            {
                "Sequence": split_df["Sequence"].values,
                "Charge": charge_int,
                target_name: split_df["y"].values,
            }
        ).to_excel(paths[f"split_{split}"], index=False)
        print(f"  saved {paths[f'split_{split}']}", flush=True)


def write_one_hot_mapping(path, encoder):
    """Write the character-to-one-hot-vector table of the fitted encoder."""
    categories = encoder.categories_[0]
    n_categories = len(categories)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Total categories: {n_categories}\n")
        f.write("Character to One-Hot Mapping:\n")
        for i, char in enumerate(categories):
            one_hot_vector = np.zeros(n_categories, dtype=int)
            one_hot_vector[i] = 1
            f.write(f"'{char}': {one_hot_vector}\n")


def preprocess_one_charge(spec, df_all, target_name, charge_group, random_seed, test_size_total, test_fraction_of_temp):
    """Create the independent train/val/test data of one charge state."""
    paths = step02_paths(spec, charge_group)
    ensure_directories(paths["preprocessing"])

    df = filter_by_charge(df_all, charge_group).reset_index(drop=True)
    print(f"Charge group: {charge_group}", flush=True)
    print(f"Rows used for this independent model: {len(df)}", flush=True)
    print(f"Target column: {target_name}", flush=True)
    print(
        df[["Sequence", "y"]].rename(columns={"y": target_name}).head().to_string(index=False),
        flush=True,
    )
    if len(df) < MIN_ROWS_PER_CHARGE:
        raise ValueError(
            f"Too few rows for Charge={charge_group}: {len(df)}. "
            f"Need at least {MIN_ROWS_PER_CHARGE} rows for a train/val/test split."
        )

    # Split the DataFrame itself so that sequence and target can never be misaligned.
    train_df, temp_df = train_test_split(
        df, test_size=test_size_total, random_state=random_seed, shuffle=True
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=test_fraction_of_temp, random_state=random_seed, shuffle=True
    )
    splits = {
        "train": train_df.reset_index(drop=True),
        "val": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }
    save_split_tables(paths, charge_group, target_name, splits)

    sequences = {split: splits[split]["Sequence"].values.astype(str) for split in SPLITS}
    y_raw = {split: splits[split]["y"].values.astype(float) for split in SPLITS}

    # The target is standardized with the mean and standard deviation of the training split.
    y_mean = y_raw["train"].mean()
    y_std = y_raw["train"].std()
    if y_std == 0:
        raise ValueError(f"Cannot standardize {target_name}: the training target has zero variance.")

    # Padding length = longest sequence of all three splits, so no sequence is truncated.
    max_length = max(max(len(seq) for seq in sequences[split]) for split in SPLITS)
    print(f"Max sequence length: {max_length}", flush=True)
    print(f"{target_name} mean of the train split: {y_mean:.6f}", flush=True)
    print(f"{target_name} std of the train split: {y_std:.6f}", flush=True)

    x_train, encoder = fit_sequence_encoder(sequences["train"], max_length)
    encoded = {
        "train": x_train,
        "val": transform_sequences(sequences["val"], encoder, max_length),
        "test": transform_sequences(sequences["test"], encoder, max_length),
    }
    for split in SPLITS:
        y = (y_raw[split] - y_mean) / y_std
        mask = padding_mask(sequences[split], max_length)
        np.save(paths[f"x_{split}"], encoded[split])
        np.save(paths[f"y_{split}"], y)
        np.save(paths[f"mask_{split}"], mask)
        print(f"  {split}: x {encoded[split].shape}, y {y.shape}, mask {mask.shape}", flush=True)

    save_preprocessing(
        paths["preprocessing"],
        encoder,
        max_length,
        charge_group,
        target_name=target_name,
        target_mean=y_mean,
        target_std=y_std,
    )
    write_one_hot_mapping(paths["one_hot_mapping"], encoder)
    print(f"  saved {paths['preprocessing']}", flush=True)
    print(
        f"Train / validation / test samples: "
        f"{len(splits['train'])} / {len(splits['val'])} / {len(splits['test'])}",
        flush=True,
    )

    return {
        "Charge": int(charge_group),
        "Total": len(df),
        "Train": len(splits["train"]),
        "Validation": len(splits["val"]),
        "Test": len(splits["test"]),
        "TargetMeanTrain": y_mean,
        "TargetStdTrain": y_std,
        "MaxSequenceLength": max_length,
    }


def run(target, charge_groups, random_seed=0, test_size_total=0.30, test_fraction_of_temp=1 / 3):
    spec = get_target(target)
    charge_groups = normalize_charge_groups(charge_groups)
    set_global_seed(random_seed)

    source = step01_paths(spec)["train_set"]
    require_file(source, "Run step 01 first.")
    print(f"Reading {source}", flush=True)
    df_source = pd.read_excel(source, sheet_name=0, header=0)
    df = select_training_columns(df_source, target_column=spec.source_column)
    target_name = normalize_target_name(df.columns[2])
    original_rows = len(df)
    df = clean_training_dataframe(df)

    supported = sorted(int(charge) for charge in charge_groups)
    df = df[df["Charge"].isin(supported)].reset_index(drop=True)
    counts = df["Charge"].astype(int).value_counts().reindex(supported, fill_value=0)

    print(f"Rows before cleaning: {original_rows}", flush=True)
    print(f"Valid rows of charge {', '.join(map(str, supported))} after cleaning: {len(df)}", flush=True)
    print("Rows by charge:", flush=True)
    print(counts.to_string(), flush=True)

    too_small = {charge: int(counts.loc[charge]) for charge in supported if counts.loc[charge] < MIN_ROWS_PER_CHARGE}
    if too_small:
        details = ", ".join(f"Charge {charge}: {count} rows" for charge, count in too_small.items())
        raise ValueError(
            f"Each charge model needs at least {MIN_ROWS_PER_CHARGE} valid rows. Too few rows: {details}. "
            "Remove these charge states from CHARGE_GROUPS, or, if step 01 removed their rows, add them to CHARGES in step 01."
        )

    summaries = []
    for charge_group in charge_groups:
        print(f"\n=== Preprocessing charge {charge_group}+ ===", flush=True)
        summaries.append(
            preprocess_one_charge(
                spec, df, target_name, charge_group, random_seed, test_size_total, test_fraction_of_temp
            )
        )

    summary_df = pd.DataFrame(summaries)
    summary_file = step02_summary_path(spec)
    ensure_directories(summary_file)
    summary_df.to_excel(summary_file, index=False)
    print("\nPreprocessing summary:", flush=True)
    print(summary_df.to_string(index=False), flush=True)
    print(f"Saved {summary_file}", flush=True)
