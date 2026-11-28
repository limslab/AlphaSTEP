"""Step 01 - Clean the raw table and keep one row per peptide precursor."""

import pandas as pd

from ..columns import COLUMN_ALIASES, INTENSITY_COLUMN_ALIASES, find_column_by_alias
from ..config import ensure_directories, require_file
from ..paths import step01_paths
from ..sequences import INVALID_SEQUENCES
from ..targets import get_target


def run(
    target,
    input_file=None,
    charges=(2, 3, 4),
    group_by_charge=True,
    drop_rows_with_missing_values=True,
):
    spec = get_target(target)
    charges = tuple(int(charge) for charge in charges)  # accept 2 as well as "2"
    paths = step01_paths(spec)
    source_path = paths["source"] if input_file is None else spec.resolve(input_file)
    require_file(
        source_path,
        f"Place the raw {spec.display_name} table in {spec.data_dir} "
        "or update INPUT_FILE in 01_deduplicate_data.py.",
    )
    ensure_directories(paths["train_set"])
    target_column = spec.source_column

    print(f"Reading {source_path}", flush=True)
    df_source = pd.read_excel(source_path, sheet_name=0, header=0)

    sequence_col = find_column_by_alias(df_source, COLUMN_ALIASES["sequence"], "sequence")
    charge_col = find_column_by_alias(df_source, COLUMN_ALIASES["charge"], "charge")
    target_col = find_column_by_alias(df_source, (target_column,), "target")
    intensity_col = find_column_by_alias(df_source, INTENSITY_COLUMN_ALIASES, "intensity")

    # Keep only the four required columns and standardize their names.
    df = df_source.loc[:, [sequence_col, charge_col, target_col, intensity_col]].copy()
    df.columns = ["Sequence", "Charge", target_column, "Intensity"]

    rows_before_cleaning = len(df)

    df["Sequence"] = df["Sequence"].astype(str).str.strip().str.upper()
    df["Charge"] = pd.to_numeric(df["Charge"], errors="coerce")
    df[target_column] = pd.to_numeric(df[target_column], errors="coerce")
    df["Intensity"] = pd.to_numeric(df["Intensity"], errors="coerce")

    df = df[~df["Sequence"].isin(INVALID_SEQUENCES)]

    if drop_rows_with_missing_values:
        df = df.dropna(subset=["Sequence", "Charge", target_column, "Intensity"])
    else:
        df = df.dropna(subset=["Sequence", "Charge"])

    rows_after_cleaning = len(df)

    # A row with zero intensity cannot be the best representative of a precursor.
    df = df[df["Intensity"] > 0].copy()

    # Keep the supported charge states; they stay separate rows and are
    # modeled independently from step 02 on.
    df = df[df["Charge"].isin(charges)].reset_index(drop=True)
    rows_after_charge_filtering = len(df)

    key_columns = ["Sequence", "Charge"] if group_by_charge else ["Sequence"]

    print(f"Charges selected: {tuple(charges)}", flush=True)
    print(f"Rows before cleaning: {rows_before_cleaning}", flush=True)
    print(f"Rows after cleaning: {rows_after_cleaning}", flush=True)
    print(f"Rows after charge filtering: {rows_after_charge_filtering}", flush=True)
    print("Rows by charge before deduplication:", flush=True)
    print(df["Charge"].astype(int).value_counts().sort_index().to_string(), flush=True)
    print(f"Grouping columns: {', '.join(key_columns)}", flush=True)

    group_sizes = df.groupby(key_columns, dropna=False).size()
    duplicate_groups = int((group_sizes > 1).sum())
    duplicate_rows = int(group_sizes[group_sizes > 1].sum())
    print(f"Duplicate groups: {duplicate_groups}", flush=True)
    print(f"Rows in duplicate groups: {duplicate_rows}", flush=True)

    # Deduplication rule: for the same key, keep the row with the highest
    # intensity; ties are resolved by the original row order.
    df["__original_order"] = range(len(df))
    deduplicated = (
        df.sort_values(
            by=["Intensity", "__original_order"],
            ascending=[False, True],
            na_position="last",
        )
        .drop_duplicates(subset=key_columns, keep="first")
        .sort_values("__original_order")
        .drop(columns="__original_order")
        .reset_index(drop=True)
    )

    deduplicated.to_excel(paths["train_set"], index=False)

    print(f"Rows after deduplication: {len(deduplicated)}", flush=True)
    print("Rows by charge after deduplication:", flush=True)
    print(deduplicated["Charge"].astype(int).value_counts().sort_index().to_string(), flush=True)
    print(f"Removed rows: {len(df) - len(deduplicated)}", flush=True)
    print(f"Deduplicated table saved to {paths['train_set']}", flush=True)
