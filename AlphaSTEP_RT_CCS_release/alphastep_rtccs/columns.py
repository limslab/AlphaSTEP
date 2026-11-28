"""Detection of the sequence, charge, and target columns in user tables.

Column names are matched after lower-casing and removing all
non-alphanumeric characters, so "Retention time", "retention_time", and
"RetentionTime" are treated as the same name.
"""


def normalize_column_key(column_name):
    """Lower-case a column name and keep only alphanumeric characters."""
    return "".join(ch for ch in str(column_name).strip().lower() if ch.isalnum())


COLUMN_ALIASES = {
    "sequence": ("sequence",),
    "charge": ("charge", "charges"),
    "retention_time": (
        "retentiontime",
        "retention_time",
        "retention time",
        "rt",
        "irt",
    ),
    "ccs": (
        "ccs",
        "collisioncrosssection",
        "collision_cross_section",
        "collision cross section",
        "collisionalcrosssection",
        "collisional_cross_section",
        "collisional cross section",
    ),
}

# Accepted names of the intensity column used for deduplication in step 01.
INTENSITY_COLUMN_ALIASES = (
    "Intensity",
    "intensity",
    "Intensities",
    "intensities",
    "Precursor.Normalised",
    "Precursor Normalised",
    "Precursor.Quantity",
    "Precursor Quantity",
    "MS1.Area",
    "MS1 Area",
    # Common misspellings found in older tables.
    "Intenisty",
    "intenisty",
    "Intesnity",
    "intesnity",
)


def find_column_by_alias(df, aliases, role):
    """Return the first column of ``df`` whose normalized name matches one of ``aliases``."""
    normalized_aliases = {normalize_column_key(alias) for alias in aliases}
    matches = [
        column
        for column in df.columns
        if normalize_column_key(column) in normalized_aliases
    ]
    if not matches:
        raise ValueError(
            f"Cannot find {role} column. Expected one of {list(aliases)}. "
            f"Columns: {list(df.columns)}"
        )
    return matches[0]


def find_column_in_order(df, aliases, role, source_name):
    """Return the column matching the first alias (in alias order) that occurs in ``df``."""
    normalized_columns = {normalize_column_key(column): column for column in df.columns}
    for alias in aliases:
        key = normalize_column_key(alias)
        if key in normalized_columns:
            return normalized_columns[key]
    raise ValueError(
        f"{source_name} is missing a {role} column. "
        f"Expected one of {list(aliases)}. Columns: {list(df.columns)}"
    )


def select_training_columns(df, target_column):
    """Return a copy of ``df`` with the sequence, charge, and target columns (in this order)."""
    sequence_col = find_column_by_alias(df, COLUMN_ALIASES["sequence"], "sequence")
    charge_col = find_column_by_alias(df, COLUMN_ALIASES["charge"], "charge")
    target_col = find_column_by_alias(df, (target_column,), "target")
    return df.loc[:, [sequence_col, charge_col, target_col]].copy()
