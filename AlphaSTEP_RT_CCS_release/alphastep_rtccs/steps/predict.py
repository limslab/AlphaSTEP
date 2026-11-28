"""Step 10 - Predict new peptides of mixed charge states with the charge-specific main models."""

import numpy as np
import pandas as pd
import torch

from ..columns import COLUMN_ALIASES, find_column_by_alias
from ..config import VALID_CHARGE_GROUPS, ensure_directories, require_file
from ..model import load_regressor, predict_in_batches
from ..paths import step02_paths, step03_paths
from ..sequences import INVALID_SEQUENCES, load_preprocessing, padding_mask, transform_sequences, unknown_characters
from ..targets import get_target
from ..training import read_best_checkpoint, set_global_seed

SUPPORTED_CHARGES = tuple(int(group) for group in VALID_CHARGE_GROUPS)


def load_resources_for_charge(spec, charge_group, device):
    """Load the preprocessing metadata and the best step-03 model of one charge state."""
    data_paths = step02_paths(spec, charge_group)
    train_paths = step03_paths(spec, charge_group)
    require_file(data_paths["preprocessing"], "Run step 02 first.")
    checkpoint = read_best_checkpoint(
        train_paths["best_checkpoint"], train_paths["checkpoint_dir"], spec.root, "Run step 03 first."
    )
    return {
        "model": load_regressor(checkpoint, device),
        "preprocessing": load_preprocessing(data_paths["preprocessing"]),
        "checkpoint": checkpoint,
    }


def validate_and_prepare_input(df_source):
    """Return a table with InputRow, Sequence, and integer Charge; raise on invalid rows."""
    sequence_col = find_column_by_alias(df_source, COLUMN_ALIASES["sequence"], "sequence")
    charge_col = find_column_by_alias(df_source, COLUMN_ALIASES["charge"], "charge")

    prepared = pd.DataFrame(
        {
            # Row number as shown in Excel (row 1 is the header).
            "InputRow": np.arange(2, len(df_source) + 2, dtype=int),
            "Sequence": df_source[sequence_col].astype(str).str.strip().str.upper(),
            "Charge": pd.to_numeric(df_source[charge_col], errors="coerce"),
        }
    )

    invalid_sequence = prepared["Sequence"].isin(INVALID_SEQUENCES)
    invalid_charge = prepared["Charge"].isna()
    non_integer_charge = (~invalid_charge) & (prepared["Charge"] % 1 != 0)
    unsupported_charge = (~invalid_charge) & (~prepared["Charge"].isin(SUPPORTED_CHARGES))
    invalid = invalid_sequence | invalid_charge | non_integer_charge | unsupported_charge
    if invalid.any():
        bad = prepared.loc[invalid, ["InputRow", "Sequence", "Charge"]]
        raise ValueError(
            "Invalid input rows. Sequence must be non-empty and Charge must be 2, 3, or 4:\n"
            + bad.to_string(index=False)
        )
    prepared["Charge"] = prepared["Charge"].astype(int)

    unknown = unknown_characters(prepared["Sequence"])
    if unknown:
        print(
            "Warning: residues outside the amino-acid alphabet will be encoded as all-zero: "
            + ", ".join(repr(value) for value in unknown),
            flush=True,
        )
    return prepared, sequence_col, charge_col


def run(target, input_file, output_file, batch_size=2048):
    set_global_seed(0)
    spec = get_target(target)
    input_file = spec.resolve(input_file)
    output_file = spec.resolve(output_file)
    require_file(input_file, f"Set INPUT_FILE in the Configuration section (relative paths are resolved against {spec.directory}/).")
    if input_file.suffix.lower() not in (".xlsx", ".xlsm"):
        raise ValueError(f"{input_file} is not an Excel file. Step 10 reads the first sheet of an Excel table.")

    df_source = pd.read_excel(input_file, sheet_name=0, header=0)
    prepared, sequence_col, charge_col = validate_and_prepare_input(df_source)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Input: {input_file} ({len(prepared)} rows)", flush=True)

    present_charges = sorted(prepared["Charge"].unique().tolist())
    missing = [
        charge
        for charge in present_charges
        if not step02_paths(spec, str(charge))["preprocessing"].exists()
        or not (
            step03_paths(spec, str(charge))["best_checkpoint"].exists()
            or any(step03_paths(spec, str(charge))["checkpoint_dir"].rglob("*.ckpt"))
        )
    ]
    if missing:
        raise FileNotFoundError(
            "The input contains charge state(s) "
            + ", ".join(f"{charge}+" for charge in missing)
            + " but no trained step-03 model exists for them. Remove these rows "
            "or run steps 02 and 03 with these charge states in CHARGE_GROUPS."
        )
    resources = {}
    for charge in present_charges:
        resources[charge] = load_resources_for_charge(spec, str(charge), device)
        print(f"Loaded charge {charge}+ model: {resources[charge]['checkpoint']}", flush=True)

    predictions = np.full(len(prepared), np.nan, dtype=float)
    model_max_lengths = np.zeros(len(prepared), dtype=int)
    was_truncated = np.zeros(len(prepared), dtype=bool)
    assigned_models = np.empty(len(prepared), dtype=object)

    # Every row is predicted by the model of its own charge state.
    for charge in present_charges:
        preprocessing = resources[charge]["preprocessing"]
        model = resources[charge]["model"]
        indices = np.flatnonzero(prepared["Charge"].to_numpy() == charge)
        sequences = prepared.iloc[indices]["Sequence"].to_numpy(dtype=str)
        max_length = int(preprocessing["max_length"])

        x_encoded = transform_sequences(sequences, preprocessing["encoder"], max_length)
        mask = padding_mask(sequences, max_length)
        prediction_standard = predict_in_batches(model, x_encoded, padding_mask=mask, batch_size=batch_size)
        predictions[indices] = (
            prediction_standard * float(preprocessing["target_std"]) + float(preprocessing["target_mean"])
        )
        model_max_lengths[indices] = max_length
        was_truncated[indices] = np.array([len(seq) > max_length for seq in sequences], dtype=bool)
        assigned_models[indices] = f"independent_charge{charge}_model"
        print(f"Predicted {len(indices)} rows with the charge {charge}+ model", flush=True)

    output = df_source.copy()
    output_columns = ["SequenceNormalized", "ChargeUsed", "AssignedModel", spec.prediction_column,
                      "SequenceLength", "ModelMaxLength", "WasTruncated"]
    overwritten = [column for column in output_columns if column in output.columns]
    if overwritten:
        print(f"Warning: these input columns are replaced by the new results: {overwritten}", flush=True)
    output["SequenceNormalized"] = prepared["Sequence"].values
    output["ChargeUsed"] = prepared["Charge"].values
    output["AssignedModel"] = assigned_models
    output[spec.prediction_column] = predictions
    output["SequenceLength"] = prepared["Sequence"].str.len().values
    output["ModelMaxLength"] = model_max_lengths
    output["WasTruncated"] = was_truncated

    ensure_directories(output_file)
    output.to_excel(output_file, index=False)
    print(f"Input sequence column: {sequence_col}", flush=True)
    print(f"Input charge column: {charge_col}", flush=True)
    print(f"Saved {len(output)} predictions to {output_file}", flush=True)
    if was_truncated.any():
        print(
            f"Warning: {int(was_truncated.sum())} sequences are longer than the training sequences "
            "of their charge model and were truncated (see column WasTruncated).",
            flush=True,
        )
