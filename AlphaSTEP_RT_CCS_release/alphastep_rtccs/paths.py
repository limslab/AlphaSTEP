"""Input and output file names of every step.

Every file that step NN writes directly into intermediate_files/ or outputs/
starts with ``NN_``. Files of a single charge state end with ``_charge<g>``
(g = 2, 3, or 4). All paths lie inside the pipeline directory of the target
(RT_D/, RT_L/, CCS_D/, or CCS_L/):

    data/                raw inputs
    intermediate_files/  files passed between steps
    outputs/             results for reporting
"""

from .config import normalize_charge_group

# Model names written to the "Model" column of the result tables.
MAIN_MODEL_TAG = "compact_aa_tri_branch_v1"
ESM_MODEL_TAG = "esm2_35m_frozen_aa_tri_branch_v1"
SPLITS = ("train", "val", "test")


def _suffix(charge_group):
    return f"_charge{normalize_charge_group(charge_group)}"


def step01_paths(spec):
    """Step 01: deduplicated training table."""
    return {
        "source": spec.data_dir / spec.raw_data_file,
        "train_set": spec.intermediate_dir / "01_train_set.xlsx",
    }


def step02_paths(spec, charge_group):
    """Step 02: train/validation/test split, encoded arrays, and preprocessing metadata."""
    s = _suffix(charge_group)
    d = spec.intermediate_dir
    paths = {
        "preprocessing": d / f"02_preprocessing{s}.pkl",
        "one_hot_mapping": d / f"02_one_hot_mapping{s}.txt",
    }
    for split in SPLITS:
        paths[f"split_{split}"] = d / f"02_split_{split}{s}.xlsx"
        paths[f"x_{split}"] = d / f"02_x_{split}{s}.npy"
        paths[f"y_{split}"] = d / f"02_y_{split}{s}.npy"
        paths[f"mask_{split}"] = d / f"02_padding_mask_{split}{s}.npy"
    return paths


def step02_summary_path(spec):
    return spec.output_dir / "02_preprocessing_summary_all_charges.xlsx"


def step03_paths(spec, charge_group):
    """Step 03: main model checkpoints and training log."""
    s = _suffix(charge_group)
    return {
        "checkpoint_dir": spec.intermediate_dir / "checkpoints" / f"03_main_model{s}",
        "best_checkpoint": spec.intermediate_dir / f"03_best_checkpoint{s}.txt",
        "log_dir": spec.output_dir / "training_logs",
        "log_name": f"03_training_log{s}",
    }


def step04_paths(spec, charge_group=None):
    """Step 04: test-split predictions and summary of the main model."""
    o = spec.output_dir
    if charge_group is None:
        return {
            "summary": o / "04_test_summary_all_charges.xlsx",
            "predictions": o / "04_test_predictions_all_charges.xlsx",
        }
    s = _suffix(charge_group)
    return {
        "summary": o / f"04_test_summary{s}.xlsx",
        "predictions": o / f"04_test_predictions{s}.xlsx",
    }


def step05_paths(spec, charge_group):
    """Step 05: AlphaPeptDeep baseline model trained from scratch."""
    s = _suffix(charge_group)
    return {
        "model_file": spec.intermediate_dir / f"05_peptdeep_model{s}.pth",
        "internal_test": spec.output_dir / f"05_peptdeep_internal_test{s}.xlsx",
        "training_info": spec.output_dir / f"05_peptdeep_training_info{s}.json",
    }


def step06_paths(spec, charge_group=None):
    """Step 06: test-split predictions and summary of the AlphaPeptDeep model."""
    o = spec.output_dir
    if charge_group is None:
        return {
            "summary": o / "06_peptdeep_test_summary_all_charges.xlsx",
            "predictions": o / "06_peptdeep_test_predictions_all_charges.xlsx",
        }
    s = _suffix(charge_group)
    return {
        "summary": o / f"06_peptdeep_test_summary{s}.xlsx",
        "predictions": o / f"06_peptdeep_test_predictions{s}.xlsx",
    }


def step07_paths(spec, charge_group):
    """Step 07: ESM2 residue features of the three splits."""
    s = _suffix(charge_group)
    d = spec.intermediate_dir
    paths = {"metadata": d / f"07_esm2_metadata{s}.json"}
    for split in SPLITS:
        paths[f"esm_{split}"] = d / f"07_esm2_{split}{s}.npy"
    return paths


def step08_paths(spec, charge_group):
    """Step 08: ESM2-augmented model checkpoints and training log."""
    s = _suffix(charge_group)
    return {
        "checkpoint_dir": spec.intermediate_dir / "checkpoints" / f"08_esm2_model{s}",
        "best_checkpoint": spec.intermediate_dir / f"08_best_checkpoint{s}.txt",
        "log_dir": spec.output_dir / "training_logs",
        "log_name": f"08_training_log{s}",
    }


def step09_paths(spec, charge_group=None):
    """Step 09: test-split predictions and summary of the ESM2-augmented model."""
    o = spec.output_dir
    if charge_group is None:
        return {
            "summary": o / "09_esm2_test_summary_all_charges.xlsx",
            "predictions": o / "09_esm2_test_predictions_all_charges.xlsx",
        }
    s = _suffix(charge_group)
    return {
        "summary": o / f"09_esm2_test_summary{s}.xlsx",
        "predictions": o / f"09_esm2_test_predictions{s}.xlsx",
    }
