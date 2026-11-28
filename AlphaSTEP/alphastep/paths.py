"""Input and output file paths of every pipeline step.

Naming convention
-----------------
* Raw inputs live in ``data/``.
* Every file written by step ``NN_<name>.py`` starts with the prefix ``NN_``.
* Files that are only consumed by later steps go to ``intermediate_files/``.
* Results intended for inspection or reporting go to ``outputs/``.
* Files of model-related steps (03-11) end with ``_charge<group>``.
"""

from .config import (
    DATA_DIR,
    INTERMEDIATE_DIR,
    MODEL_TAG,
    OUTPUT_DIR,
    normalize_charge_group,
)

# =============================================================================
# Raw inputs (data/)
# =============================================================================

D_PEPTIDES_FILE = DATA_DIR / "D_peptides.xlsx"
L_PEPTIDES_FILE = DATA_DIR / "L_peptides.xlsx"
PEPTIDES_TO_PREDICT_FILE = DATA_DIR / "peptides_to_predict.xlsx"

CHECKPOINT_DIR = INTERMEDIATE_DIR / "checkpoints"
TRAINING_LOG_DIR = OUTPUT_DIR / "training_logs"

# =============================================================================
# Steps without a charge-group suffix
# =============================================================================


def step01_paths():
    """01_clean_homologous_sequences.py"""
    return {
        "d_input": D_PEPTIDES_FILE,
        "l_input": L_PEPTIDES_FILE,
        "d_cleaned": INTERMEDIATE_DIR / "01_D_peptides_cleaned.xlsx",
        "l_cleaned": INTERMEDIATE_DIR / "01_L_peptides_cleaned.xlsx",
        "removed_log": OUTPUT_DIR / "01_removed_homologous_L_peptides.xlsx",
    }


def step02_paths():
    """02_merge_dataset.py"""
    step01 = step01_paths()
    return {
        "d_input": step01["d_cleaned"],
        "l_input": step01["l_cleaned"],
        "dataset": INTERMEDIATE_DIR / "02_labeled_dataset.xlsx",
    }


# =============================================================================
# Steps with a charge-group suffix
# =============================================================================


def _split_array_paths(prefix, suffix):
    """Encoded arrays, padding masks, and sequence tables of the train/val/test splits."""
    paths = {}
    for split in ("train", "val", "test"):
        paths[f"x_{split}"] = INTERMEDIATE_DIR / f"{prefix}_x_{split}{suffix}.npy"
        paths[f"y_{split}"] = INTERMEDIATE_DIR / f"{prefix}_y_{split}{suffix}.npy"
        paths[f"mask_{split}"] = INTERMEDIATE_DIR / f"{prefix}_padding_mask_{split}{suffix}.npy"
        paths[f"split_{split}"] = INTERMEDIATE_DIR / f"{prefix}_split_{split}{suffix}.xlsx"
    return paths


def step03_paths(charge_group):
    """03_preprocess_dataset.py"""
    suffix = f"_charge{normalize_charge_group(charge_group)}"
    return {
        "dataset": step02_paths()["dataset"],
        **_split_array_paths("03", suffix),
        "x_all": INTERMEDIATE_DIR / f"03_x_all{suffix}.npy",
        "y_all": INTERMEDIATE_DIR / f"03_y_all{suffix}.npy",
        "preprocessing": INTERMEDIATE_DIR / f"03_preprocessing{suffix}.pkl",
        "example_encoding": INTERMEDIATE_DIR / f"03_example_encoding{suffix}.txt",
        "one_hot_mapping": INTERMEDIATE_DIR / f"03_one_hot_mapping{suffix}.txt",
    }


def step04_paths(charge_group):
    """04_train_baseline_model.py"""
    group = normalize_charge_group(charge_group)
    return {
        "checkpoint_dir": CHECKPOINT_DIR / f"04_baseline_model_charge{group}" / MODEL_TAG,
        "best_checkpoint": INTERMEDIATE_DIR / f"04_best_checkpoint_charge{group}.txt",
        "log_dir": TRAINING_LOG_DIR,
        "log_name": f"04_training_log_charge{group}",
    }


def step05_paths(charge_group):
    """05_evaluate_baseline_model.py"""
    group = normalize_charge_group(charge_group)
    return {
        "summary": OUTPUT_DIR / f"05_evaluation_summary_charge{group}.xlsx",
        "predictions": OUTPUT_DIR / f"05_test_predictions_charge{group}.xlsx",
    }


def step06_paths(charge_group):
    """06_screen_label_conflicts.py"""
    group = normalize_charge_group(charge_group)
    suffix = f"_charge{group}"
    return {
        **_split_array_paths("06", suffix),
        "x_all": INTERMEDIATE_DIR / f"06_x_all{suffix}.npy",
        "y_all": INTERMEDIATE_DIR / f"06_y_all{suffix}.npy",
        "temp_dir": INTERMEDIATE_DIR,
        "screened_dataset": OUTPUT_DIR / f"06_screened_dataset{suffix}.xlsx",
    }


def step07_paths(charge_group):
    """07_train_screened_model.py"""
    group = normalize_charge_group(charge_group)
    return {
        "preprocessing": INTERMEDIATE_DIR / f"07_preprocessing_charge{group}.pkl",
        "checkpoint_dir": CHECKPOINT_DIR / f"07_screened_model_charge{group}" / MODEL_TAG,
        "best_checkpoint": INTERMEDIATE_DIR / f"07_best_checkpoint_charge{group}.txt",
        "log_dir": TRAINING_LOG_DIR,
        "log_name": f"07_training_log_charge{group}",
    }


def step08_paths(charge_group):
    """08_evaluate_screened_model.py"""
    group = normalize_charge_group(charge_group)
    return {
        "summary": OUTPUT_DIR / f"08_evaluation_summary_charge{group}.xlsx",
        "predictions": OUTPUT_DIR / f"08_test_predictions_charge{group}.xlsx",
    }


# ESM2 variants of steps 07/08 (optional; see README).
ESM_ENSEMBLE_MODEL_TAG = "esm2_35m_aa_tri_branch_v1"
ESM_MLP_MODEL_TAG = "esm2_35m_mean_pool_mlp_v1"


def step07_2_paths(charge_group):
    """07_2_train_esm2_ensemble_model.py"""
    group = normalize_charge_group(charge_group)
    return {
        **{f"esm_{split}": INTERMEDIATE_DIR / f"07_2_esm2_features_{split}_charge{group}.npy"
           for split in ("train", "val", "test")},
        "checkpoint_dir": CHECKPOINT_DIR / f"07_2_esm2_ensemble_model_charge{group}" / ESM_ENSEMBLE_MODEL_TAG,
        "best_checkpoint": INTERMEDIATE_DIR / f"07_2_best_checkpoint_charge{group}.txt",
        "log_dir": TRAINING_LOG_DIR,
        "log_name": f"07_2_training_log_charge{group}",
    }


def step08_2_paths(charge_group):
    """08_2_evaluate_esm2_ensemble_model.py"""
    group = normalize_charge_group(charge_group)
    return {
        "summary": OUTPUT_DIR / f"08_2_evaluation_summary_charge{group}.xlsx",
        "predictions": OUTPUT_DIR / f"08_2_test_predictions_charge{group}.xlsx",
    }


def step07_3_paths(charge_group):
    """07_3_train_esm2_mlp_model.py"""
    group = normalize_charge_group(charge_group)
    return {
        **{f"pooled_{split}": INTERMEDIATE_DIR / f"07_3_esm2_mean_features_{split}_charge{group}.npy"
           for split in ("train", "val", "test")},
        "checkpoint_dir": CHECKPOINT_DIR / f"07_3_esm2_mlp_model_charge{group}" / ESM_MLP_MODEL_TAG,
        "best_checkpoint": INTERMEDIATE_DIR / f"07_3_best_checkpoint_charge{group}.txt",
        "log_dir": TRAINING_LOG_DIR,
        "log_name": f"07_3_training_log_charge{group}",
    }


def step08_3_paths(charge_group):
    """08_3_evaluate_esm2_mlp_model.py"""
    group = normalize_charge_group(charge_group)
    return {
        "summary": OUTPUT_DIR / f"08_3_evaluation_summary_charge{group}.xlsx",
        "predictions": OUTPUT_DIR / f"08_3_test_predictions_charge{group}.xlsx",
    }


def step09_paths(charge_group):
    """09_predict_peptides.py"""
    group = normalize_charge_group(charge_group)
    return {
        "input": PEPTIDES_TO_PREDICT_FILE,
        "predictions": OUTPUT_DIR / f"09_predictions_charge{group}.xlsx",
    }


def step10_paths(charge_group):
    """10_shap_analysis.py"""
    group = normalize_charge_group(charge_group)
    suffix = f"_charge{group}"
    return {
        "input": step06_paths(group)["screened_dataset"],
        "background": step06_paths(group)["split_train"],
        "residue_values": OUTPUT_DIR / f"10_shap_residue_values{suffix}.csv",
        "sequence_summary": OUTPUT_DIR / f"10_shap_sequence_summary{suffix}.csv",
        "amino_acid_summary": OUTPUT_DIR / f"10_shap_amino_acid_summary{suffix}.csv",
        "rejected_rows": OUTPUT_DIR / f"10_shap_rejected_rows{suffix}.csv",
        "metadata": OUTPUT_DIR / f"10_shap_run_metadata{suffix}.json",
        # Figures are saved as both .pdf and .png with these base names.
        "fig_sequence": OUTPUT_DIR / f"10_shap_fig_sequence_examples{suffix}",
        "fig_violin": OUTPUT_DIR / f"10_shap_fig_amino_acid_violin{suffix}",
        "fig_combined": OUTPUT_DIR / f"10_shap_fig_combined{suffix}",
        "fig_position": OUTPUT_DIR / f"10_shap_fig_sequence_positions{suffix}",
    }


def step11_paths(charge_group):
    """11_cross_validation.py"""
    group = normalize_charge_group(charge_group)
    suffix = f"_charge{group}"
    return {
        "input": step06_paths(group)["screened_dataset"],
        "checkpoint_dir": CHECKPOINT_DIR / f"11_cross_validation{suffix}",
        "log_dir": TRAINING_LOG_DIR,
        "log_name": f"11_training_log{suffix}",
        "oof_predictions_partial": INTERMEDIATE_DIR / f"11_cv_oof_predictions_partial{suffix}.csv",
        "fold_metrics_partial": INTERMEDIATE_DIR / f"11_cv_fold_metrics_partial{suffix}.csv",
        "oof_predictions": OUTPUT_DIR / f"11_cv_oof_predictions{suffix}.csv",
        "split_manifest": OUTPUT_DIR / f"11_cv_split_manifest{suffix}.csv",
        "fold_metrics": OUTPUT_DIR / f"11_cv_fold_metrics{suffix}.csv",
        "summary": OUTPUT_DIR / f"11_cv_summary{suffix}.csv",
        "metadata": OUTPUT_DIR / f"11_cv_run_metadata{suffix}.json",
    }
