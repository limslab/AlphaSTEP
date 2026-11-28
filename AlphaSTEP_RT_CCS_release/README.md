# AlphaSTEP RT/CCS

Sequence-only deep-learning models that predict two physicochemical properties of
unmodified **D-peptides** and **L-peptides** measured by LC-MS:

- **RT** (`RT_D/`, `RT_L/`): liquid-chromatography **retention time** (minutes);
- **CCS** (`CCS_D/`, `CCS_L/`): ion-mobility **collision cross section** (Å²).

An independent model is trained for each precursor charge state (2+, 3+, 4+)
within each pipeline directory. The charge state only selects the corresponding
model and is not fed into the network. The main model combines a Transformer,
a CNN, and a bidirectional LSTM branch over one-hot encoded residues
(`alphastep_rtccs/model.py`), and is benchmarked against AlphaPeptDeep
(`AlphaRTModel` / `AlphaCCSModel`) trained from scratch as well as an optional
ESM2-augmented variant. A separate utility pipeline (`RT_calibration/`) maps
retention times between two LC-MS runs.

All four RT/CCS pipelines (`RT_D`, `RT_L`, `CCS_D`, `CCS_L`) share the exact
same implementation under `alphastep_rtccs/`. Pipeline-specific definitions
(directory, target column, default input filename, and AlphaPeptDeep model
class) are centralized in `alphastep_rtccs/targets.py`.

## Quick start

```bash
conda create -n alphastep-rtccs python=3.12 -y
conda activate alphastep-rtccs
pip install -r requirements.txt        # Windows + NVIDIA GPU: see "Installation"

# Replace <PIPELINE> with RT_D, RT_L, CCS_D, or CCS_L:
python <PIPELINE>/01_deduplicate_data.py
python <PIPELINE>/02_split_and_encode.py
python <PIPELINE>/03_train_main_model.py
python <PIPELINE>/04_evaluate_main_model.py
python <PIPELINE>/10_predict_peptides.py
```

Outputs are saved to `<PIPELINE>/outputs/` (and `RT_calibration/outputs/` for
retention-time calibration).

## Repository layout

```
AlphaSTEP_RT_CCS_release/
├── RT_D/                        D-peptide retention-time pipeline (steps 01–10)
├── RT_L/                        L-peptide retention-time pipeline (steps 01–10)
├── CCS_D/                       D-peptide CCS pipeline (steps 01–10)
├── CCS_L/                       L-peptide CCS pipeline (steps 01–10)
│   ├── 01_deduplicate_data.py … 10_predict_peptides.py
│   ├── data/                    raw input table and prediction example
│   ├── intermediate_files/      files passed between steps (generated)
│   └── outputs/                 evaluation metrics, predictions, and logs (generated)
├── RT_calibration/              retention-time calibration between two LC-MS runs
│   ├── 01_merge_retention_times.py
│   ├── 02_calibrate_retention_time.py
│   └── data/, intermediate_files/, outputs/
├── alphastep_rtccs/             shared code used by all pipelines
│   ├── config.py                repository root, charge states, and model hyperparameters
│   ├── targets.py               definitions of rt_d, rt_l, ccs_d, and ccs_l
│   ├── paths.py                 file-naming conventions for every step
│   ├── columns.py               automatic column-name detection in Excel tables
│   ├── sequences.py             sequence cleaning, one-hot encoding, masks, and datasets
│   ├── model.py                 tri-branch neural network, loss, and batched inference
│   ├── training.py              global seeding (seed = 0), callbacks, and training loop
│   ├── evaluation.py            regression metrics and summary/prediction tables
│   ├── peptdeep.py              AlphaPeptDeep baseline helpers (steps 05–06)
│   ├── esm.py                   frozen ESM2 feature extraction helpers (steps 07–09)
│   ├── calibration.py           RT calibration methods (RT_calibration/)
│   └── steps/                   step implementations called by the pipeline scripts
├── models/                      optional local copy of ESM2 for offline runs
├── requirements.txt             pinned direct dependencies (recommended)
├── requirements-lock.txt        full package lock from the tested Linux environment
└── README.md
```

Every step script starts with a short header (purpose, inputs, outputs) and a
`Configuration` block at the top. File naming follows one convention across all
four pipelines: files written directly by step `NN` start with `NN_`, and
charge-specific files end with `_charge<g>` (`g` = 2, 3, or 4).

## Installation

Create a dedicated Python 3.12 environment with `conda` (or `venv`) and install
dependencies with `pip`:

### Linux (NVIDIA GPU or CPU)

```bash
conda create -n alphastep-rtccs python=3.12 -y
conda activate alphastep-rtccs
pip install -r requirements.txt
```

### Windows

PyPI wheels for PyTorch on Windows are CPU-only. For an NVIDIA GPU, install the
CUDA wheel first and then the remaining packages:

```powershell
conda create -n alphastep-rtccs python=3.12 -y
conda activate alphastep-rtccs
pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Without an NVIDIA GPU, skip the `torch` line. If PyPI is slow (for example in
mainland China), append `-i https://pypi.tuna.tsinghua.edu.cn/simple` to `pip`.

### Verify the installation

```bash
python -c "import torch, lightning, peptdeep, sklearn, pandas; print('torch', torch.__version__, '| GPU available:', torch.cuda.is_available())"
```

All scripts automatically use the GPU when `torch.cuda.is_available()` is `True`
and fall back to the CPU otherwise.

## Input data and changing input filenames

### The four RT/CCS pipelines

Each pipeline directory has the same structure and requires a raw Excel table
(first sheet) containing `Sequence`, `Charge`, the target column (`Retention
time` or `CCS`), and `Intensity`. Sequences must be unmodified and consist of
the 20 standard amino acids (lowercase letters are converted to uppercase).

| Pipeline | Target key | Default raw input file | Target column | Total rows | Charge 2+ | Charge 3+ | Charge 4+ |
|---|---|---|---|---:|---:|---:|---:|
| `RT_D` | `rt_d` | `RT_D/data/D_peptides.xlsx` | `Retention time` (min) | 73,479 | 42,933 | 23,708 | 6,838 |
| `RT_L` | `rt_l` | `RT_L/data/L_peptides.xlsx` | `Retention time` (min) | 777,207 | 428,569 | 255,436 | 93,202 |
| `CCS_D` | `ccs_d` | `CCS_D/data/D_peptides.xlsx` | `CCS` (Å²) | 42,861 | 30,707 | 10,521 | 1,633 |
| `CCS_L` | `ccs_l` | `CCS_L/data/L_peptides.xlsx` | `CCS` (Å²) | 433,669 | 299,265 | 114,717 | 19,687 |

Each directory also includes `data/predict_input_example.xlsx` (30 peptides:
10 per charge state, columns `Sequence` and `Charge`) for testing step 10.

**Using your own input file:** You do not need to rename your dataset to match
the default filenames. Edit `INPUT_FILE` in the `Configuration` block at the top
of the corresponding script (relative paths are resolved against that pipeline
directory, or you may provide an absolute path):

- **Training dataset (step 01):** change `INPUT_FILE` in
  `<PIPELINE>/01_deduplicate_data.py` (for example,
  `INPUT_FILE = "data/my_peptides.xlsx"`).
- **Prediction dataset (step 10):** change `INPUT_FILE` and `OUTPUT_FILE` in
  `<PIPELINE>/10_predict_peptides.py`.

### RT calibration (`RT_calibration/data/`)

All four tables contain charge 2+ peptides only:

| File | Content |
|---|---|
| `shared_peptides.xlsx` | `Sequence` of 40,900 peptides identified in both runs |
| `rt1_reference_run.xlsx` | Run 1 (reference time scale): `Sequence`, `Charge`, `Retention time` (75,402 rows) |
| `rt2_run_to_calibrate.xlsx` | Run 2 (one row per sequence): `Sequence`, `Charge`, `Retention time`, `Intensity` (113,903 rows) |
| `rt2_all_peptides.xlsx` | All rows of run 2 to be calibrated (125,299 rows) |

Paths for `RT_calibration` can also be modified directly at the top of
`RT_calibration/01_merge_retention_times.py` and
`RT_calibration/02_calibrate_retention_time.py`.

## Running the pipelines

Scripts can be launched from any working directory; commands below assume the
repository root. All random seeds are fixed to `0` (`RANDOM_SEED = 0`) across
all pipelines and shared modules.

### Unified 10-step workflow (`RT_D`, `RT_L`, `CCS_D`, `CCS_L`)

All four directories follow the identical 10-step workflow. Run steps in
numerical order inside any chosen `<PIPELINE>` (`RT_D`, `RT_L`, `CCS_D`, or
`CCS_L`):

| Step | Script | Purpose |
|---|---|---|
| 01 | `01_deduplicate_data.py` | Read `INPUT_FILE`, keep `Sequence`, `Charge`, target, `Intensity`; drop missing values, non-positive intensity, and non-2/3/4 charges; keep the highest-intensity row per `(Sequence, Charge)` |
| 02 | `02_split_and_encode.py` | Split each charge state 70/20/10 (train/val/test), standardize targets with training mean/std, one-hot encode and pad sequences per charge state |
| 03 | `03_train_main_model.py` | Train the main Transformer/CNN/BiLSTM model per charge state (loss: 0.8 × relative MAE + 0.2 × SmoothL1; AdamW; ReduceLROnPlateau; early stopping with patience 30 on `val_rmae`) |
| 04 | `04_evaluate_main_model.py` | Evaluate step-03 models on the held-out test split (MAE, RMSE, Pearson R, R², MRE) |
| 05 | `05_train_peptdeep_model.py` | *Comparison.* Train AlphaPeptDeep (`AlphaRTModel` or `AlphaCCSModel`) from scratch on the same training split |
| 06 | `06_evaluate_peptdeep_model.py` | *Comparison.* Evaluate the step-05 AlphaPeptDeep models on the same test split |
| 07 | `07_extract_esm2_features.py` | *Optional.* Extract frozen residue features from `facebook/esm2_t12_35M_UR50D` (float16) |
| 08 | `08_train_esm2_model.py` | *Optional.* Train the main architecture augmented with projected ESM2 residue features |
| 09 | `09_evaluate_esm2_model.py` | *Optional.* Evaluate the step-08 ESM2-augmented models on the test split |
| 10 | `10_predict_peptides.py` | Predict new peptides (`Sequence`, `Charge`) using the trained step-03 models |

Steps 05–06 (AlphaPeptDeep baseline) and 07–09 (ESM2 variant) are optional model
comparisons; step 10 only requires steps 01–03.

**Run the main workflow** (replace `<PIPELINE>` with `RT_D`, `RT_L`, `CCS_D`, or `CCS_L`):

```bash
# Linux / macOS
PIPELINE=RT_D
for s in 01 02 03 04 10; do python ${PIPELINE}/${s}_*.py || break; done
```

```powershell
# Windows PowerShell
$pipeline = "RT_D"
foreach ($s in "01","02","03","04","10") { python (Get-ChildItem "$pipeline\${s}_*.py").FullName }
```

**Run all 10 steps (including AlphaPeptDeep and ESM2 comparisons):**

```bash
# Linux / macOS
PIPELINE=RT_D
for s in 01 02 03 04 05 06 07 08 09 10; do python ${PIPELINE}/${s}_*.py || break; done
```

**Important options shared across all four pipelines:**

- **Subset of charge states:** adjust `CHARGES` in step 01 and `CHARGE_GROUPS`
  in steps 02–09 (default: `("2", "3", "4")`).
- **Offline ESM2 weights (steps 07–09):** step 07 loads
  `models/esm2_t12_35M_UR50D/` if present and otherwise downloads from Hugging
  Face. To prepare offline weights (~140 MB):
  ```bash
  hf download facebook/esm2_t12_35M_UR50D config.json special_tokens_map.json tokenizer_config.json vocab.txt model.safetensors --local-dir models/esm2_t12_35M_UR50D
  ```
  In mainland China, set `HF_ENDPOINT=https://hf-mirror.com` before running.
  ESM2 feature arrays require substantial disk space (~36 GB for `RT_L`, ~19 GB
  for `CCS_L`, ~3.5 GB for `RT_D`, ~2 GB for `CCS_D`). Steps 08–09 check
  timestamps against step 02 and require rerunning step 07 if splits change.
- **Step 05 overwrite protection:** by default `FORBID_OVERWRITE_OLD_MODEL = True`,
  so step 05 stops if `intermediate_files/05_peptdeep_model_charge<g>.pth`
  already exists. Delete previous model files or set
  `FORBID_OVERWRITE_OLD_MODEL = False` to retrain.
- **Windows shutdown quirk:** on Windows, PyTorch/Lightning training scripts
  (steps 03 and 08) may exit with code `-1073740791` (`0xC0000409`) during
  process teardown *after* saving all checkpoints and printing completion
  messages. Verify the console output rather than relying solely on the Windows
  exit code. This does not occur on Linux.

### Retention-time calibration (`RT_calibration/`)

```bash
python RT_calibration/01_merge_retention_times.py
python RT_calibration/02_calibrate_retention_time.py
```

Step 01 matches shared peptides across run 1 (`Retention time1`) and run 2
(`Retention time2`). Step 02 splits the shared peptides 70/15/15 and compares
three mapping methods from run 2 to run 1:

1. **Linear:** robust least-squares regression after removing residual outliers
   (modified z-score > 3.5).
2. **PCHIP:** outlier removal followed by monotonic piecewise-cubic
   interpolation across 5-minute RT2 bin medians (no extrapolation outside the
   anchor range).
3. **Neural network:** compact 64-32 MLP using RT2 and sequence-derived features
   (length, mass, hydropathy, residue class fractions, approximate net charge,
   and amino-acid composition).

The method with the lowest test MAE is selected as best, and every successful
method calibrates `rt2_all_peptides.xlsx`. Clear `RT_calibration/outputs/02_calibration/`
before re-running so stale calibrated files from earlier runs are not left behind.

## Output files

### RT/CCS Result Excel Files (`<PIPELINE>/outputs/*.xlsx`)

Each of the four pipelines (`RT_D`, `RT_L`, `CCS_D`, `CCS_L`) bundles 21 core and AlphaPeptDeep result Excel workbooks (single sheet `Sheet1`) in `<PIPELINE>/outputs/`, plus 8 optional ESM2 result workbooks if steps 07–09 are run. In filenames below, `<g>` denotes the precursor charge state (`2`, `3`, or `4`), and `<Target>` denotes `RetentionTime` (for `RT_D`/`RT_L`, in minutes) or `CCS` (for `CCS_D`/`CCS_L`, in Å²).

| Result Excel File | Key Columns | What It Contains |
|---|---|---|
| `02_preprocessing_summary_all_charges.xlsx` | `Charge`, `Total`, `Train`, `Validation`, `Test`, `TargetMeanTrain`, `TargetStdTrain`, `MaxSequenceLength` | Dataset split sizes (70/20/10), training-set target mean and SD used for z-score standardization, and padded maximum sequence length for each charge state. |
| `04_test_summary_all_charges.xlsx` | `Dataset`, `Model`, `ChargeGroup`, `Target`, `N`, `MAE`, `RMSE`, `R`, `R2`, `MRE`, `MRE_percent` | **Primary benchmark table** for the main tri-branch model (`compact_aa_tri_branch_v1`), one row per charge state (2+, 3+, 4+). |
| `04_test_summary_charge<g>.xlsx` | Same columns as `04_test_summary_all_charges.xlsx` | Single-charge test summary for charge `<g>` (main model). |
| `04_test_predictions_all_charges.xlsx` | `Dataset`, `Model`, `Sequence`, `Charge`, `SampleIndex`, `<Target>`, `Prediction`, `AbsError`, `SquaredError`, `RE`, `MRE_percent` | Combined per-peptide test-set predictions of the main model across all three charge states, with observed value (`<Target>`), model prediction (`Prediction`), absolute error (`AbsError`), squared error (`SquaredError`), relative error (`RE` = `|Prediction − True| / |True|`), and percentage relative error (`MRE_percent` = `100 × RE`). |
| `04_test_predictions_charge<g>.xlsx` | Same columns as `04_test_predictions_all_charges.xlsx` | Per-peptide test-set predictions of the main model for charge `<g>`. |
| `05_peptdeep_internal_test_charge<g>.xlsx` | `_input_order`, `sequence`, `charge`, `rt_norm` or `ccs`, `mods`, `mod_sites`, `nAA`, `rt_pred` or `ccs_pred`, `abs_error`, `squared_error`, `relative_error`, `mre_percent` | Immediate post-training test predictions exported directly by step 05 (`AlphaRTModel` / `AlphaCCSModel`) for charge `<g>`. |
| `06_peptdeep_test_summary_all_charges.xlsx` | Same columns as `04_test_summary_all_charges.xlsx`, plus `Median_RE`, `Median_RE_percent`, `P90_RE_percent` | **AlphaPeptDeep baseline summary** across all charge states, adding median relative error (`Median_RE`, `Median_RE_percent`) and 90th-percentile relative error (`P90_RE_percent`). |
| `06_peptdeep_test_summary_charge<g>.xlsx` | Same columns as `06_peptdeep_test_summary_all_charges.xlsx` | Single-charge AlphaPeptDeep test summary for charge `<g>`. |
| `06_peptdeep_test_predictions_all_charges.xlsx` | `Dataset`, `Sequence`, `Charge`, `Mods`, `ModSites`, `<Target>`, `Prediction`, `Residual`, `AbsError`, `SquaredError`, `RE`, `MRE_percent` | Combined per-peptide test predictions of the AlphaPeptDeep baseline (`Residual` = `Prediction − True`). |
| `06_peptdeep_test_predictions_charge<g>.xlsx` | Same columns as `06_peptdeep_test_predictions_all_charges.xlsx` | Per-peptide test predictions of the AlphaPeptDeep baseline for charge `<g>`. |
| `09_esm2_test_summary_all_charges.xlsx` *(optional, not bundled)* | Same columns as `04_test_summary_all_charges.xlsx` | **ESM2-augmented model summary** (`esm2_35m_frozen_aa_tri_branch_v1`) written if you run optional steps 07–09. |
| `09_esm2_test_summary_charge<g>.xlsx` *(optional, not bundled)* | Same columns as `04_test_summary_all_charges.xlsx` | Single-charge ESM2-augmented model test summary for charge `<g>`. |
| `09_esm2_test_predictions_all_charges.xlsx` *(optional, not bundled)* | Same columns as `04_test_predictions_all_charges.xlsx` | Combined per-peptide test predictions of the ESM2-augmented model across all charge states. |
| `09_esm2_test_predictions_charge<g>.xlsx` *(optional, not bundled)* | Same columns as `04_test_predictions_all_charges.xlsx` | Per-peptide test predictions of the ESM2-augmented model for charge `<g>`. |
| `10_predictions.xlsx` | Original input columns (`Sequence`, `Charge`, …) plus `SequenceNormalized`, `ChargeUsed`, `AssignedModel`, `RetentionTime_Prediction` or `CCS_Prediction`, `SequenceLength`, `ModelMaxLength`, `WasTruncated` | Predictions on `INPUT_FILE` (default `data/predict_input_example.xlsx`) produced by step 10. `AssignedModel` indicates which charge-specific step-03 model was used, and `WasTruncated` flags sequences longer than `ModelMaxLength`. |

### Additional Outputs and Intermediate Files (`<PIPELINE>/`)

| Location | File | Description |
|---|---|---|
| `outputs/` | `05_peptdeep_training_info_charge<g>.json` | AlphaPeptDeep training configuration and post-training test metrics |
| `outputs/` | `training_logs/03_training_log_charge<g>/.../metrics.csv` | Epoch-level training curves (`08_training_log_…` for ESM2) |
| `intermediate_files/` | `01_train_set.xlsx` | Cleaned, deduplicated dataset from step 01 |
| `intermediate_files/` | `02_split_*.xlsx`, `02_*.npy`, `02_preprocessing_charge<g>.pkl` | Splits, encoded tensors, masks, and preprocessing metadata |
| `intermediate_files/` | `checkpoints/03_main_model_charge<g>/*.ckpt` | Best checkpoints of the main model (`08_esm2_model_…` for ESM2) |
| `intermediate_files/` | `05_peptdeep_model_charge<g>.pth` (+ companion files) | Saved AlphaPeptDeep models |
| `intermediate_files/` | `07_esm2_{train,val,test}_charge<g>.npy` | Frozen ESM2 residue features (float16) |

All evaluation metrics are computed on the original physical scale (minutes for
RT, Å² for CCS). MRE is the mean of |prediction − true| / |true|, and
`MRE_percent` is 100 × MRE.

### RT calibration (`RT_calibration/`)

| File | Description |
|---|---|
| `intermediate_files/01_shared_peptides_rt.xlsx` | Matched `Retention time1` and `Retention time2` for shared peptides |
| `outputs/02_calibration/00_model_comparison/model_comparison_summary.xlsx` | **Main result:** best method, status, train/val/test metrics, and predictions |
| `outputs/02_calibration/00_model_comparison/RT2_all_three_methods_calibrated_combined.xlsx` | All rows of run 2 with calibrated RTs from all successful methods |
| `outputs/02_calibration/01_linear/`, `02_pchip/`, `03_neural_network/` | Per-method fitting summaries, plots, models, and calibrated full tables |

## Hardware, runtime, and notes

- **Hardware:** A CUDA-capable GPU is strongly recommended for steps 03, 05, 07,
  and 08. On an NVIDIA RTX 4090, full main-model training (step 03 across all
  three charges) takes roughly 15–25 minutes for `CCS_D`/`RT_D`, ~1.5 hours for
  `CCS_L`, and ~3.5–4 hours for `RT_L`.
- **Reproducibility:** Global random seeds are set to `0` (`RANDOM_SEED = 0`)
  with deterministic cuDNN flags and seeded `DataLoader` generators. Small
  numerical differences may still occur across GPU architectures, driver
  versions, or AlphaPeptDeep GPU runs.
- **Unmodified sequences only:** One-hot channels cover the 20 standard amino
  acids plus `U, X, O, B, Z, J`. Strip PTM annotations before running; characters
  outside the alphabet are zero-encoded with a warning, and step 07 stops on
  consecutive unknown tokens.
- **Training-log column names:** In `metrics.csv`, `train_epoch_loss` and
  `val_loss` record relative MAE (identical to `train_epoch_rmae` and
  `val_rmae`), rather than the combined SmoothL1 + relative MAE training loss.
- **AlphaPeptDeep baseline notes:** `AlphaRTModel` is trained directly on
  retention time in minutes (stored in its `rt_norm` column). Both baseline
  models train from scratch on the training split only (`USE_VAL_SPLIT_FOR_TRAINING = False`)
  for fixed epochs without early stopping.
- **Sequence truncation in step 10:** Sequences longer than the maximum training
  length of their charge state are truncated and flagged in `WasTruncated`.

## Correspondence with original script names

| Script in this repository | Original script |
|---|---|
| `01_deduplicate_data.py` | `000_deduplicate_train_set_keep_max_intensity_separatecharge.py` |
| `02_split_and_encode.py` | `001_preprocess_data_separatecharge.py` |
| `03_train_main_model.py` | `002_train_model_separatecharge.py` |
| `04_evaluate_main_model.py` | `003_evaluate_mre_separatecharge.py` |
| `05_train_peptdeep_model.py` | `004_train_peptdeep_{rt,ccs}_model_separatecharge.py` |
| `06_evaluate_peptdeep_model.py` | `005_evaluate_peptdeep_{rt,ccs}_mre_separatecharge.py` |
| `07_extract_esm2_features.py` | `006_extract_esm2_features_separatecharge.py` |
| `08_train_esm2_model.py` | `007_train_esm2_transfer_model_separatecharge.py` |
| `09_evaluate_esm2_model.py` | `008_evaluate_esm2_transfer_mre_separatecharge.py` |
| `10_predict_peptides.py` | `009_predict_mixed_charge_separatecharge.py` |
| `RT_calibration/01_merge_retention_times.py` | `Merge_different_datasets.py` |
| `RT_calibration/02_calibrate_retention_time.py` | `RT_three_methods_compare_safe_fixed.py` |
