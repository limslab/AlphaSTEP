# AlphaSTEP

**AlphaSTEP** is a sequence-only deep-learning framework for analyzing **STEP (D-amino-acid-containing) peptides** and canonical **L-peptides** from LC-MS/IM-MS proteomics data. This repository contains the full code, datasets, example outputs, and step-by-step protocols for two complementary modeling suites:

1. **D-/L-Peptide Classification & Interpretability (`AlphaSTEP/AlphaSTEP/`)** — A tri-branch Transformer/CNN/BiLSTM classifier that distinguishes D-peptides from L-peptides directly from unmodified amino-acid sequences, including homology filtering, out-of-fold label-conflict screening, optional ESM2 model variants, five-fold cross-validation, and per-residue permutation SHAP analysis.
2. **Charge-Specific RT & CCS Prediction + RT Calibration (`AlphaSTEP_RT_CCS_release/AlphaSTEP_RT_CCS_release/`)** — Independent charge-specific (2+, 3+, 4+) deep-learning regression models predicting liquid-chromatography **retention time (RT, minutes)** and ion-mobility **collision cross section (CCS, Å²)** separately for D-peptides (`RT_D/`, `CCS_D/`) and L-peptides (`RT_L/`, `CCS_L/`), benchmarked against AlphaPeptDeep (`AlphaRTModel` / `AlphaCCSModel`) and frozen ESM2 variants, alongside a cross-run RT calibration suite (`RT_calibration/`).

All pipelines use a unified global random seed (`RANDOM_SEED = 0`) for reproducible splits and model training.

---

## Repository Structure

```text
AlphaSTEP_Model_data_final/
├── README.md                                        This overview document
├── LICENSE                                          GNU General Public License v3.0 (GPL-3.0)
├── AlphaSTEP/
│   └── AlphaSTEP/                                   Subproject 1: D-/L-peptide classification
│       ├── 01_clean_homologous_sequences.py … 11_cross_validation.py
│       ├── 07_2_*, 08_2_*, 07_3_*, 08_3_*           Optional ESM2 classifier variants
│       ├── alphastep/                               Shared package modules
│       ├── data/                                    Input Excel tables (D_peptides, L_peptides, peptides_to_predict)
│       ├── outputs/                                 Bundled result Excel tables (evaluation summaries, predictions, screened set)
│       ├── AlphaSTEP_step-by-step_protocol_EN_updated.docx
│       ├── requirements.txt
│       └── README.md                                Detailed guide (inputs, outputs, columns, runtime)
└── AlphaSTEP_RT_CCS_release/
    └── AlphaSTEP_RT_CCS_release/                    Subproject 2: RT & CCS prediction and RT calibration
        ├── RT_D/                                    D-peptide retention-time pipeline (steps 01–10)
        ├── RT_L/                                    L-peptide retention-time pipeline (steps 01–10)
        ├── CCS_D/                                   D-peptide CCS pipeline (steps 01–10)
        ├── CCS_L/                                   L-peptide CCS pipeline (steps 01–10)
        ├── RT_calibration/                          Two-run LC-MS retention-time calibration (steps 01–02)
        ├── alphastep_rtccs/                         Shared package modules
        ├── AlphaSTEP_RT_CCS_step-by-step_protocol_EN_updated.docx
        ├── requirements.txt
        ├── requirements-lock.txt
        └── README.md                                Detailed guide (inputs, outputs, columns, runtime)
```

---

## Subprojects & Detailed Documentation

- **Classification Suite:** See [`AlphaSTEP/AlphaSTEP/README.md`](AlphaSTEP/AlphaSTEP/README.md) for full installation instructions, script descriptions, input Excel schemas, every output Excel/CSV/figure definition, and SHAP / cross-validation guidance.
- **RT/CCS Regression & Calibration Suite:** See [`AlphaSTEP_RT_CCS_release/AlphaSTEP_RT_CCS_release/README.md`](AlphaSTEP_RT_CCS_release/AlphaSTEP_RT_CCS_release/README.md) for the unified 10-step workflow across `RT_D`, `RT_L`, `CCS_D`, and `CCS_L`, instructions on changing `INPUT_FILE` for custom datasets, full output Excel column definitions, and `RT_calibration` details.

---

## Bundled Input Datasets

All input workbooks use standard unmodified 20-amino-acid sequences in their first worksheet:

| Subproject / Pipeline | Input Excel File | Key Columns | Rows |
|---|---|---|---:|
| Classification (`AlphaSTEP`) | `AlphaSTEP/AlphaSTEP/data/D_peptides.xlsx` | `Sequence` | 45,666 |
| Classification (`AlphaSTEP`) | `AlphaSTEP/AlphaSTEP/data/L_peptides.xlsx` | `Sequence` | 206,579 |
| Classification (`AlphaSTEP`) | `AlphaSTEP/AlphaSTEP/data/peptides_to_predict.xlsx` | `Sequence` | 2,939 |
| D-peptide RT (`RT_D`) | `AlphaSTEP_RT_CCS_release/.../RT_D/data/D_peptides.xlsx` | `Sequence`, `Charge`, `Retention time`, `Intensity` | 73,479 |
| L-peptide RT (`RT_L`) | `AlphaSTEP_RT_CCS_release/.../RT_L/data/L_peptides.xlsx` | `Sequence`, `Charge`, `Retention time`, `Intensity` | 777,207 |
| D-peptide CCS (`CCS_D`) | `AlphaSTEP_RT_CCS_release/.../CCS_D/data/D_peptides.xlsx` | `Sequence`, `Charge`, `CCS`, `Intensity` | 42,861 |
| L-peptide CCS (`CCS_L`) | `AlphaSTEP_RT_CCS_release/.../CCS_L/data/L_peptides.xlsx` | `Sequence`, `Charge`, `CCS`, `Intensity` | 433,669 |
| RT/CCS Prediction Example | `AlphaSTEP_RT_CCS_release/.../<PIPELINE>/data/predict_input_example.xlsx` | `Sequence`, `Charge` | 30 each |
| RT Calibration | `AlphaSTEP_RT_CCS_release/.../RT_calibration/data/*.xlsx` | `Sequence`, `Charge`, `Retention time`, `Intensity` | 4 tables |

To run on your own Excel file without renaming it, update the `INPUT_FILE` variable in the `Configuration` section at the top of `<PIPELINE>/01_deduplicate_data.py`, `<PIPELINE>/10_predict_peptides.py`, or `AlphaSTEP/AlphaSTEP/09_predict_peptides.py`.

---

## Quick Start

### 1. D-/L-Peptide Classification (`AlphaSTEP`)

```bash
cd AlphaSTEP/AlphaSTEP
conda create -n alphastep python=3.12 -y
conda activate alphastep
pip install -r requirements.txt

# Run core steps 01–11 in numerical order
python 01_clean_homologous_sequences.py
python 02_merge_dataset.py
python 03_preprocess_dataset.py
python 06_screen_label_conflicts.py
python 07_train_screened_model.py
python 08_evaluate_screened_model.py
python 09_predict_peptides.py
```

### 2. Charge-Specific RT / CCS Prediction (`AlphaSTEP_RT_CCS_release`)

```bash
cd AlphaSTEP_RT_CCS_release/AlphaSTEP_RT_CCS_release
conda create -n alphastep-rtccs python=3.12 -y
conda activate alphastep-rtccs
pip install -r requirements.txt

# Replace <PIPELINE> with RT_D, RT_L, CCS_D, or CCS_L
PIPELINE=RT_D
for s in 01 02 03 04 10; do python ${PIPELINE}/${s}_*.py || break; done
```

For Windows with an NVIDIA GPU, install the CUDA PyTorch wheel first before running `pip install -r requirements.txt` (see each subproject `README.md` for exact commands). For offline ESM2 runs, place `facebook/esm2_t12_35M_UR50D` files inside `<subproject>/models/esm2_t12_35M_UR50D/`.

---

## Bundled Example Results (`outputs/`)

Each subproject's `outputs/` folder contains the Excel tables produced by a complete `RANDOM_SEED = 0` run on Linux (NVIDIA RTX 4090):

- **Classification (`AlphaSTEP/AlphaSTEP/outputs/`):**
  - `05_evaluation_summary_charge2.xlsx` & `05_test_predictions_charge2.xlsx` — Unscreened baseline model metrics and per-peptide test predictions.
  - `06_screened_dataset_charge2.xlsx` — Screened dataset (`x`, `y`) after five-fold out-of-fold label-conflict filtering.
  - `08_evaluation_summary_charge2.xlsx` & `08_test_predictions_charge2.xlsx` — Final screened tri-branch model metrics and test predictions.
  - `09_predictions_charge2.xlsx` — Predicted labels and D-peptide probabilities for `data/peptides_to_predict.xlsx`.
- **RT & CCS Prediction (`AlphaSTEP_RT_CCS_release/AlphaSTEP_RT_CCS_release/<PIPELINE>/outputs/`):**
  - `02_preprocessing_summary_all_charges.xlsx` — Split sizes, training target mean/SD, and maximum padded lengths.
  - `04_test_summary_*.xlsx` & `04_test_predictions_*.xlsx` — Main tri-branch model test metrics and per-peptide errors.
  - `05_peptdeep_internal_test_charge<g>.xlsx`, `06_peptdeep_test_summary_*.xlsx`, & `06_peptdeep_test_predictions_*.xlsx` — AlphaPeptDeep baseline metrics and predictions.
  - `10_predictions.xlsx` — Mixed-charge predictions for `data/predict_input_example.xlsx`.

Optional ESM2 model scripts (`07_2`–`08_3` in `AlphaSTEP`, and `07`–`09` in `AlphaSTEP_RT_CCS_release`) are included in the codebase for reproducibility; their Excel outputs are omitted from the bundled `outputs/` folders.

---

## License

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see the [`LICENSE`](LICENSE) file for the full license text.
