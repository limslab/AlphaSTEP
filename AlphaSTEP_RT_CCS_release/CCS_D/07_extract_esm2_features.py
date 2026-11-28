"""Step 07 (optional) - Extract ESM2 residue features of the step-02 splits.

Purpose
-------
Pass every peptide once through the frozen protein language model ESM2
(esm2_t12_35M_UR50D, 480 features per residue) and store the last-layer
embedding of every residue position. The model is loaded from
models/esm2_t12_35M_UR50D if present, otherwise downloaded from Hugging Face.
The feature files are large (rows x max length x 480 x 2 bytes).

Inputs
------
CCS_D/intermediate_files/02_split_{train,val,test}_charge<g>.xlsx       Step 02
CCS_D/intermediate_files/02_preprocessing_charge<g>.pkl                  Step 02

Outputs
-------
CCS_D/intermediate_files/07_esm2_{train,val,test}_charge<g>.npy         float16 features
CCS_D/intermediate_files/07_esm2_metadata_charge<g>.json                 ESM2 model and hidden size

Usage
-----
python CCS_D/07_extract_esm2_features.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repository root

from alphastep_rtccs.steps import extract_esm2  # noqa: E402

# =============================================================================
# Configuration
# =============================================================================

TARGET = "ccs_d"
CHARGE_GROUPS = ("2", "3", "4")
ESM_BATCH_SIZE = 16


def main():
    extract_esm2.run(TARGET, CHARGE_GROUPS, batch_size=ESM_BATCH_SIZE)


if __name__ == "__main__":
    main()
