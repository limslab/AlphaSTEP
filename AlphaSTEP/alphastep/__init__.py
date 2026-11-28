"""Shared code of AlphaSTEP, the D/L peptide classification pipeline.

Modules
-------
config      Project directories, global settings, and shared hyperparameters.
paths       Input/output file paths of every pipeline step.
sequences   Sequence encoding, padding masks, preprocessing metadata, datasets.
model       Neural network classifier and batched inference helpers.
training    Seeding, training callbacks, class weights, and evaluation metrics.
homology    Numba-accelerated edit distance for homology filtering.
"""

import os
import warnings

# Allow PyTorch and scikit-learn to load separate OpenMP runtimes on Windows.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# Silence known, harmless Lightning/PyTorch warnings.
warnings.filterwarnings("ignore", message=".*does not have many workers.*")
warnings.filterwarnings("ignore", message=".*is deprecated, use.*TreeSpec.*")
