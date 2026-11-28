"""Shared code of AlphaSTEP RT/CCS, the charge-specific peptide retention-time
and collision-cross-section (CCS) prediction pipelines.

Modules
-------
config      directories and settings shared by all steps
targets     target definitions (retention time and CCS)
columns     column-name detection in user tables
sequences   one-hot encoding, padding masks, preprocessing metadata, datasets
model       neural network and batched inference
training    seeding, callbacks, and the shared training loop
evaluation  regression metrics and result tables
paths       input/output file names of every step
peptdeep    helpers for the AlphaPeptDeep baseline models
esm         ESM2 residue features
calibration retention-time calibration between two LC-MS runs (RT_calibration/)
steps       implementation of the pipeline steps called by the scripts
"""
