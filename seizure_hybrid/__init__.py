"""Hybrid neural-rule seizure detection: revised pipeline for PeerJ CS-2026:03:135371.

Modules
-------
config       configuration loading and run records
io_edf       EDF reading, named-channel selection, re-referencing, filtering, resampling
annotations  TUSZ (.csv_bi / .csv) and BIDS (_events.tsv) seizure annotations
rules        clinically inspired rule features, thresholds and the interpretable rule score
dataset      preprocessing of a whole corpus into a window index and a cache of network inputs
splits       patient-independent splits (TUSZ official, leave-one-patient-out, cross-dataset)
network      CNN-LSTM, imbalance strategies, training with early stopping on validation patients
svm_heads    scaler + PCA + SVM heads on the deep features
experiment   one fold end to end; writes the per-window CSV consumed by scripts/evaluate.py
"""

__version__ = "2.0.0"
