# Legacy code (original submission)

This folder keeps, unchanged, the scripts that produced the numbers in the **original
submission** of PeerJ CS-2026:03:135371. They are kept for transparency only. Their output files
(saved models, predictions, figures, logs) are not included, except the file lists of the
original TUH split (`train_files.txt`, `val_files.txt`) and the TUH hybrid output that the audit
script re-scores (compressed).
**Do not use them to reproduce the revised results**; use the pipeline in the repository root.

While preparing the revision we found the following problems in this code. Each one is fixed
in the new pipeline (`seizure_hybrid/`), as listed in `../REVISION_NOTES.md`.

| # | Problem | Where | Effect on the original manuscript |
|---|---------|-------|-----------------------------------|
| 1 | Siena (BIDS) training/validation split is a random split of 4-s windows; the same validation set selects the checkpoint | `Bids Neural/model.py` | Neighbouring windows of one recording in both sets; optimistic validation scores |
| 2 | Siena test set is 4 recordings (sub-00, sub-05, sub-06, sub-12) | `Bids Neural`, `hybrid Bids` | Table 3 (BIDS) rests on 63 seizure windows from a few seizures |
| 3 | TUH split is random by file; 68 of 108 validation patients also appear in training | `Tuh Neural/completeneural.py` | Table 3 (TUH) is patient-leaky |
| 4 | BIDS rule and hybrid scripts look for `.csv` annotations, but BIDS stores `_events.tsv`; no seizure annotation is loaded | `Bids Rules/rules.py`, `hybrid Bids/hybrid.py` | BIDS rows of Tables 4-5 and Figs. 6-8 measure only background rejection |
| 5 | Rule-only scoring compares `SEIZURE` with labels such as `fnsz`; seizure windows can never count as correct | `Tuh Rules/test_score.py` | Table 4 (TUH) accuracy credits only background windows |
| 6 | Only `sz_foc_ia` mapped to seizure for Siena; TUH hybrid scoring omits `tnsz`, `spsz`, `cnsz`, `seiz` | `Bids Neural/config/settings.py`, `hybrid TUH/evaluate.py` | Real seizures labelled background or always counted wrong |
| 7 | Two different rule engines (binary with 2-s step and event confirmation for Table 4; continuous, non-overlapping, no event logic for Table 5); neither matches Eqs. 22-28 | `Tuh Rules/rules.py` vs `hybrid TUH/hybridrule.py` | Tables 4 and 5 not comparable; Methods describe a different system |
| 8 | "Rhythmicity" = RMS of 2-10 Hz band > 8 µV; fires on 99.5% of TUH windows | `rules.py` | Near-constant contribution to every rule score |
| 9 | Rule engine runs on raw volts without notch or z-score, unlike the text | `rules.py`, `hybridrule.py` | Methods inaccurate |
| 10 | Fusion weight 0.3 (BIDS) vs 0.2 (TUH, and the text); every window fused, not only disagreements as the text says; alpha never chosen on validation data | `hybrid Bids/ruustss.py`, `hybrid TUH/evaluate.py` | Contradiction between text and code |
| 11 | No resampling; channels taken by position (`signals[:19]`), not by name | all loaders | Window timing and channel identity vary across files |
| 12 | TUH network trained for 1 epoch with a different architecture from the paper; global (not channel-wise) z-score in the BIDS pipeline | `completeneural.py`, `Bids Neural/data/preprocessor.py` | TUH model in the paper is not the one that produced the TUH numbers |
| 13 | 50 Hz notch used for TUH (US data, 60 Hz mains) | `Bids Neural/config/settings.py` | Wrong notch frequency for TUH |
| 14 | Single runs reported as exact figures | logs | No variance or confidence intervals |

The saved TUH hybrid output (`hybrid TUH/train1_SVM_RULE_COMBINED_continuous_test.csv.gz`) can be
re-scored with seizure-class metrics by running `../scripts/reproduce_legacy_audit.sh`.
