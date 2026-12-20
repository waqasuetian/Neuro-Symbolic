# Result files behind the article

Small files copied from the runs that produced the article's tables. EEG data, window caches,
per-window predictions and trained weights are not included.

| Folder | Files | From |
|---|---|---|
| `TUSZ/`, `Siena/` | `dataset_summary.csv`, `recordings.csv` (every recording, with the reason for each exclusion); TUSZ also `duplicate_recordings.csv` | `cache/<dataset>/` |
| `TUSZ/fold_*/`, `Siena/fold_*/` | `fold_record.json` (patients per role, window counts, versions), `rule_thresholds.csv` | `results/<name>/fold_*/` |
| `TUSZ/eval/tables/`, `Siena/eval/tables/` | `T4_imbalance_strategies.csv`, `T5_window_level.csv`, `T6_event_level.csv`, `T7_calibration.csv`, `paired_comparisons.csv`, `S1_disagreement*.csv`, `alpha_sweep_*.csv`, `per_patient_*.csv`, `selected_parameters.csv`, `rule_ablation.csv`; TUSZ also `per_type.csv` | `results/<name>/eval/tables/` |
| `TUSZ_final/`, `Siena_final/` | `eval/tables/*.csv` and `interpretability/*.csv` of the concept-based model (Supplementary Table S1) | `results/<name>_final/eval/tables/`, `results/<name>_nesy_seq/interpretability/` |

The patient fold assignments are in `../splits/`.
