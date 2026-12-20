# Revision notes (PeerJ Computer Science, CS-2026:03:135371)

This file links each reviewer comment to the code that addresses it and lists the errors found
in the code of the original submission. Comment numbers follow the response to reviewers:
R1, R2, R3 are Reviewers 1, 2 and 3; B, E, V and A are Basic reporting, Experimental design,
Validity of the findings and Additional comments (Reviewer 3's comments are numbered R3-1 to
R3-11). The original scripts are in `legacy/`; `legacy/README.md` describes them.

## Reviewer comments → code

| Comment | What the code does | Where |
|---|---|---|
| R1-B1, R3-3, R3-4: accuracy is misleading under class imbalance | Reports sensitivity, specificity, PPV, F1, balanced accuracy, MCC, AUROC and AUPRC with patient-bootstrap 95% CIs and an all-background reference row; accuracy is kept only as a column | `scripts/evaluate.py` (T5) |
| R1-B2: "neuro-symbolic" is used loosely | The article's method is named hybrid rule-neural fusion. A concept-based neuro-symbolic model tests a tighter integration (Supplementary Section S1): the network predicts clinical concepts and weighted clauses based on the ACNS 2021 criteria compute the decision; it is trained jointly or in two stages, with ablations and interpretability tests | `NESY.md`, `seizure_hybrid/nesy.py`, `scripts/nesy_interpretability.py`, `scripts/run_nesy_seq.ps1` |
| R1-E1, R3-9: subject-independent splits | TUSZ official train/dev/eval with an overlap check; Siena leave-one-patient-out with one validation patient per fold; every fold is checked before training; scaler, PCA, SVM, rule thresholds, calibration, decision thresholds and fusion weights are fitted on training or validation patients only; folds are saved to `splits/*.json` | `seizure_hybrid/splits.py`, `seizure_hybrid/experiment.py`, `scripts/make_splits.py`, `scripts/check_tusz_partitions.py` |
| R1-V1: class imbalance | Network trained with a class-balanced sampler (three background windows per seizure window); SVM heads: plain, class-weighted and SMOTE (training-patient features only); the head and every decision threshold are chosen on validation patients | `seizure_hybrid/network.py`, `seizure_hybrid/svm_heads.py`, `scripts/evaluate.py` (T4) |
| R1-V2, R3-6: hybrid vs network; hybrid recall | Every detector is scored with the same metrics on the same windows; paired comparisons (patient-bootstrap CIs of the differences, McNemar, DeLong); sensitivity by seizure type; disagreement between the network and the rules | `scripts/evaluate.py`, `scripts/per_type_sensitivity.py` |
| R1-V2, R3-8: TestScore | Removed. Brier score, log-loss, expected calibration error (10 bins), reliability diagrams and risk–coverage curves; Platt scaling for the network and fused scores and isotonic regression for the rule score, fitted on validation patients | `scripts/evaluate.py` (T7, figures) |
| R1-A2: figures | ROC and precision–recall curves with patient-bootstrap 95% bands, bar charts with CI error bars, confusion matrices | `scripts/evaluate.py` |
| R2-E1: preprocessing detail | Electrodes, reference, notch frequency, band-pass and resampling are explicit in the configuration and recorded with every run | `configs/*.yaml`, `preprocess_record.json`, `fold_record.json` |
| R3-1: "dynamic" fusion | Fixed-weight fusion with α chosen on validation patients and a full α sweep; entropy-weighted (dynamic) fusion α_i = α0 (1 − H(p_i)); logistic fusion | `scripts/evaluate.py` |
| R3-2, R3-5: generalisation | Generalisation is measured on patients not seen in training, within each dataset. A cross-dataset configuration is included but not reported in the article | `seizure_hybrid/splits.py`, `configs/cross_tusz_to_siena.yaml` |
| R3-7: inconsistent sample sizes | One window index per dataset; every detector is scored on the same windows; `dataset_summary.csv` gives patients, recordings, hours, seizures and windows per partition | `seizure_hybrid/dataset.py` |
| R3-10: sensitivity, disagreement, practical use | Sensitivity by seizure type; event-level sensitivity and false alarms per 24 h (SzCORE); disagreement tables; rule ablation | `scripts/per_type_sensitivity.py`, `scripts/evaluate.py` (T6, S1), `scripts/rule_ablation.py` |

## Errors found in the original code → fixes

| Legacy item (`legacy/README.md`) | Fix |
|---|---|
| 1–3 Leaky splits | Patient-independent splits only (above) |
| 4 BIDS annotations not loaded | `annotations.bids_seizures` reads `_events.tsv`; a missing annotation file stops that recording with a logged reason instead of becoming "all background"; `evaluate.py` warns if a test fold has no seizures |
| 5 Rule scoring never credits seizures | All scoring uses one binary label `y` |
| 6 Seizure types dropped | Every TUSZ non-background label and every BIDS `sz*` event is a seizure; the type is kept in `seizure_type` |
| 7–9 Two rule engines, RMS "rhythmicity", raw volts | One rule engine on µV after the common preprocessing, on the same windows as the network; see `RULES.md` |
| 10 α inconsistent and never validated | α and every threshold chosen on validation patients; values saved per fold |
| 11 No resampling, channels by position | Polyphase resampling to 256 Hz; 19 electrodes selected by name (T7/T8/P7/P8 aliases handled); common average reference |
| 12 Different TUH network; global z-score | One architecture and recipe for both datasets; channel-wise z-score; early stopping on validation patients |
| 13 Wrong notch for TUH | 60 Hz (TUSZ), 50 Hz (Siena) |
| 14 Single runs | Patient-bootstrap CIs everywhere; seed repeats available (`--set network.seed=N`, `scripts/summarise_seeds.py`) |

## Implementation notes

- The network has one sigmoid output unit and is trained with the class-balanced sampler
  (all seizure windows plus three background windows per seizure window, redrawn every epoch).
- SVM outputs are passed through a sigmoid of the decision function and calibrated on
  validation patients.
- The SVM is trained on at most 20,000 training windows (at least 50 seizure windows), because
  an RBF SVM does not scale to the full TUSZ training set.
- The minimum-duration rule is not part of the window-level rule score; the same event-level
  merging is applied to every detector during event-level scoring (see `RULES.md`).
- The concept-based model shares the CNN-LSTM trunk and training recipe with the neural
  pathway and is calibrated and thresholded on validation patients like every other detector.

## Fixes after the first runs on the real data (7–8 December 2026)

- **TUSZ files outside train/dev/eval.** EDF files elsewhere under the TUSZ root (for example
  an old merged `test` folder) were indexed with partition `unknown` and could join the
  validation or test set of their patient. `load_index` now ignores them, the dataset summary
  keeps them out, and `scripts/check_tusz_partitions.py` lists them and removes their windows
  from a finished run.
- **DeLong overflow on Windows.** With 32-bit integers, `m * n` in the DeLong test overflowed
  once a test set had more than about 2^31 positive-negative pairs. The counts are now Python
  integers.
- **Concept-based model.** The first design (`full`: joint training, learned literal
  exponents, unbounded evolution thresholds) collapsed on TUSZ to a single repurposed concept
  (`NESY.md` gives the evidence). The two-stage design (`sequential`) fixes the literal
  exponents at 1, bounds the evolution thresholds to clinical ranges, trains the concepts
  first and fits the logic on the frozen concepts. Supplementary Table S1 reports both
  ("joint" and "two-stage").

## Tests

`tests/smoke_test.sh` runs every step on simulated EDF files that reproduce the awkward parts
of both corpora (mixed sampling rates, channel-name variants, extra channels, shuffled channel
order, `.csv_bi` and `events.tsv` annotations), including the concept-based model variants,
cross-dataset reuse, the merged evaluation and the interpretability tests.
