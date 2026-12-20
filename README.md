# Interpretable rule-neural fusion for clinically inspired EEG seizure detection

Code for the article *“Interpretable Rule-Neural Fusion Framework for Clinically Inspired EEG
Seizure Detection”* by Waqas Ali, Muhammad Shahbaz and Mohammed J. AlGhamdi
(PeerJ Computer Science, manuscript CS-2026:03:135371).

The detector scores every 4-second, 19-channel scalp EEG window in two independent ways:

- a **neural pathway**: a CNN-LSTM extracts 128-d features, which are standardised, reduced
  with PCA and classified by an RBF SVM;
- a **rule pathway**: four clinically inspired rules (repetitive discharges, rhythmicity,
  evolution, synchrony; see [`RULES.md`](RULES.md)) give an interpretable rule score, and
  every alarm reports which rules fired.

Both scores are calibrated on validation patients and combined by **hybrid rule-neural
fusion**: fixed-weight fusion (weight α and threshold chosen on validation patients),
entropy-weighted (dynamic) fusion, or logistic fusion. All detectors are evaluated under
patient-independent protocols on the TUH EEG Seizure Corpus v2.0.3 (official train/dev/eval
partitions) and the Siena Scalp EEG Database (leave-one-patient-out), with window-level,
event-level (SzCORE) and calibration metrics and patient-level bootstrap 95% confidence
intervals.

The repository also contains the tighter, **concept-based neuro-symbolic model** tested in the
article's Supplementary Section S1 (`--model nesy`, see [`NESY.md`](NESY.md)). It is a
supplementary analysis, not the article's method.

> The scripts of the original submission are kept in [`legacy/`](legacy/) with a list of the
> errors found in them. [`REVISION_NOTES.md`](REVISION_NOTES.md) maps every reviewer comment to
> the code that addresses it.

## Pipeline

```
EDF ─► 19 named electrodes ─► common average reference ─► notch (60 Hz TUSZ, 50 Hz Siena)
    ─► band-pass 0.5–40 Hz ─► 256 Hz ─► non-overlapping 4-s windows

neural pathway : channel z-score ─► CNN-LSTM ─► 128-d features ─► scaler ─► PCA (64) ─► SVM ─► calibrated p
rule pathway   : filtered signal in µV ─► 4 rule features ─► thresholds* ─► rule score ─► calibrated r
fusion         : fixed  s = α·p + (1−α)·r  |  dynamic  α_i = α0·(1 − H(p_i))  |  logistic;  threshold*
evaluation     : window and event level (SzCORE), calibration, patient-bootstrap 95% CIs

* fitted on training or validation patients only; test patients are scored once.
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Versions used for the article (Windows 11, CPU only): Python 3.11.18, TensorFlow 2.22.0,
Keras 3.16.0, MNE-Python 1.13.2, NumPy 2.4.6, SciPy 1.17.1, pandas 3.1.2, scikit-learn 1.9.1.
`requirements-lock.txt` lists the versions with which the smoke test passed on Linux.
A GPU is optional; on native Windows TensorFlow runs on the CPU.

## Check the installation (about 8 minutes, simulated data)

```bash
bash tests/smoke_test.sh
```

This builds small simulated corpora in TUSZ and BIDS layout and runs every step. It prints
`SMOKE TEST PASSED`. Its numbers are not results. On Windows, run it from Git Bash or WSL.

## Data

| Dataset | Where | Set in |
|---|---|---|
| TUH EEG Seizure Corpus v2.0.3 | <https://isip.piconepress.com/projects/tuh_eeg/> (free; access is requested with a signed form) | `root` in `configs/tusz.yaml`: the folder containing `train/`, `dev/`, `eval/` |
| Siena Scalp EEG Database | PhysioNet, <https://doi.org/10.13026/5d4a-j060>; BIDS version used here: <https://doi.org/10.5281/zenodo.10640762> | `root` in `configs/siena.yaml`: a BIDS copy (`sub-XX/ses-XX/eeg/*_eeg.edf` + `*_events.tsv`) |

EEG data are not included in this repository.

## Reproduce the article's results

`scripts/run_all.sh` runs every step in order (Linux, macOS, or Git Bash on Windows). Step by step:

```bash
# 1. preprocess once per dataset (writes cache/<dataset>/, including recordings.csv with the
#    reason for every excluded recording and dataset_summary.csv)
python scripts/preprocess.py --config configs/siena.yaml --n-jobs 4
python scripts/preprocess.py --config configs/tusz.yaml  --n-jobs 4

# 2. patient-independent folds (writes splits/<name>.json; the folds used in the article are in splits/)
python scripts/make_splits.py --config configs/siena.yaml      # leave-one-patient-out, 14 folds
python scripts/make_splits.py --config configs/tusz.yaml       # official train/dev/eval

# 3. train and predict (resumable; writes results/<name>/fold_*/)
python scripts/run_experiment.py --config configs/siena.yaml
python scripts/run_experiment.py --config configs/tusz.yaml

# 4. evaluate (writes results/<name>/eval/tables and figures)
python scripts/evaluate.py run --csv results/Siena/windows_all.csv.gz --out results/Siena/eval
python scripts/evaluate.py run --csv results/TUSZ/windows_all.csv.gz  --out results/TUSZ/eval
python scripts/rule_ablation.py --csv results/Siena/windows_all.csv.gz --out results/Siena/eval/tables/rule_ablation.csv
python scripts/rule_ablation.py --csv results/TUSZ/windows_all.csv.gz  --out results/TUSZ/eval/tables/rule_ablation.csv
python scripts/per_type_sensitivity.py --config configs/tusz.yaml \
  --pred results/TUSZ/eval/test_predictions_TUSZ.csv.gz --out results/TUSZ/eval/tables/per_type.csv
```

Supplementary Section S1 (concept-based neuro-symbolic model, jointly trained and two-stage
designs, with interpretability tests): on Windows run
`powershell -ExecutionPolicy Bypass -File scripts\run_nesy_seq.ps1`; the equivalent commands
are in [`NESY.md`](NESY.md).

Any config value can be overridden from the command line, e.g. `--set network.seed=2 --tag seed2`.

## Where each item of the article comes from

| Article | File |
|---|---|
| Table 2: data per partition | `cache/<dataset>/dataset_summary.csv` |
| Table 3: data on which each step is fitted | fixed by the code; patients per role recorded in `fold_*/fold_record.json` |
| Excluded recordings and reasons | `cache/<dataset>/recordings.csv` |
| Tables 5 and 6: window-level results with 95% CIs | `results/<name>/eval/tables/T5_window_level.csv` |
| Table 7: paired comparisons (differences with CIs, McNemar, DeLong) | `paired_comparisons.csv` |
| Table 8: class-imbalance strategies (SVM heads) | `T4_imbalance_strategies.csv` |
| Table 9: event-level results, false alarms per 24 h | `T6_event_level.csv` |
| Table 10: sensitivity by seizure type | `per_type.csv` (`scripts/per_type_sensitivity.py`) |
| Table 11: rule ablation | `rule_ablation.csv` (`scripts/rule_ablation.py`) |
| Table 12: Brier score, log-loss, ECE | `T7_calibration.csv` |
| Disagreement between the network and the rules | `S1_disagreement.csv`, `S1_disagreement_summary.csv` |
| Figures 5–8: ROC/PR with bands, bars with CIs, confusion matrices, reliability diagrams | `results/<name>/eval/figures/` (PNG at 300 dpi and PDF) |
| Supplementary Figures S1 and S2: fusion-weight sweep, risk–coverage curves | `results/<name>/eval/figures/`, `alpha_sweep_<dataset>.csv` |
| Selected α, α0, thresholds and logistic coefficients per fold | `selected_parameters.csv` |
| Rule thresholds per fold | `results/<name>/fold_*/rule_thresholds.csv` |
| Supplementary Table S1: concept-based model (joint = `full`, two-stage = `sequential`) | `results/<name>_final/eval/tables/`, `results/<name>_nesy_seq/interpretability/` |
| Re-scoring of the original submission's TUH output (response to reviewers) | `bash scripts/reproduce_legacy_audit.sh` |

The small result files behind these tables, and the fold assignments, are included in
[`outputs/`](outputs/) and [`splits/`](splits/).

## Further experiments in the code, not reported in the article

`scripts/run_all.sh` also runs a cross-dataset experiment (train on TUSZ, test on Siena;
`configs/cross_tusz_to_siena.yaml`), the network-level imbalance strategies `none`,
`weighted_ce` and `focal`, seed repeats (`scripts/summarise_seeds.py`), further variants of the
concept-based model and a 12-s temporal rule (`--temporal-windows 3`). None of them is
reported in the article.

## Compute and disk

- The network-input cache needs about 39 kB per window (float16), roughly **35 GB per
  1,000 hours** of EEG. Set `cache_dir` to a large disk.
- Preprocessing is parallel (`--n-jobs`). Training streams windows from the cache, so RAM
  needs stay modest; `network.max_windows_per_epoch` bounds the epoch length.
- The full TUSZ run took 14.8 h on a 12th Gen Intel Core i7-12700K with 16 GB RAM (CPU only).
- Every run folder records the full configuration, library versions, patients per role,
  window counts and timings (`run_config.json`, `fold_*/fold_record.json`).

## Repository layout

```
configs/            default.yaml + one file per dataset / experiment
seizure_hybrid/     the pipeline (loading, annotations, rules, splits, network, SVM heads, concept model, folds)
scripts/            command-line steps and helpers
splits/             patient fold assignments used in the article
outputs/            small result files behind the article's tables (see outputs/README.md)
tests/              smoke test on simulated data
legacy/             original submission code, with its known errors listed
```

## Citation

If you use this code, please cite the article once published, the TUH EEG Seizure Corpus
(Shah et al., 2018, *Front. Neuroinform.* 12:83) and the Siena Scalp EEG Database
(Detti, 2020, PhysioNet; Detti et al., 2020, *Processes* 8:846).
