#!/usr/bin/env bash
# Re-scores the ORIGINAL submission's saved TUH hybrid output with seizure-class metrics.
# Reproduces the audit numbers quoted in the response to reviewers (SVM sensitivity ~3%,
# AUROC ~0.50; rules 45% / 0.68; hybrid 27% / 0.68). Fixed alpha 0.2 and threshold 0.5,
# no calibration: this mirrors the original code and is NOT a valid evaluation protocol.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/legacy_audit
mkdir -p "$OUT"
python scripts/evaluate.py convert-legacy \
  --csv "legacy/hybrid TUH/train1_SVM_RULE_COMBINED_continuous_test.csv.gz" \
  --dataset TUSZ-legacy --out "$OUT/tuh_legacy.csv"
python scripts/evaluate.py run --csv "$OUT/tuh_legacy.csv" --out "$OUT" --neural-cols p_svm \
  --no-calibration --fixed-alpha 0.2 --fixed-threshold 0.5 --n-boot 1000 --n-boot-auc 100
