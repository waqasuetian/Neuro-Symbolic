#!/usr/bin/env bash
# End-to-end test on SIMULATED EEG (about 8 minutes on a laptop CPU). Nothing here is a result.
set -euo pipefail
cd "$(dirname "$0")/.."
export TF_CPP_MIN_LOG_LEVEL=2
OUT=smoke_test_out
rm -rf "$OUT"
python scripts/make_synthetic_data.py --out "$OUT/synthetic" --minutes 8
for C in tusz_synth siena_synth; do
  python scripts/preprocess.py --config tests/configs/$C.yaml --n-jobs 2
done
for C in tusz_synth siena_synth cross_synth; do
  python scripts/make_splits.py --config tests/configs/$C.yaml --out-dir "$OUT/splits"
done
python scripts/run_experiment.py --config tests/configs/tusz_synth.yaml  --splits-dir "$OUT/splits" --results-dir "$OUT/results"
python scripts/run_experiment.py --config tests/configs/siena_synth.yaml --splits-dir "$OUT/splits" --results-dir "$OUT/results"
python scripts/run_experiment.py --config tests/configs/cross_synth.yaml --splits-dir "$OUT/splits" --results-dir "$OUT/results" \
  --reuse-from "$OUT/results/TUSZ-synthetic/fold_official"
for N in TUSZ-synthetic Siena-synthetic TUSZ-to-Siena-synthetic; do
  python scripts/evaluate.py run --csv "$OUT/results/$N/windows_all.csv.gz" --out "$OUT/results/$N/eval" \
    --simulated --n-boot 200 --n-boot-auc 20 --neural-cols p_svm_plain,p_svm_balanced,p_svm_smote,p_cnn
done
python scripts/per_type_sensitivity.py --config tests/configs/siena_synth.yaml \
  --pred "$OUT/results/Siena-synthetic/eval/test_predictions_Siena-synthetic.csv.gz" \
  --out "$OUT/results/Siena-synthetic/eval/tables/per_type.csv"
python scripts/rule_ablation.py --csv "$OUT/results/Siena-synthetic/windows_all.csv.gz" --out "$OUT/rule_ablation_check.csv"
python scripts/summarise_seeds.py "$OUT/results/Siena-synthetic/eval" "$OUT/results/TUSZ-synthetic/eval" \
  --out "$OUT/seed_summary_check.csv"
# ---- neuro-symbolic model (all six variants on TUSZ, three on Siena, cross-dataset by reuse)
python scripts/run_experiment.py --config tests/configs/tusz_synth.yaml --model nesy --tag nesy \
  --splits-dir "$OUT/splits" --results-dir "$OUT/results" \
  --set 'nesy.variants=[sequential,seq_frozen_logic,seq_no_evolution,seq_dense_head,joint,full,no_concept_loss,dense_head,frozen_logic,no_evolution,distill]'
python scripts/run_experiment.py --config tests/configs/siena_synth.yaml --model nesy --tag nesy \
  --splits-dir "$OUT/splits" --results-dir "$OUT/results" --set 'nesy.variants=[sequential,seq_dense_head,full]'
python scripts/run_experiment.py --config tests/configs/cross_synth.yaml --model nesy --tag nesy \
  --splits-dir "$OUT/splits" --results-dir "$OUT/results" \
  --set 'nesy.variants=[sequential,seq_frozen_logic,seq_no_evolution,seq_dense_head,joint,full,no_concept_loss,dense_head,frozen_logic,no_evolution,distill]' \
  --reuse-from "$OUT/results/TUSZ-synthetic_nesy/fold_official"
for N in TUSZ-synthetic Siena-synthetic TUSZ-to-Siena-synthetic; do
  python scripts/merge_runs.py --base "$OUT/results/$N/windows_all.csv.gz" \
    --add "$OUT/results/${N}_nesy/windows_all.csv.gz" --out "$OUT/results/${N}_all/windows_all.csv.gz"
  EXTRA=p_nesy_sequential,p_nesy_seq_dense_head,p_nesy_full
  [ "$N" != Siena-synthetic ] && EXTRA=$EXTRA,p_nesy_seq_frozen_logic,p_nesy_seq_no_evolution,p_nesy_joint,p_nesy_no_concept_loss,p_nesy_distill
  python scripts/evaluate.py run --csv "$OUT/results/${N}_all/windows_all.csv.gz" --out "$OUT/results/${N}_all/eval" \
    --simulated --n-boot 200 --n-boot-auc 20 --neural-cols p_svm_plain,p_svm_balanced,p_svm_smote,p_cnn \
    --extra-systems "$EXTRA" --temporal-windows 3
  python scripts/nesy_interpretability.py --run-dir "$OUT/results/${N}_nesy" --out "$OUT/results/${N}_nesy/interpretability"
done
echo "SMOKE TEST PASSED"
