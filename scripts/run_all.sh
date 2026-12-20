#!/usr/bin/env bash
# Every experiment in the revised manuscript, in order. Edit `root` in configs/tusz.yaml and
# configs/siena.yaml first. Expect many hours on a CPU for TUSZ; Siena is much faster.
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=${JOBS:-4}

# 1. preprocessing (once)
python scripts/preprocess.py --config configs/siena.yaml --n-jobs "$JOBS"
python scripts/preprocess.py --config configs/tusz.yaml  --n-jobs "$JOBS"

# 2. patient-independent splits (commit splits/*.json with the paper)
python scripts/make_splits.py --config configs/siena.yaml
python scripts/make_splits.py --config configs/tusz.yaml
python scripts/make_splits.py --config configs/cross_tusz_to_siena.yaml   # cross-dataset: not reported in the article

# 3. main experiments (balanced sampler; three SVM heads compared on validation data)
python scripts/run_experiment.py --config configs/siena.yaml
python scripts/run_experiment.py --config configs/tusz.yaml
python scripts/run_experiment.py --config configs/cross_tusz_to_siena.yaml \
  --reuse-from results/TUSZ/fold_official

# 4. evaluation: tables T4-T7, S1, figures
for NAME in Siena TUSZ TUSZ-to-Siena; do
  python scripts/evaluate.py run --csv "results/$NAME/windows_all.csv.gz" --out "results/$NAME/eval"
done
for NAME in Siena TUSZ; do
  python scripts/rule_ablation.py --csv "results/$NAME/windows_all.csv.gz" --out "results/$NAME/eval/tables/rule_ablation.csv"
done
python scripts/per_type_sensitivity.py --config configs/tusz.yaml \
  --pred results/TUSZ/eval/test_predictions_TUSZ.csv.gz --out results/TUSZ/eval/tables/per_type.csv

# 5. network imbalance strategies on Siena (not reported in the article; it uses the balanced sampler)
for S in none weighted_ce focal; do
  python scripts/run_experiment.py --config configs/siena.yaml --set network.imbalance=$S --tag "$S"
  python scripts/evaluate.py run --csv "results/Siena_$S/windows_all.csv.gz" --out "results/Siena_$S/eval"
done

# 6. seed repeats (mean +/- SD) on Siena (not reported in the article)
for SEED in 1 2 3; do
  python scripts/run_experiment.py --config configs/siena.yaml --set network.seed=$SEED --tag "seed$SEED"
  python scripts/evaluate.py run --csv "results/Siena_seed$SEED/windows_all.csv.gz" --out "results/Siena_seed$SEED/eval"
done
python scripts/summarise_seeds.py results/Siena/eval results/Siena_seed*/eval --out results/Siena_seeds.csv

# 7. concept-based neuro-symbolic model (NESY.md; Supplementary Section S1). `sequential` is the two-stage model: stage 1 trains the
#    concept model once per fold; the seq_* heads reuse it and cost minutes each.
SEQ=sequential,seq_frozen_logic,seq_no_evolution,seq_dense_head
python scripts/run_experiment.py --config configs/siena.yaml --model nesy --tag nesy \
  --set "nesy.variants=[$SEQ,joint,full,no_concept_loss,distill]"
python scripts/run_experiment.py --config configs/tusz.yaml  --model nesy --tag nesy --set "nesy.variants=[$SEQ]"
python scripts/run_experiment.py --config configs/tusz.yaml  --model nesy --tag nesy_joint --set "nesy.variants=[joint]"
python scripts/run_experiment.py --config configs/cross_tusz_to_siena.yaml --model nesy --tag nesy \
  --reuse-from results/TUSZ_nesy/fold_official --set "nesy.variants=[$SEQ]"
for NAME in Siena TUSZ TUSZ-to-Siena; do
  python scripts/merge_runs.py --base "results/$NAME/windows_all.csv.gz" \
    --add "results/${NAME}_nesy/windows_all.csv.gz" --out "results/${NAME}_all/windows_all.csv.gz"
  EXTRA=p_nesy_sequential,p_nesy_seq_frozen_logic,p_nesy_seq_no_evolution,p_nesy_seq_dense_head
  [ "$NAME" = Siena ] && EXTRA=$EXTRA,p_nesy_joint,p_nesy_full,p_nesy_no_concept_loss,p_nesy_distill
  python scripts/evaluate.py run --csv "results/${NAME}_all/windows_all.csv.gz" --out "results/${NAME}_all/eval" \
    --extra-systems "$EXTRA" --temporal-windows 3
  python scripts/nesy_interpretability.py --run-dir "results/${NAME}_nesy" --out "results/${NAME}_nesy/interpretability"
done
for SEED in 1 2 3; do
  python scripts/run_experiment.py --config configs/siena.yaml --model nesy --tag "nesy_seed$SEED" \
    --set network.seed=$SEED --set 'nesy.variants=[sequential]'
done
