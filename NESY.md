# The neuro-symbolic model (`--model nesy`)

This model is the supplementary analysis of the article (Supplementary Section S1,
Table S1). The article's method is hybrid rule-neural fusion, in which the network and the rule
engine score each window independently and their calibrated scores are fused. Reviewer 1
pointed out that such decision-level fusion is only loosely neuro-symbolic. This model tests
whether a tighter integration helps: the clinical rules are **inside** the model, the network
predicts named EEG concepts, and the seizure decision is computed from those concepts by
weighted logical clauses that encode the ACNS 2021 definition of an electrographic seizure.

In Kautz's taxonomy this is a type-3/type-4 system (Neuro | Symbolic with a differentiable
symbolic layer, and symbolic knowledge compiled into training). It is a concept bottleneck
model (Koh et al., 2020) whose task head is a weighted fuzzy-logic program (compare Logical
Neural Networks, Riegel et al., 2020; Deep Concept Reasoner, Barbiero et al., 2023).

## Architecture

```
4-s, 19-channel EEG ─► CNN-LSTM trunk (same as the hybrid) ─► 128-d ─► dense + sigmoid
                                                                         │
                         neural predicates: discharges, rhythmic, field  (truth degrees in [0,1])
                                                                         │
line-length ratio, |frequency shift| ─► evolution atom (bounded thresholds) ─► evolving
                                                                         │
                                    ClinicalLogic (weighted clauses, noisy-OR) ─► P(ictal)
```

### Concepts and their weak labels

| Predicate | Meaning (ACNS 2021 / clinical reading) | Weak label from the rule engine |
|---|---|---|
| `discharges` | repetitive epileptiform discharges | ≥ 10 detected discharges in one channel in 4 s (2.5 Hz; fixed) |
| `rhythmic` | sustained rhythmic activity | rhythmicity score ≥ threshold tuned on training patients |
| `field` | spatially coherent involvement of several channels | synchrony score ≥ threshold tuned on training patients |
| `evolving` | change in frequency or amplitude | not learned from EEG: computed from the measured line-length ratio and dominant-frequency shift with two thresholds |

### The logic layer

```
body_k   = Π_i x_i                          each clause is the conjunction the definition states
P(ictal) = 1 − (1 − w0) Π_k (1 − w_k · body_k)
```

| Clause | Literals | Clinical reading |
|---|---|---|
| c1 | discharges ∧ field | repetitive discharges with a field (ACNS criterion A) |
| c2 | rhythmic ∧ evolving ∧ field | evolving rhythmic activity (ACNS criterion B) |
| c3 | rhythmic ∧ field | sustained rhythmic activity without measured evolution |

Learned: the clause weights `w_k` (how much evidence each criterion carries), the leak `w0`,
and the two evolution thresholds, which stay inside clinical ranges (line-length ratio
1.1–3.0, frequency shift 0.5–4.0 Hz; `evolution_bounds`). The literals of a clause are not
weighted: a clause cannot drop part of the clinical criterion it stands for.

The temporal criterion (ACNS: ≥ 10 s) is applied at decision time: `evaluate.py
--temporal-windows 3` requires three consecutive ictal 4-s windows (12 s), a
signal-temporal-logic "always" whose robustness is the minimum score over the three windows.
It delays each alarm by 8 s and removes isolated false alarms.

### Training in two stages (`sequential`; “two-stage” in Table S1)

1. **Stage 1** trains the trunk and the concept head on the concept labels alone, with early
   stopping on the mean validation AUROC of the three concepts. It is saved once per fold
   (`nesy_stage1.weights.h5`).
2. **Stage 2** freezes the trunk and the concept head and fits the logic (clause weights, leak,
   evolution thresholds) to the seizure labels, with early stopping on validation AUROC
   (`stage2`: up to 5 epochs of 60,000 windows; minutes, not hours).

Because the seizure decision is fitted after the concepts are fixed, it can only use what the
concepts encode, so a concept cannot be repurposed as a hidden seizure detector. This is the
sequential concept bottleneck of Koh et al. (2020), and the remedy they and Mahinpei et al.
(2021) give for concept leakage.

### Joint training with learned literal weights (the first design, `full`; “joint” in Table S1)

The first design trained everything jointly (seizure loss + 0.3 × concept loss) and also learned
an exponent for every literal and unbounded evolution thresholds. On TUSZ it reached a good
balanced accuracy, but the interpretability tests showed that its logic had collapsed:

- the exponents of `field` and `evolving` went to 0 and the evolution thresholds below 0, so
  both clauses that survived reduced to `rhythmic` alone, and clause c1 was switched off;
- deleting `rhythmic` removed every alarm, deleting the other concepts removed none;
- the `rhythmic` output tracked the seizure label (AUROC 0.81) far better than its own rule
  label (0.57): it had become an unnamed seizure detector;
- thresholding the concepts at 0.5 dropped balanced accuracy from 0.74 to 0.59, so the decision
  relied on information carried by low, soft concept values.

That is the leakage that concept models are known to suffer under joint training. `full` is
kept as an ablation: it shows what the constraints and the two-stage training cost in accuracy
and buy in faithfulness.

## Variants

| Variant | What changes | Question it answers |
|---|---|---|
| `sequential` | the two-stage model (Table S1) | — |
| `seq_frozen_logic` | same concepts; w_k = 1, w0 = 0.01, thresholds at their initial values | do learned clause weights help over the hand-written ACNS rules? |
| `seq_no_evolution` | same concepts; clause c2 removed | does the evolution criterion add anything? |
| `seq_dense_head` | same concepts; small dense layer instead of the logic | does the logic cost accuracy against an unconstrained head on the same concepts? |
| `joint` | constrained logic, trained jointly with `lambda_concept_joint` = 1.0 | is two-stage training needed, or do constraints plus a strong concept loss suffice? |
| `full` | first design (free literal exponents, unbounded thresholds, joint, λ = 0.3); the joint model of Table S1 | what happens without the constraints (leakage) |
| `no_concept_loss` | `full` with λ = 0 | do concepts keep any meaning without supervision? |
| `dense_head`, `frozen_logic`, `no_evolution` | ablations of `full` | as above, for the joint design |
| `distill` | plain network with a rule-regularised teacher (Hu et al., 2016) | knowledge distillation vs a logic layer |

The `seq_*` heads share the fold's stage-1 concept model, so they all use the same concepts
and each costs minutes: `--set 'nesy.variants=[sequential,seq_frozen_logic,seq_no_evolution,seq_dense_head]'`
trains stage 1 once. Interpretability columns are written for the first of `sequential`,
`joint`, `full` in the run.

## Interpretability tests (`scripts/nesy_interpretability.py`)

| Test | Output | What a reviewer can check |
|---|---|---|
| Concept fidelity | `concept_fidelity.csv` | each predicate tracks its clinical label (AUROC) and is higher in seizures |
| Intervention | `interventions.csv` | replacing the model's concepts with the rule engine's changes the decision as the logic says it should (Koh et al., 2020) |
| Hard concepts | `interventions.csv` | thresholded concepts keep most of the performance, so the decision does not rely on information leaking through soft concept values (Mahinpei et al., 2021) |
| Deletion | `deletion.csv` | setting a concept to 0 removes the alarms it supports |
| Learned rules | `learned_parameters.csv` | clause weights and thresholds, with their range across folds |
| Explanations | `explanations.csv` | for each alarm: the concepts, each clause's contribution, the clause that fired (ties named together) |


## Running it

```bash
# jointly trained first design ("joint" in Table S1)
python scripts/run_experiment.py --config configs/tusz.yaml --model nesy --tag nesy --set 'nesy.variants=[full]'
# two-stage model and its ablation heads
python scripts/run_experiment.py --config configs/tusz.yaml --model nesy --tag nesy \
  --set 'nesy.variants=[sequential,seq_frozen_logic,seq_no_evolution,seq_dense_head]'
python scripts/nesy_interpretability.py --run-dir results/TUSZ_nesy --out results/TUSZ_nesy/interpretability
python scripts/merge_runs.py --base results/TUSZ/windows_all.csv.gz \
  --add results/TUSZ_nesy/windows_all.csv.gz --out results/TUSZ_all/windows_all.csv.gz
python scripts/evaluate.py run --csv results/TUSZ_all/windows_all.csv.gz --out results/TUSZ_all/eval \
  --extra-systems p_nesy_sequential,p_nesy_seq_frozen_logic,p_nesy_seq_no_evolution,p_nesy_seq_dense_head \
  --temporal-windows 3
```

Runs with other tags (for example the earlier `full` run) can be merged in as further `--add`
steps (`merge_runs.py` adds only columns that are new). Every system is calibrated and
thresholded on validation patients, and `paired_comparisons.csv` gains a second block with the
first extra system as the reference. `scripts/run_all.sh` step 7 runs everything for Siena,
TUSZ and TUSZ→Siena.

## Settings (`configs/default.yaml`, section `nesy`)

| Key | Default | Meaning |
|---|---|---|
| `variants` | `[sequential]` | variants trained in each fold |
| `evolution_bounds` | ratio [1.1, 3.0], [0.5, 4.0] Hz | ranges of the learned evolution thresholds (constrained variants) |
| `stage2` | 5 epochs, patience 2, 60,000 windows, lr 0.001 | fitting the logic on the frozen concepts |
| `lambda_concept_joint` | 1.0 | concept-loss weight of `joint` |
| `lambda_concept` | 0.3 | concept-loss weight of `full` |
| `learn_literal_weights_full` | true | `full` keeps its learned literal exponents |
| `lambda_sparsity` | 0.001 | L1 pressure on clause weights |
| `logic_lr_multiplier` | 10 | step-size multiplier of the logic and evolution parameters |
| `discharge_label_min` | 10 | discharges per 4 s for the `discharges` label |
| `concept_dropout` | 0.3 | dropout before the concept head |
| `clause_init`, `literal_init`, `leak_init` | 0.5, 0.95, 0.02 | initial w_k, a_ki (`full` only), w0 |
| `evolution_init` | ratio 1.5, 1.0 Hz | initial evolution thresholds |
| `evolution_slope` | 4.0, 2.0 | sigmoid slopes of the evolution atom |
| `distill` | π_max 0.6, C 5.0 | teacher weight schedule and rule strength (Hu et al., 2016) |

## References

- Barbiero P. et al. (2023) Interpretable neural-symbolic concept reasoning. ICML, PMLR 202:1801–1825.
- Hirsch L.J. et al. (2021) American Clinical Neurophysiology Society's standardized critical care EEG terminology: 2021 version. J Clin Neurophysiol 38:1–29.
- Hu Z. et al. (2016) Harnessing deep neural networks with logic rules. ACL, 2410–2420. doi:10.18653/v1/P16-1228.
- Kautz H. (2022) The third AI summer. AI Magazine 43:105–125.
- Koh P.W. et al. (2020) Concept bottleneck models. ICML, PMLR 119:5338–5348.
- Mahinpei A. et al. (2021) Promises and pitfalls of black-box concept learning models. arXiv:2106.13314.
- Manhaeve R. et al. (2018) DeepProbLog: neural probabilistic logic programming. NeurIPS 31.
- Riegel R. et al. (2020) Logical neural networks. arXiv:2006.13155.
- Saab K. et al. (2020) Weak supervision as an efficient approach for automated seizure detection in electroencephalography. npj Digit Med 3:59.
- van Krieken E. et al. (2022) Analyzing differentiable fuzzy logic operators. Artif Intell 302:103602.
- Yan R., Julius A.A. (2022) Interpretable seizure detection with signal temporal logic neural network. Biomed Signal Process Control 78:103998.
