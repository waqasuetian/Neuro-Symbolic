"""Neuro-symbolic seizure detector: neural predicates + differentiable clinical logic.

The CNN-LSTM trunk does not output "seizure". It outputs the truth degrees of three
clinical concepts, and a small weighted logic program over those concepts and a measured
evolution atom computes P(ictal). The program formalises the ACNS 2021 definition of an
electrographic seizure (Hirsch et al., 2021):

    c1: ictal <- discharges AND field                 (criterion A: discharges > 2.5 Hz)
    c2: ictal <- rhythmic AND evolving AND field      (criterion B: definite evolution)
    c3: ictal <- rhythmic AND field                   (original rule base; weight learned)

    body_k = prod_i x_i ** a_ki                       (weighted product conjunction)
    P      = 1 - (1 - w0) * prod_k (1 - w_k * body_k) (noisy-OR over clauses, leak w0)

The rule engine supplies weak labels for the concepts, and the evolution atom measures
change (line-length ratio, dominant-frequency shift). The 10-s minimum of the ACNS
definition is applied at event level by scripts/evaluate.py (--temporal-windows 3).

Two-stage model (`sequential`, Supplementary Table S1): the literal exponents a_ki are fixed at 1 (each clause is the
conjunction the clinical definition states), the evolution thresholds are learned only within
clinical ranges, and training has two stages (sequential concept bottleneck, Koh et al., 2020):
  stage 1  trunk + concept head trained on the concept labels alone
  stage 2  trunk and concept head frozen; clause weights w_k, leak w0 and the evolution
           thresholds learned on the seizure labels
The decision can then use only what the concepts encode, so the concepts cannot be
repurposed. Stage 1 is shared by all `seq_*` heads of a fold (each head costs minutes).

Variants (NESY.md explains each):
  sequential        the two-stage model above
  seq_frozen_logic  same concepts; all weights fixed (the ACNS rules as written)
  seq_no_evolution  same concepts; clause c2 removed
  seq_dense_head    same concepts; small dense layer instead of the logic (plain CBM)
  joint             constrained logic trained jointly with the concepts (lambda_concept_joint)
  full              original design: free literal exponents, unbounded evolution thresholds,
                    joint training with lambda_concept (concepts can be repurposed: see NESY.md)
  no_concept_loss   `full` without concept supervision
  dense_head, frozen_logic, no_evolution   ablations of `full`
  distill           black-box network trained with rule distillation (Hu et al., 2016)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import roc_auc_score
from tensorflow import keras
from tensorflow.keras import layers

from .network import WindowBatches, _subset_with_all_positives, cnn_lstm_trunk, set_seeds

CONCEPTS = ["discharges", "rhythmic", "field"]
LITERALS = CONCEPTS + ["evolving"]
CLAUSES = {"c1": ["discharges", "field"],
           "c2": ["rhythmic", "evolving", "field"],
           "c3": ["rhythmic", "field"]}
SEQ_VARIANTS = ["sequential", "seq_frozen_logic", "seq_no_evolution", "seq_dense_head"]
VARIANTS = SEQ_VARIANTS + ["joint", "full", "no_concept_loss", "dense_head", "frozen_logic", "no_evolution", "distill"]
CONSTRAINED = set(SEQ_VARIANTS) | {"joint"}          # literal exponents fixed, evolution thresholds bounded
EXPLAIN_ORDER = ["sequential", "joint", "full"]      # variant whose interpretability columns are written
EPS = 1e-6


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


# ---------------------------------------------------------------------------------------
# inputs derived from the window index
# ---------------------------------------------------------------------------------------
def concept_labels(df: pd.DataFrame, rule_thresholds: dict, ncfg: dict) -> np.ndarray:
    """Weak concept labels from the rule engine, columns in CONCEPTS order.

    discharges: at least `discharge_label_min` discharges in one channel in the 4-s window
                (default 10, i.e. 2.5 Hz, the ACNS rate; fixed, not tuned)
    rhythmic:   rhythmicity flag (threshold tuned on training patients)
    field:      synchrony flag (threshold tuned on training patients)
    """
    d = df["morph_raw"].to_numpy() >= float(ncfg["discharge_label_min"])
    r = df["rhythm_raw"].to_numpy() >= float(rule_thresholds["rhythmicity"])
    f = df["sync_raw"].to_numpy() >= float(rule_thresholds["synchrony"])
    return np.stack([d, r, f], axis=1).astype(np.float32)


def evolution_inputs(df: pd.DataFrame) -> np.ndarray:
    """Measured inputs of the evolution atom: line-length ratio and |dominant-frequency shift|."""
    e = np.clip(df["evol_raw"].to_numpy(dtype=float), 0, 10)
    f = np.clip(np.abs(df["freq_shift"].to_numpy(dtype=float)), 0, 20)
    return np.stack([e, f], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------------------
# symbolic layers
# ---------------------------------------------------------------------------------------
class EvolutionAtom(layers.Layer):
    """evolving = S(sigmoid(kE (E - thE)), sigmoid(kf (|df| - thf))), S(a, b) = a + b - ab.

    The thresholds are stored divided by `lr_mult`, which multiplies their Adam step size by
    `lr_mult` (Adam steps are invariant to the scale of the gradient)."""

    def __init__(self, theta_ratio=1.5, theta_freq=1.0, slope_ratio=4.0, slope_freq=2.0, lr_mult=1.0,
                 bounds=None, fixed=False, **kw):
        super().__init__(**kw)
        self.init = (float(theta_ratio), float(theta_freq))
        self.slopes = (float(slope_ratio), float(slope_freq))
        self.m = float(lr_mult)
        # bounds: ((lo, hi) ratio, (lo, hi) Hz): theta = lo + (hi - lo) * sigmoid(raw), so the
        # thresholds stay clinically meaningful; None keeps the original unbounded thresholds
        self.bounds = None if bounds is None else tuple(tuple(float(v) for v in b) for b in bounds)
        self.fixed = bool(fixed)

    def _raw0(self, i):
        if self.bounds is None:
            return self.init[i] / self.m
        lo, hi = self.bounds[i]
        return _logit((self.init[i] - lo) / (hi - lo)) / self.m

    def build(self, input_shape):
        self.th_ratio = self.add_weight(name="theta_ratio", shape=(), trainable=not self.fixed,
                                        initializer=keras.initializers.Constant(self._raw0(0)))
        self.th_freq = self.add_weight(name="theta_freq", shape=(), trainable=not self.fixed,
                                       initializer=keras.initializers.Constant(self._raw0(1)))

    def _theta(self, i, raw):
        if self.bounds is None:
            return self.m * raw
        lo, hi = self.bounds[i]
        return lo + (hi - lo) * tf.sigmoid(self.m * raw)

    def thresholds(self):
        return float(self._theta(0, self.th_ratio)), float(self._theta(1, self.th_freq))

    def call(self, evo):
        a = tf.sigmoid(self.slopes[0] * (evo[:, 0:1] - self._theta(0, self.th_ratio)))
        b = tf.sigmoid(self.slopes[1] * (evo[:, 1:2] - self._theta(1, self.th_freq)))
        return a + b - a * b


class ClinicalLogic(layers.Layer):
    """Weighted clauses over literals [discharges, rhythmic, field, evolving], noisy-OR."""

    def __init__(self, clauses: dict, frozen=False, clause_init=0.5, literal_init=0.95,
                 leak_init=0.02, sparsity=0.0, lr_mult=1.0, learn_literals=True, **kw):
        super().__init__(**kw)
        self.clauses = {k: list(v) for k, v in clauses.items()}
        self.frozen = bool(frozen)
        self.learn_literals = bool(learn_literals) and not self.frozen
        self.inits = (float(clause_init), float(literal_init), float(leak_init))
        self.sparsity = float(sparsity)
        self.m = float(lr_mult)   # weights are logits / m: m times the Adam step of the network

    def build(self, input_shape):
        ci, li, wi = self.inits
        m = self.m
        self.phi, self.psi = {}, {}
        for k, lits in self.clauses.items():
            self.phi[k] = self.add_weight(name=f"w_{k}", shape=(), trainable=not self.frozen,
                                          initializer=keras.initializers.Constant(_logit(1.0 if self.frozen else ci) / m))
            if self.learn_literals:
                self.psi[k] = self.add_weight(name=f"a_{k}", shape=(len(lits),), trainable=True,
                                              initializer=keras.initializers.Constant(_logit(li) / m))
        self.phi0 = self.add_weight(name="w_leak", shape=(), trainable=not self.frozen,
                                    initializer=keras.initializers.Constant(_logit(0.01 if self.frozen else wi) / m))

    def _w(self, k):
        return tf.sigmoid(self.m * self.phi[k])

    def _a(self, k):
        if not self.learn_literals:      # each clause is the plain conjunction of its literals
            return tf.ones((len(self.clauses[k]),))
        return tf.sigmoid(self.m * self.psi[k])

    def _bodies(self, x):
        logx = tf.math.log(tf.clip_by_value(x, EPS, 1.0))
        out = []
        for k, lits in self.clauses.items():
            idx = [LITERALS.index(n) for n in lits]
            a = self._a(k)
            out.append(tf.exp(tf.reduce_sum(a * tf.gather(logx, idx, axis=1), axis=1, keepdims=True)))
        return out

    def call(self, x, return_contributions=False):
        bodies = self._bodies(x)
        contribs = [self._w(k) * b for k, b in zip(self.clauses, bodies)]
        if self.sparsity > 0 and not self.frozen:
            self.add_loss(self.sparsity * tf.add_n([self._w(k) for k in self.clauses]))
        if return_contributions:
            return tf.concat(contribs, axis=1)
        none = tf.ones_like(contribs[0])
        for c in contribs:
            none = none * (1.0 - c)
        return 1.0 - (1.0 - tf.sigmoid(self.m * self.phi0)) * none

    def readable(self) -> dict:
        out = {"w_leak": float(tf.sigmoid(self.m * self.phi0).numpy())}
        for k, lits in self.clauses.items():
            out[f"w_{k}"] = float(self._w(k).numpy())
            for name, a in zip(lits, np.asarray(self._a(k))):
                out[f"a_{k}_{name}"] = float(a)
        return out


# ---------------------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------------------
def build_nesy(variant: str, ncfg: dict, input_shape=(1024, 19)) -> keras.Model:
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}; choose from {VARIANTS}")
    eeg = keras.Input(shape=input_shape, name="eeg")
    evo = keras.Input(shape=(2,), name="evo")
    if variant == "distill":
        feats = cnn_lstm_trunk(eeg)
        x = layers.BatchNormalization()(feats)
        x = layers.Dropout(0.5)(x)
        p = layers.Dense(1, activation="sigmoid", name="ictal")(x)
        return keras.Model({"eeg": eeg, "evo": evo}, {"ictal": p}, name=f"nesy_{variant}")
    if variant in SEQ_VARIANTS:
        c = concept_model(ncfg, input_shape)(eeg, training=False)   # stage-1 sub-model, used frozen
    else:
        feats = cnn_lstm_trunk(eeg)
        x = layers.Dropout(float(ncfg["concept_dropout"]))(feats)
        c = layers.Dense(len(CONCEPTS), activation="sigmoid", name="concepts")(x)
    constrained = variant in CONSTRAINED
    eb = ncfg.get("evolution_bounds")
    bounds = ((eb["ratio"], eb["freq_shift_hz"]) if (constrained and eb) else None)
    frozen = variant in ("frozen_logic", "seq_frozen_logic")
    e = EvolutionAtom(ncfg["evolution_init"]["ratio"], ncfg["evolution_init"]["freq_shift_hz"],
                      ncfg["evolution_slope"]["ratio"], ncfg["evolution_slope"]["freq_shift_hz"],
                      lr_mult=float(ncfg.get("logic_lr_multiplier", 1.0)), bounds=bounds,
                      fixed=(frozen and constrained), name="evolution")(evo)
    lits = layers.Concatenate(name="literals")([c, e])
    if variant in ("dense_head", "seq_dense_head"):
        h = layers.Dense(8, activation="relu")(lits)
        p = layers.Dense(1, activation="sigmoid", name="ictal_head")(h)
    else:
        drop_c2 = variant in ("no_evolution", "seq_no_evolution")
        clauses = {k: v for k, v in CLAUSES.items() if not (drop_c2 and k == "c2")}
        learn_lit = (not constrained) and bool(ncfg.get("learn_literal_weights_full", True))
        p = ClinicalLogic(clauses, frozen=frozen, clause_init=ncfg["clause_init"],
                          literal_init=ncfg["literal_init"], leak_init=ncfg["leak_init"],
                          sparsity=ncfg["lambda_sparsity"], lr_mult=float(ncfg.get("logic_lr_multiplier", 1.0)),
                          learn_literals=learn_lit, name="logic")(lits)
    p = layers.Activation("linear", name="ictal")(p)
    return keras.Model({"eeg": eeg, "evo": evo}, {"ictal": p, "concepts": c}, name=f"nesy_{variant}")


def concept_model(ncfg: dict, input_shape=(1024, 19)) -> keras.Model:
    """EEG window -> truth degrees of the three concepts (stage 1 of the sequential model)."""
    eeg = keras.Input(shape=input_shape, name="eeg_c")
    x = layers.Dropout(float(ncfg["concept_dropout"]))(cnn_lstm_trunk(eeg))
    c = layers.Dense(len(CONCEPTS), activation="sigmoid", name="concepts")(x)
    return keras.Model(eeg, c, name="concept_model")


def head_models(model: keras.Model):
    """(P(ictal), clause contributions) as functions of given concepts and evolution inputs.
    Used for interventions (rule-engine concepts in), deletion (one concept set to 0) and
    hard concepts (thresholded at 0.5)."""
    cin = keras.Input(shape=(len(CONCEPTS),), name="concepts_in")
    ein = keras.Input(shape=(2,), name="evo_in")
    lits = layers.Concatenate()([cin, model.get_layer("evolution")(ein)])
    logic = model.get_layer("logic")
    return (keras.Model([cin, ein], logic(lits)),
            keras.Model([cin, ein], logic(lits, return_contributions=True)),
            keras.Model(ein, model.get_layer("evolution")(ein)))


# ---------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------
class NesyBatches(WindowBatches):
    def __init__(self, rows, evo, concepts, rule_score, batch_size, mode="predict", distill=False,
                 concepts_only=False, **kw):
        self.evo, self.conc = evo.astype(np.float32), concepts.astype(np.float32)
        self.rr = rule_score.astype(np.float32)
        self.distill = distill
        self.concepts_only = concepts_only      # stage 1: EEG in, concept labels out
        super().__init__(rows, batch_size, mode=mode, **kw)

    def __getitem__(self, i):
        idx = self.order[i * self.bs:(i + 1) * self.bs]
        X = np.stack([self.arrays.get(self.cache_dir[j], self.rec[j])[self.win[j]] for j in idx]).astype(np.float32)
        if self.concepts_only:
            return (X,) if self.mode == "predict" else (X, self.conc[idx])
        x = {"eeg": X, "evo": self.evo[idx]}
        if self.mode == "predict":
            return (x,)
        if self.distill:
            return x, {"ictal": np.stack([self.y[idx], self.rr[idx]], axis=1)}
        return x, {"ictal": self.y[idx], "concepts": self.conc[idx]}


class _ValAUROC(keras.callbacks.Callback):
    def __init__(self, seq, y):
        super().__init__()
        self.seq, self.y = seq, y

    def on_epoch_end(self, epoch, logs=None):
        p = self.model.predict(self.seq, verbose=0)["ictal"][:, 0]
        logs["val_ictal_auroc"] = float(roc_auc_score(self.y, p)) if 0 < self.y.sum() < len(self.y) else 0.5


class _ValConceptAUROC(keras.callbacks.Callback):
    """Mean AUROC of the concept outputs against their labels (stage-1 early stopping)."""

    def __init__(self, seq, labels):
        super().__init__()
        self.seq, self.lab = seq, labels

    def on_epoch_end(self, epoch, logs=None):
        c = np.asarray(self.model.predict(self.seq, verbose=0))
        aucs = [roc_auc_score(self.lab[:, i], c[:, i]) for i in range(self.lab.shape[1])
                if 0 < self.lab[:, i].sum() < len(self.lab)]
        logs["val_concept_auroc"] = float(np.mean(aucs)) if aucs else 0.5


class _PiSchedule(keras.callbacks.Callback):
    """Hu et al. (2016): imitation weight pi_t = min(pi_max, 1 - 0.95 ** t)."""

    def __init__(self, var, pi_max):
        super().__init__()
        self.var, self.pi_max = var, pi_max

    def on_epoch_begin(self, epoch, logs=None):
        self.var.assign(min(self.pi_max, 1 - 0.95 ** (epoch + 1)))


def _distill_loss(pi_var, C):
    bce = keras.losses.BinaryCrossentropy()

    def loss(y_true, y_pred):
        y, r = y_true[:, 0:1], y_true[:, 1:2]
        p = tf.clip_by_value(y_pred, 1e-6, 1 - 1e-6)
        q1 = p * tf.exp(-C * (1.0 - r))           # rule satisfied when seizure: degree r
        q0 = (1.0 - p) * tf.exp(-C * r)           # rule satisfied when background: degree 1 - r
        q = tf.stop_gradient(q1 / (q1 + q0))      # rule-regularised teacher
        return (1.0 - pi_var) * bce(y, p) + pi_var * bce(q, p)
    loss.__name__ = "rule_distillation"
    return loss


def _train_stage1(tr, va, aux_tr, aux_va, netcfg, ncfg, outdir: Path, input_shape, sub, pos, sampler, kw):
    """Concept model trained on the concept labels alone; saved for every seq_* head of the fold."""
    path = outdir / "nesy_stage1.weights.h5"
    cm = concept_model(ncfg, input_shape)
    if path.exists():
        cm.load_weights(str(path))
        print(f"NeSy stage 1: reusing {path}")
        return cm
    print("NeSy stage 1: training the concept model on the concept labels")
    tr_seq = NesyBatches(tr, aux_tr["evo"], aux_tr["concepts"], aux_tr["rule_score"], netcfg["batch_size"],
                         mode="train", concepts_only=True, sampler=sampler,
                         max_windows=netcfg["max_windows_per_epoch"], **kw)
    va_seq = NesyBatches(sub, aux_va["evo"][pos], aux_va["concepts"][pos], aux_va["rule_score"][pos],
                         netcfg["batch_size"], mode="predict", concepts_only=True)
    cm.compile(optimizer=keras.optimizers.Adam(netcfg["learning_rate"]), loss="binary_crossentropy")
    cbs = [_ValConceptAUROC(va_seq, aux_va["concepts"][pos]),
           keras.callbacks.EarlyStopping(monitor="val_concept_auroc", mode="max", patience=netcfg["patience"],
                                         restore_best_weights=True),
           keras.callbacks.CSVLogger(str(outdir / "history_nesy_stage1.csv"))]
    cm.fit(tr_seq, epochs=netcfg["epochs"], callbacks=cbs, verbose=2)
    outdir.mkdir(parents=True, exist_ok=True)
    cm.save_weights(str(path))
    return cm


def train_nesy(variant, tr, va, aux_tr, aux_va, netcfg, ncfg, outdir: Path, input_shape=(1024, 19)):
    seed = int(netcfg["seed"])
    keras.backend.clear_session()
    set_seeds(seed)
    rng = np.random.default_rng(seed)
    model = build_nesy(variant, ncfg, input_shape)
    strategy = netcfg["imbalance"]
    if strategy == "weighted_ce":
        print("NeSy: class weights are not supported for multi-output models; using the balanced sampler")
    sampler = "natural" if strategy in ("none", "focal") else "balanced"
    distill = variant == "distill"
    kw = dict(background_per_seizure=netcfg["background_per_seizure"], seed=seed)
    sub = _subset_with_all_positives(va.assign(_pos=np.arange(len(va))), netcfg["max_val_windows"], rng)
    pos = sub["_pos"].to_numpy()
    va_seq = NesyBatches(sub, aux_va["evo"][pos], aux_va["concepts"][pos], aux_va["rule_score"][pos],
                         netcfg["batch_size"], mode="predict")
    outdir.mkdir(parents=True, exist_ok=True)
    if variant in SEQ_VARIANTS:
        s2 = ncfg.get("stage2", {})
        cm = _train_stage1(tr, va, aux_tr, aux_va, netcfg, ncfg, outdir, input_shape, sub, pos, sampler, kw)
        keras.backend.clear_session()
        set_seeds(seed)
        model = build_nesy(variant, ncfg, input_shape)
        inner = model.get_layer("concept_model")
        inner.set_weights(cm.get_weights())
        inner.trainable = False                    # stage 2: the concepts are fixed
        n_train = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
        print(f"NeSy stage 2 ({variant}): {n_train} trainable parameters")
        if n_train:
            tr_seq = NesyBatches(tr, aux_tr["evo"], aux_tr["concepts"], aux_tr["rule_score"], netcfg["batch_size"],
                                 mode="train", sampler=sampler,
                                 max_windows=int(s2.get("max_windows", 60000)), **kw)
            model.compile(optimizer=keras.optimizers.Adam(float(s2.get("learning_rate", netcfg["learning_rate"]))),
                          loss={"ictal": "binary_crossentropy", "concepts": "binary_crossentropy"},
                          loss_weights={"ictal": 1.0, "concepts": 0.0})
            cbs = [_ValAUROC(va_seq, sub["y"].to_numpy()),
                   keras.callbacks.EarlyStopping(monitor="val_ictal_auroc", mode="max",
                                                 patience=int(s2.get("patience", 2)), restore_best_weights=True),
                   keras.callbacks.CSVLogger(str(outdir / f"history_nesy_{variant}.csv"))]
            model.fit(tr_seq, epochs=int(s2.get("epochs", 5)), callbacks=cbs, verbose=2)
        model.save_weights(str(outdir / f"nesy_{variant}.weights.h5"))
        return model
    tr_seq = NesyBatches(tr, aux_tr["evo"], aux_tr["concepts"], aux_tr["rule_score"], netcfg["batch_size"],
                         mode="train", distill=distill, sampler=sampler,
                         max_windows=netcfg["max_windows_per_epoch"], **kw)
    opt = keras.optimizers.Adam(netcfg["learning_rate"])
    cbs = [_ValAUROC(va_seq, sub["y"].to_numpy())]
    if distill:
        pi = tf.Variable(0.0, trainable=False, dtype=tf.float32)
        model.compile(optimizer=opt, loss={"ictal": _distill_loss(pi, float(ncfg["distill"]["C"]))})
        cbs.insert(0, _PiSchedule(pi, float(ncfg["distill"]["pi_max"])))
    else:
        lam = {"no_concept_loss": 0.0, "joint": float(ncfg.get("lambda_concept_joint", 1.0))}.get(
            variant, float(ncfg["lambda_concept"]))
        ictal_loss = "binary_crossentropy"
        if strategy == "focal":
            from .network import focal_loss
            ictal_loss = focal_loss(netcfg["focal_alpha"], netcfg["focal_gamma"])
        model.compile(optimizer=opt, loss={"ictal": ictal_loss, "concepts": "binary_crossentropy"},
                      loss_weights={"ictal": 1.0, "concepts": lam})
    cbs += [keras.callbacks.EarlyStopping(monitor="val_ictal_auroc", mode="max", patience=netcfg["patience"],
                                          restore_best_weights=True),
            keras.callbacks.CSVLogger(str(outdir / f"history_nesy_{variant}.csv"))]
    model.fit(tr_seq, epochs=netcfg["epochs"], callbacks=cbs, verbose=2)
    model.save_weights(str(outdir / f"nesy_{variant}.weights.h5"))
    return model


def load_nesy(variant, ncfg, weights_dir: Path, input_shape=(1024, 19)) -> keras.Model:
    keras.backend.clear_session()
    model = build_nesy(variant, ncfg, input_shape)
    model.load_weights(str(Path(weights_dir) / f"nesy_{variant}.weights.h5"))
    return model


def predict_nesy(model, rows, aux, batch_size=256) -> dict:
    seq = NesyBatches(rows, aux["evo"], aux["concepts"], aux["rule_score"], batch_size, mode="predict")
    out = model.predict(seq, verbose=0)
    return {k: np.asarray(v) for k, v in out.items()}


def interpretability_columns(model, pred: dict, aux: dict) -> dict:
    """Extra per-window outputs of the full model for the interpretability analyses."""
    head, contrib, evo_model = head_models(model)
    c, e = pred["concepts"], aux["evo"]
    cols = {f"c_{n}": c[:, i] for i, n in enumerate(CONCEPTS)}
    cols["evolving_atom"] = evo_model.predict(e, verbose=0, batch_size=4096)[:, 0]
    k = contrib.predict([c, e], verbose=0, batch_size=4096)
    names = list(model.get_layer("logic").clauses)
    for i, n in enumerate(names):
        cols[f"contrib_{n}"] = k[:, i]
    cols["p_nesy_intervene"] = head.predict([aux["concepts"], e], verbose=0, batch_size=4096)[:, 0]
    cols["p_nesy_hard"] = head.predict([(c >= 0.5).astype(np.float32), e], verbose=0, batch_size=4096)[:, 0]
    for i, n in enumerate(CONCEPTS):
        cd = c.copy()
        cd[:, i] = 0.0
        cols[f"p_nesy_delete_{n}"] = head.predict([cd, e], verbose=0, batch_size=4096)[:, 0]
    for i, n in enumerate(CONCEPTS):
        cols[f"lbl_{n}"] = aux["concepts"][:, i]
    return cols


def learned_parameters(model) -> dict:
    out = {}
    try:
        out.update(model.get_layer("logic").readable())
    except ValueError:
        pass
    try:
        ev = model.get_layer("evolution")
        out["theta_ratio"], out["theta_freq_hz"] = ev.thresholds()
    except ValueError:
        pass
    return out


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)
