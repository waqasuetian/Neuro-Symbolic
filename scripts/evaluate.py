#!/usr/bin/env python3
"""
evaluate.py  (Step 4)
=====================

Evaluation for the revised manuscript (PeerJ CS-2026:03:135371).

Typical use, on the output of scripts/run_experiment.py:

  python scripts/evaluate.py run --csv results/Siena/windows_all.csv.gz --out results/Siena/eval \
      --neural-cols p_svm_plain,p_svm_balanced,p_svm_smote

It takes per-window outputs of the neural pathway (SVM probability) and the rule
engine (rule score + the four rule features) and produces every number, table and
figure promised in the response to reviewers:

  * thresholds, calibration and fusion weight chosen on VALIDATION patients only
  * window-level metrics: sensitivity, specificity, PPV, F1, balanced accuracy,
    MCC, accuracy, AUROC, AUPRC, with an all-background reference row
  * event-level metrics (SzCORE-style): sensitivity, precision, F1, false alarms/24 h
  * patient-level bootstrap 95% confidence intervals for everything
  * paired comparisons: McNemar, DeLong, and patient-bootstrap CIs of differences
  * calibration: Brier score, log-loss, ECE, reliability diagrams (before/after)
  * fusion: fixed-alpha sweep, dynamic (entropy-weighted) alpha, logistic fusion
  * risk-coverage (deferral) curves
  * SVM-vs-rules disagreement analysis
  * optional comparison of several neural columns (imbalance strategies)

It does NOT train the CNN-LSTM or run the rule engine: export their per-window
outputs to the CSV format below and run this script on it.

---------------------------------------------------------------------------
INPUT CSV  (one row per 4-s window; training windows are not needed)
---------------------------------------------------------------------------
  dataset      e.g. TUSZ or Siena
  fold         fold id. TUSZ official split: one fold, e.g. "official".
               Siena leave-one-patient-out: "0".."13"; each fold has its own
               validation rows and test rows (a window may appear in several
               folds as validation, but only once as test).
  role         "val" (selection/calibration) or "test" (reported once)
  patient      patient id      (e.g. aaaaaxyz, PN05 / sub-05)
  recording    recording id    (EDF file name)
  t_start      window start, seconds from recording start
  t_end        window end, seconds
  y            1 = any seizure type, 0 = background
  p_svm        raw SVM seizure probability (name configurable: --neural-cols)
  r_rule       rule score in [0, 1]
  morphology, rhythmicity, evolution, synchrony   rule features (numeric)

---------------------------------------------------------------------------
USAGE
---------------------------------------------------------------------------
  python evaluate.py demo --out demo_out
      Builds a synthetic dataset (clearly labelled SIMULATED) and runs everything.

  python evaluate.py run --csv windows.csv --out results
      [--neural-cols p_svm_none,p_svm_cw,p_svm_focal,p_svm_smote]
      [--criterion ba|sens80] [--n-boot 2000] [--n-boot-auc 200]

  python evaluate.py check-splits --train train_files.txt \
      --dev dev_files.txt --eval eval_files.txt
      Reports patient-ID overlap between TUSZ partitions (paths to EDF files,
      one per line; patient id = first token of the file name before "_").

  python evaluate.py convert-legacy --csv OLD.csv --dataset TUSZ \
      --out legacy.csv
      Converts the repository's old hybrid CSV (edf_file, segment_start, ...,
      svm_prob, rule_conf, ...) into this format with role=test. Running "run"
      on it with --fixed-alpha 0.2 --fixed-threshold 0.5 --no-calibration
      reproduces the audit numbers. That is NOT a valid protocol (no validation
      data); use it only to check the old results.

Notes on statistics
  * Windows from one patient are correlated. McNemar and DeLong treat windows as
    independent and therefore overstate significance; the patient-level bootstrap
    CIs of the differences are the primary comparison and should be reported first.
  * Calibrators, thresholds and alpha all use the same validation patients. This
    is standard practice; say so in the Methods.
  * Event scoring here re-implements the SzCORE event rules on window decisions.
    For the final paper, cross-check with SzCORE's own package
    (pip install timescoring).
"""
from __future__ import annotations

import argparse

import math
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from sklearn.model_selection import GroupKFold

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EPS = 1e-6
RULE_FEATURES = ["morphology", "rhythmicity", "evolution", "synchrony"]
SYSTEMS = ["All background", "Neural (SVM)", "Rules", "Fusion: fixed α", "Fusion: dynamic α", "Fusion: logistic"]
SCORED = SYSTEMS[1:]
# Categorical colours, fixed order (reference palette, light mode)
COLOURS = {"Neural (SVM)": "#257de0", "Rules": "#f47230", "Fusion: fixed α": "#00b894",
           "Fusion: dynamic α": "#f2a600", "Fusion: logistic": "#6a4ce2"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
# Systems added with --extra-systems (e.g. the neuro-symbolic model and its ablations).
# Each entry: (display name, source column, temporal rule?). Only the first three get a
# colour and appear in figures; all appear in tables.
EXTRA: list = []
EXTRA_COLOURS = ["#008a17", "#ee7fac", "#ec4647"]   # categorical slots 6, 5, 8
FIG_SYSTEMS = list(COLOURS)
NICE_NAMES = {"p_nesy_sequential": "NeSy (proposed)", "p_nesy_seq_frozen_logic": "NeSy, fixed ACNS weights",
              "p_nesy_seq_no_evolution": "NeSy w/o evolution clause", "p_nesy_seq_dense_head": "Concepts + dense head",
              "p_nesy_joint": "NeSy, joint training",
              "p_nesy_full": "NeSy, joint, free logic", "p_nesy_no_concept_loss": "Joint w/o concept loss",
              "p_nesy_dense_head": "Joint: dense head", "p_nesy_frozen_logic": "Joint: fixed weights",
              "p_nesy_no_evolution": "Joint: w/o evolution", "p_nesy_distill": "Rule distillation",
              "p_cnn": "CNN-LSTM (direct)", "p_nesy_hard": "NeSy, hard concepts",
              "p_nesy_intervene": "NeSy, rule-engine concepts"}


def register_extra_systems(spec: str, temporal_windows: int, window_s: float = 4.0) -> list:
    """Parse 'col[:Name],col2[:Name2]' and add the systems to the module-level lists."""
    cols = []
    for item in [x.strip() for x in (spec or "").split(",") if x.strip()]:
        col, _, name = item.partition(":")
        name = name or NICE_NAMES.get(col, col)
        EXTRA.append((name, col, False))
        cols.append(col)
    if EXTRA and temporal_windows and temporal_windows > 1:
        name, col, _ = EXTRA[0]
        EXTRA.insert(1, (f"{name} + {temporal_windows * window_s:g}-s rule", col, True))
    # Figures show the window-level systems only: the temporal rule is an event-level device
    # (it delays every alarm by K-1 windows), so it appears in the tables, not in the figures.
    coloured = [n for n, _, temporal in EXTRA if not temporal][:len(EXTRA_COLOURS)]
    for name, _, _ in EXTRA:
        SYSTEMS.append(name)
    for name, colour in zip(coloured, EXTRA_COLOURS):
        COLOURS[name] = colour
    SCORED[:] = SYSTEMS[1:]
    if EXTRA:
        FIG_SYSTEMS[:] = ["Neural (SVM)", "Rules", "Fusion: fixed α"] + coloured
    return cols


def causal_min(df: pd.DataFrame, col: str, k: int) -> np.ndarray:
    """Signal-temporal-logic 'always' over the last k windows of each recording (robustness =
    minimum score). The first k-1 windows of a recording cannot satisfy it and get 0."""
    d = df[["recording", "t_start", col]].sort_values(["recording", "t_start"])
    m = d.groupby("recording")[col].transform(lambda x: x.rolling(k, min_periods=k).min()).fillna(0.0)
    return m.reindex(df.index).to_numpy()
ALPHA_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)

# SzCORE event-scoring parameters (Dan et al., 2024)
TOL_PRE, TOL_POST, MERGE_GAP, MAX_EVENT = 30.0, 60.0, 90.0, 300.0


# ---------------------------------------------------------------------------
# basic metrics
# ---------------------------------------------------------------------------
def confusion(y, yhat):
    y = np.asarray(y).astype(bool); yhat = np.asarray(yhat).astype(bool)
    tp = int(np.sum(y & yhat)); fn = int(np.sum(y & ~yhat))
    fp = int(np.sum(~y & yhat)); tn = int(np.sum(~y & ~yhat))
    return tp, fn, fp, tn


def metrics_from_counts(tp, fn, fp, tn):
    """Vectorised: accepts scalars or numpy arrays."""
    tp, fn, fp, tn = (np.asarray(v, dtype=float) for v in (tp, fn, fp, tn))
    with np.errstate(divide="ignore", invalid="ignore"):
        sens = tp / (tp + fn)
        spec = tn / (tn + fp)
        ppv = tp / (tp + fp)
        f1 = 2 * tp / (2 * tp + fp + fn)
        acc = (tp + tn) / (tp + fn + fp + tn)
        ba = (sens + spec) / 2
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.where(den > 0, (tp * tn - fp * fn) / np.where(den > 0, den, 1), 0.0)
    return {"Sensitivity": sens, "Specificity": spec, "PPV": ppv, "F1": f1,
            "Balanced accuracy": ba, "MCC": mcc, "Accuracy": acc}


def ece_bins(y, p, n_bins=10):
    """Per-bin (count, sum_y, sum_p) — additive over patients, so bootstrap-friendly."""
    idx = np.clip((np.asarray(p) * n_bins).astype(int), 0, n_bins - 1)
    out = np.zeros((n_bins, 3))
    np.add.at(out[:, 0], idx, 1); np.add.at(out[:, 1], idx, y); np.add.at(out[:, 2], idx, p)
    return out


def ece_from_bins(b):
    n = b[..., 0].sum(-1)
    return np.abs(b[..., 1] - b[..., 2]).sum(-1) / np.maximum(n, 1)


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def binary_entropy(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


# ---------------------------------------------------------------------------
# calibration and threshold selection (validation data only)
# ---------------------------------------------------------------------------
class Calibrator:
    def __init__(self, method="platt"):
        self.method = method
        self.model = None

    def fit(self, s, y):
        s = np.asarray(s, float); y = np.asarray(y, int)
        if self.method == "none" or len(np.unique(y)) < 2:
            self.method_used = "none"; return self
        if self.method == "isotonic":
            self.model = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s, y)
        else:
            self.model = LogisticRegression(C=1e6, max_iter=1000).fit(logit(s).reshape(-1, 1), y)
        self.method_used = self.method
        return self

    def transform(self, s):
        s = np.asarray(s, float)
        if self.model is None:
            return np.clip(s, 0, 1)
        if self.method_used == "isotonic":
            return np.clip(self.model.predict(s), 0, 1)
        return self.model.predict_proba(logit(s).reshape(-1, 1))[:, 1]


def select_threshold(s, y, criterion="ba"):
    """Threshold on validation scores. 'ba' maximises balanced accuracy;
    'sens80' maximises specificity subject to sensitivity >= 0.80."""
    s = np.asarray(s, float); y = np.asarray(y, int)
    if y.sum() == 0 or y.sum() == len(y):
        return 0.5
    cand = np.unique(np.quantile(s, np.linspace(0, 1, 513)))
    cand = np.unique(np.concatenate([cand, [0.5]]))
    pos, neg = s[y == 1], s[y == 0]
    sp, sn = np.sort(pos), np.sort(neg)
    sens = 1 - np.searchsorted(sp, cand, side="left") / len(sp)
    spec = np.searchsorted(sn, cand, side="left") / len(sn)
    if criterion == "sens80":
        ok = sens >= 0.80
        if ok.any():
            i = np.argmax(np.where(ok, spec, -1));
            return float(cand[i])
    i = int(np.argmax((sens + spec) / 2))
    return float(cand[i])


# ---------------------------------------------------------------------------
# DeLong and McNemar (window-level; see caveat in the module docstring)
# ---------------------------------------------------------------------------
def _midrank(x):
    order = np.argsort(x, kind="mergesort"); xs = x[order]
    n = len(x); t = np.zeros(n); i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n); out[order] = t
    return out


def delong_test(y, s1, s2):
    """Paired DeLong test for two correlated AUROCs (Sun & Xu fast algorithm)."""
    y = np.asarray(y, int); pos = y == 1
    m, n = int(pos.sum()), int((~pos).sum())   # Python ints: NumPy's int32 on Windows overflows in m * n
    aucs, v10, v01 = [], [], []
    for s in (np.asarray(s1, float), np.asarray(s2, float)):
        x, yv = s[pos], s[~pos]
        tx, ty, tz = _midrank(x), _midrank(yv), _midrank(np.concatenate([x, yv]))
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(auc)
        v10.append((tz[:m] - tx) / n)
        v01.append(1 - (tz[m:] - ty) / m)
    sx = np.cov(np.vstack(v10)); sy = np.cov(np.vstack(v01))
    var = (sx[0, 0] + sx[1, 1] - 2 * sx[0, 1]) / m + (sy[0, 0] + sy[1, 1] - 2 * sy[0, 1]) / n
    z = (aucs[0] - aucs[1]) / math.sqrt(var) if var > 0 else 0.0
    return aucs[0], aucs[1], z, 2 * stats.norm.sf(abs(z))


def pfmt(p):
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def mcnemar(y, d1, d2):
    c1 = (np.asarray(d1) == y); c2 = (np.asarray(d2) == y)
    b = int(np.sum(c1 & ~c2)); c = int(np.sum(~c1 & c2))
    p = stats.binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
    return b, c, p


# ---------------------------------------------------------------------------
# event-level scoring (SzCORE rules on window decisions)
# ---------------------------------------------------------------------------
def to_events(t0, t1, flag):
    """Consecutive positive windows -> events; merge gaps < MERGE_GAP; split > MAX_EVENT."""
    ev = []
    cur = None
    for a, b, f in zip(t0, t1, flag):
        if f:
            if cur is None:
                cur = [a, b]
            elif a - cur[1] <= 1e-6:
                cur[1] = b
            else:
                ev.append(cur); cur = [a, b]
        elif cur is not None:
            ev.append(cur); cur = None
    if cur is not None:
        ev.append(cur)
    merged = []
    for e in ev:
        if merged and e[0] - merged[-1][1] < MERGE_GAP:
            merged[-1][1] = e[1]
        else:
            merged.append(list(e))
    out = []
    for s, e in merged:
        while e - s > MAX_EVENT:
            out.append((s, s + MAX_EVENT)); s += MAX_EVENT
        out.append((s, e))
    return out


def score_events(ref, hyp):
    n_ref, n_hyp = len(ref), len(hyp)
    det = sum(any(h[0] < r[1] + TOL_POST and h[1] > r[0] - TOL_PRE for h in hyp) for r in ref)
    tp_h = sum(any(h[0] < r[1] + TOL_POST and h[1] > r[0] - TOL_PRE for r in ref) for h in hyp)
    return n_ref, det, n_hyp, tp_h, n_hyp - tp_h


def event_counts_by_patient(df, decision_col):
    rows = []
    for (pat, rec), g in df.sort_values("t_start").groupby(["patient", "recording"], sort=False):
        t0, t1 = g["t_start"].values, g["t_end"].values
        ref = to_events(t0, t1, g["y"].values.astype(bool))
        hyp = to_events(t0, t1, g[decision_col].values.astype(bool))
        n_ref, det, n_hyp, tp_h, fp_h = score_events(ref, hyp)
        hours = (t1.max() - t0.min()) / 3600.0
        rows.append((pat, n_ref, det, n_hyp, tp_h, fp_h, hours))
    e = pd.DataFrame(rows, columns=["patient", "n_ref", "detected", "n_hyp", "tp_hyp", "fp_hyp", "hours"])
    return e.groupby("patient").sum()


def event_metrics(c):
    c = np.asarray(c, float)  # [..., (n_ref, detected, n_hyp, tp_hyp, fp_hyp, hours)]
    with np.errstate(divide="ignore", invalid="ignore"):
        sens = c[..., 1] / c[..., 0]
        prec = c[..., 3] / c[..., 2]
        f1 = 2 * sens * prec / (sens + prec)
        fa = c[..., 4] / c[..., 5] * 24.0
    return {"Event sensitivity": sens, "Event precision": prec, "Event F1": np.nan_to_num(f1), "False alarms / 24 h": fa}


# ---------------------------------------------------------------------------
# per-fold fitting on validation, application to test
# ---------------------------------------------------------------------------
@dataclass
class FoldResult:
    test: pd.DataFrame
    params: dict
    sweep: pd.DataFrame
    neural_choice: pd.DataFrame | None = None
    lr_coefs: dict = field(default_factory=dict)


def fit_fold(val, test, args, neural_cols):
    params = {}
    has_val = len(val) > 0 and val["y"].nunique() == 2
    if not has_val:
        warnings.warn("Fold has no usable validation data: using fixed parameters "
                      "(--fixed-alpha/--fixed-threshold). NOT a valid protocol.")
    if test["y"].sum() == 0:
        warnings.warn(f"Test data of fold {test['fold'].iloc[0]} contain NO seizure windows. "
                      "Check that annotations were loaded (audit item 4).")
    cal_method = "none" if args.no_calibration else None

    # --- choose among neural columns (imbalance strategies) on validation
    choice = None
    if len(neural_cols) > 1 and has_val:
        rows = []
        for c in neural_cols:
            cal = Calibrator(cal_method or "platt").fit(val[c], val["y"])
            pv, pt = cal.transform(val[c]), cal.transform(test[c])
            tau = select_threshold(pv, val["y"], args.criterion)
            mv = metrics_from_counts(*confusion(val["y"], pv >= tau))
            mt = metrics_from_counts(*confusion(test["y"], pt >= tau))
            rows.append({"column": c, "val_BA": float(mv["Balanced accuracy"]),
                         "val_sens": float(mv["Sensitivity"]), "val_spec": float(mv["Specificity"]),
                         "test_BA": float(mt["Balanced accuracy"]), "test_sens": float(mt["Sensitivity"]),
                         "test_spec": float(mt["Specificity"]), "AUROC_val": roc_auc_score(val["y"], val[c])})
        choice = pd.DataFrame(rows)
        best = choice.sort_values("val_BA", ascending=False)["column"].iloc[0]
    else:
        best = neural_cols[0]
    params["neural_column"] = best

    # --- calibrate the two pathways on validation
    cal_n = Calibrator(cal_method or "platt"); cal_r = Calibrator(cal_method or "isotonic")
    if has_val:
        cal_n.fit(val[best], val["y"]); cal_r.fit(val["r_rule"], val["y"])
    pv, pt = cal_n.transform(val[best]) if has_val else None, cal_n.transform(test[best])
    rv, rt = cal_r.transform(val["r_rule"]) if has_val else None, cal_r.transform(test["r_rule"])

    out = test[["dataset", "fold", "patient", "recording", "t_start", "t_end", "y"]].copy()
    out["raw_Neural (SVM)"] = test[best].values
    out["raw_Rules"] = test["r_rule"].values

    def decide(name, sv, st, tau=None):
        if tau is None:
            tau = select_threshold(sv, val["y"], args.criterion) if has_val else args.fixed_threshold
        params[f"tau[{name}]"] = float(tau)
        out[f"dec_{name}"] = (st >= tau).astype(int)
        # calibrated probability for Brier / ECE / risk-coverage
        c = Calibrator(cal_method or "platt")
        if has_val:
            c.fit(sv, val["y"])
        out[f"prob_{name}"] = c.transform(st)
        out[f"thr_{name}"] = float(c.transform(np.array([tau]))[0])   # threshold on the probability scale
        out[f"score_{name}"] = st
        return tau

    decide("Neural (SVM)", pv, pt)
    decide("Rules", rv, rt)

    # --- fixed-alpha fusion: sweep on validation, report the sweep on test too
    sweep = []
    for a in ALPHA_GRID:
        st = a * pt + (1 - a) * rt
        if has_val:
            sv = a * pv + (1 - a) * rv
            tau = select_threshold(sv, val["y"], args.criterion)
            mv = metrics_from_counts(*confusion(val["y"], sv >= tau))
        else:
            tau, mv = args.fixed_threshold, {k: np.nan for k in ["Balanced accuracy", "Sensitivity", "Specificity"]}
        mt = metrics_from_counts(*confusion(test["y"], st >= tau))
        sweep.append({"alpha": a, "tau": tau, "val_BA": float(mv["Balanced accuracy"]),
                      "test_sens": float(mt["Sensitivity"]), "test_spec": float(mt["Specificity"]),
                      "test_BA": float(mt["Balanced accuracy"])})
    sweep = pd.DataFrame(sweep)
    if has_val:
        a_best = float(sweep.loc[sweep["val_BA"].idxmax(), "alpha"])
    else:
        a_best = args.fixed_alpha
    params["alpha_fixed"] = a_best
    sv_f = a_best * pv + (1 - a_best) * rv if has_val else None
    decide("Fusion: fixed α", sv_f, a_best * pt + (1 - a_best) * rt)
    # the paper's original formula on raw scores (for the "before calibration" diagram)
    out["raw_Fusion: fixed α"] = a_best * test[best].values + (1 - a_best) * test["r_rule"].values

    # --- dynamic alpha: alpha_i = alpha0 * (1 - H(p_i))
    def dyn(p, r, a0):
        ai = a0 * (1 - binary_entropy(p)); return ai * p + (1 - ai) * r
    if has_val:
        best_a0, best_ba = 0.0, -1
        for a0 in ALPHA_GRID:
            sv = dyn(pv, rv, a0); tau = select_threshold(sv, val["y"], args.criterion)
            ba = float(metrics_from_counts(*confusion(val["y"], sv >= tau))["Balanced accuracy"])
            if ba > best_ba:
                best_a0, best_ba = a0, ba
    else:
        best_a0 = args.fixed_alpha
    params["alpha0_dynamic"] = float(best_a0)
    decide("Fusion: dynamic α", dyn(pv, rv, best_a0) if has_val else None, dyn(pt, rt, best_a0))

    # --- logistic fusion on [logit p, rule features]; threshold from out-of-fold val scores
    lr_coefs = {}
    feats = lambda d, p: np.column_stack([logit(p)] + [d[f].values for f in RULE_FEATURES])
    if has_val:
        Xv, Xt, yv = feats(val, pv), feats(test, pt), val["y"].values
        groups = val["patient"].values
        n_spl = min(5, len(np.unique(groups)))
        oof = np.zeros(len(val))
        if n_spl >= 2:
            for tr, te in GroupKFold(n_splits=n_spl).split(Xv, yv, groups):
                if len(np.unique(yv[tr])) < 2:
                    oof[te] = np.nan; continue
                m = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Xv[tr], yv[tr])
                oof[te] = m.predict_proba(Xv[te])[:, 1]
        if n_spl < 2 or np.isnan(oof).any():
            m = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Xv, yv)
            oof = m.predict_proba(Xv)[:, 1]
        lr = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Xv, yv)
        lr_coefs = dict(zip(["logit_p_svm"] + RULE_FEATURES + ["intercept"],
                            list(lr.coef_[0]) + [lr.intercept_[0]]))
        decide("Fusion: logistic", oof, lr.predict_proba(Xt)[:, 1])
    else:
        for k in ("dec_", "prob_", "score_"):
            out[f"{k}Fusion: logistic"] = np.nan
    # --- extra systems (neuro-symbolic model, ablations): calibrated and thresholded like the rest
    for name, col, temporal in EXTRA:
        k = int(args.temporal_windows)
        st = causal_min(test, col, k) if temporal else test[col].to_numpy()
        sv = (causal_min(val, col, k) if temporal else val[col].to_numpy()) if has_val else None
        out[f"raw_{name}"] = np.clip(st, 0, 1)
        decide(name, sv, st)
    out["dec_All background"] = 0
    out["prob_All background"] = 0.0
    out["score_All background"] = 0.0
    return FoldResult(out, params, sweep.assign(fold=str(test["fold"].iloc[0])), choice, lr_coefs)


# ---------------------------------------------------------------------------
# aggregation with patient-level bootstrap
# ---------------------------------------------------------------------------
def boot_weights(n_pat, n_boot, rng):
    return rng.multinomial(n_pat, np.full(n_pat, 1.0 / n_pat), size=n_boot)


def ci(arr):
    arr = np.asarray(arr, float); arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return (np.nan, np.nan)
    return (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))


def fmt(v, lo, hi, pct=False, nd=3):
    if not np.isfinite(v):
        return "–"
    if pct:
        return f"{100*v:.1f} [{100*lo:.1f}–{100*hi:.1f}]"
    return f"{v:.{nd}f} [{lo:.{nd}f}–{hi:.{nd}f}]"


def evaluate_dataset(T, args, outdir, name, rng):
    pats = sorted(T["patient"].unique()); pidx = {p: i for i, p in enumerate(pats)}
    T = T.copy(); T["pid"] = T["patient"].map(pidx)
    n_pat = len(pats)
    W = boot_weights(n_pat, args.n_boot, rng)
    Wa = W[: args.n_boot_auc]
    systems = [s for s in SYSTEMS if T[f"dec_{s}"].notna().all()]
    win_rows, ev_rows, cal_rows = [], [], []
    curves = {}
    for s in systems:
        d = T[f"dec_{s}"].values.astype(int); y = T["y"].values
        C = np.zeros((n_pat, 4))
        for i, (tp, fn, fp, tn) in enumerate(
                T.assign(tp=(d == 1) & (y == 1), fn=(d == 0) & (y == 1), fp=(d == 1) & (y == 0), tn=(d == 0) & (y == 0))
                 .groupby("pid")[["tp", "fn", "fp", "tn"]].sum().reindex(range(n_pat), fill_value=0).values):
            C[i] = (tp, fn, fp, tn)
        point = metrics_from_counts(*C.sum(0))
        B = W @ C
        boot = metrics_from_counts(B[:, 0], B[:, 1], B[:, 2], B[:, 3])
        row = {"Dataset": name, "System": s}
        for k in ["Sensitivity", "Specificity", "PPV", "F1", "Balanced accuracy", "MCC", "Accuracy"]:
            lo, hi = ci(boot[k]); row[k] = fmt(float(point[k]), lo, hi, pct=k in ("Sensitivity", "Specificity", "PPV", "Accuracy"))
            row[f"_{k}"] = float(point[k]); row[f"_{k}_lo"] = lo; row[f"_{k}_hi"] = hi
        tp, fn, fp, tn = C.sum(0).astype(int)
        row.update({"TP": tp, "FN": fn, "FP": fp, "TN": tn})
        # AUROC / AUPRC with weighted bootstrap
        if s != "All background":
            sc = T[f"score_{s}"].values
            auc, ap = roc_auc_score(y, sc), average_precision_score(y, sc)
            fpr_grid = np.linspace(0, 1, 201); rec_grid = np.linspace(0, 1, 201)
            aucs, aps, tprs, precs = [], [], [], []
            for w in Wa:
                sw = w[T["pid"].values]
                m = sw > 0
                if y[m].min() == y[m].max():
                    continue
                aucs.append(roc_auc_score(y[m], sc[m], sample_weight=sw[m]))
                aps.append(average_precision_score(y[m], sc[m], sample_weight=sw[m]))
                f, t, _ = roc_curve(y[m], sc[m], sample_weight=sw[m])
                tprs.append(np.interp(fpr_grid, f, t))
                pr, rc, _ = precision_recall_curve(y[m], sc[m], sample_weight=sw[m])
                precs.append(np.interp(rec_grid, rc[::-1], pr[::-1]))
            f, t, _ = roc_curve(y, sc); pr, rc, _ = precision_recall_curve(y, sc)
            curves[s] = dict(fpr=f, tpr=t, prec=pr, rec=rc, fpr_grid=fpr_grid, rec_grid=rec_grid,
                             tpr_band=np.percentile(tprs, [2.5, 97.5], axis=0) if tprs else None,
                             prec_band=np.percentile(precs, [2.5, 97.5], axis=0) if precs else None)
            lo, hi = ci(aucs); row["AUROC"] = fmt(auc, lo, hi); row["_AUROC"] = auc
            lo, hi = ci(aps); row["AUPRC"] = fmt(ap, lo, hi); row["_AUPRC"] = ap
        else:
            row["AUROC"] = "0.500"; row["AUPRC"] = f"{y.mean():.3f} (= prevalence)"
        win_rows.append(row)

        # event level
        E = event_counts_by_patient(T, f"dec_{s}").reindex(pats, fill_value=0)
        Ev = E[["n_ref", "detected", "n_hyp", "tp_hyp", "fp_hyp", "hours"]].values
        pe = event_metrics(Ev.sum(0)); be = event_metrics(W @ Ev)
        erow = {"Dataset": name, "System": s, "Seizures": int(Ev[:, 0].sum()), "Hours": round(float(Ev[:, 5].sum()), 1)}
        for k in pe:
            lo, hi = ci(be[k]); erow[k] = fmt(float(pe[k]), lo, hi, pct=k != "False alarms / 24 h" and k != "Event F1",
                                               nd=2 if k == "False alarms / 24 h" else 3)
        ev_rows.append(erow)

        # calibration (raw vs calibrated probability)
        if s != "All background":
            for kind, col in (("calibrated", f"prob_{s}"), ("raw", f"raw_{s}")):
                if col not in T or T[col].isna().any():
                    continue
                p = np.clip(T[col].values.astype(float), 0, 1)
                per = T.assign(se=(p - y) ** 2, ll=-(y * np.log(np.clip(p, EPS, 1)) + (1 - y) * np.log(np.clip(1 - p, EPS, 1))))
                G = per.groupby("pid")[["se", "ll"]].sum().reindex(range(n_pat), fill_value=0).values
                N = per.groupby("pid").size().reindex(range(n_pat), fill_value=0).values
                bins = np.stack([ece_bins(y[T["pid"].values == i], p[T["pid"].values == i]) for i in range(n_pat)])
                brier, ll = G[:, 0].sum() / N.sum(), G[:, 1].sum() / N.sum()
                bb = (W @ G[:, 0]) / (W @ N); bl = (W @ G[:, 1]) / (W @ N)
                be_ = ece_from_bins(np.einsum("bp,pkc->bkc", W, bins))
                e0 = float(ece_from_bins(bins.sum(0)))
                cal_rows.append({"Dataset": name, "System": s, "Scores": kind,
                                 "Brier": fmt(brier, *ci(bb), nd=4), "Log-loss": fmt(ll, *ci(bl), nd=4),
                                 "ECE": fmt(e0, *ci(be_), nd=4), "_bins": bins.sum(0)})
    return T, pd.DataFrame(win_rows), pd.DataFrame(ev_rows), cal_rows, curves, W


def paired_tests(T, W, name, ref="Neural (SVM)"):
    rows = []
    y = T["y"].values; pid = T["pid"].values; n_pat = W.shape[1]
    for s in SCORED:
        if s == ref or T[f"dec_{s}"].isna().any():
            continue
        b, c, p_mc = mcnemar(y, T[f"dec_{ref}"].values, T[f"dec_{s}"].values)
        a1, a2, z, p_dl = delong_test(y, T[f"score_{s}"].values, T[f"score_{ref}"].values)
        diffs = {}
        for k in ("Sensitivity", "Specificity", "Balanced accuracy"):
            Cs = []
            for sys_ in (s, ref):
                d = T[f"dec_{sys_}"].values
                df = pd.DataFrame({"pid": pid, "tp": (d == 1) & (y == 1), "fn": (d == 0) & (y == 1),
                                   "fp": (d == 1) & (y == 0), "tn": (d == 0) & (y == 0)})
                Cs.append(df.groupby("pid")[["tp", "fn", "fp", "tn"]].sum().reindex(range(n_pat), fill_value=0).values)
            B1, B2 = W @ Cs[0], W @ Cs[1]
            m1 = metrics_from_counts(*B1.T)[k]; m2 = metrics_from_counts(*B2.T)[k]
            p1 = metrics_from_counts(*Cs[0].sum(0))[k]; p2 = metrics_from_counts(*Cs[1].sum(0))[k]
            lo, hi = ci(m1 - m2)
            diffs[f"Δ {k} vs reference [95% CI]"] = f"{100*(p1-p2):+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]"
        rows.append({"Dataset": name, "Reference": ref, "System": s, **diffs,
                     "AUROC (system vs ref)": f"{a1:.3f} vs {a2:.3f}", "DeLong p": pfmt(p_dl),
                     "McNemar (ref-only / system-only correct)": f"{b} / {c}", "McNemar p": pfmt(p_mc)})
    return pd.DataFrame(rows)


def disagreement(T, name):
    y = T["y"].values; dn = T["dec_Neural (SVM)"].values; dr = T["dec_Rules"].values
    df = T["dec_Fusion: fixed α"].values
    cases = {"Both say seizure": (dn == 1) & (dr == 1), "Both say background": (dn == 0) & (dr == 0),
             "Neural only": (dn == 1) & (dr == 0), "Rules only": (dn == 0) & (dr == 1)}
    rows = []
    for k, m in cases.items():
        rows.append({"Dataset": name, "Case": k, "Windows": int(m.sum()), "Seizure windows": int((m & (y == 1)).sum()),
                     "Background windows": int((m & (y == 0)).sum()),
                     "Fusion says seizure": int((m & (df == 1)).sum())})
    dis = dn != dr
    tp_f = (df == 1) & (y == 1)
    summary = {"Dataset": name, "Disagreement rate": float(dis.mean()),
               "Neural correct within disagreements": float((dn[dis] == y[dis]).mean()) if dis.any() else np.nan,
               "Rules correct within disagreements": float((dr[dis] == y[dis]).mean()) if dis.any() else np.nan,
               "Share of fusion true positives that only the rules flagged":
                   float((tp_f & (dn == 0) & (dr == 1)).sum() / max(tp_f.sum(), 1))}
    return pd.DataFrame(rows), summary


def risk_coverage(T, s):
    """Defer the windows closest to the decision boundary. Certainty = |logit(p) - logit(t)|,
    the log-odds distance between the calibrated probability and the calibrated threshold.
    (max(p, 1-p) is NOT used: under class imbalance it defers predicted seizures first.)"""
    y = T["y"].values; p = T[f"prob_{s}"].values; d = T[f"dec_{s}"].values
    cert = np.abs(logit(p) - logit(T[f"thr_{s}"].values)); order = np.argsort(-cert, kind="mergesort")
    res = []
    for cov in np.linspace(0.5, 1.0, 26):
        k = int(round(cov * len(y))); idx = order[:k]
        m = metrics_from_counts(*confusion(y[idx], d[idx]))
        res.append({"coverage": cov, "sens": float(m["Sensitivity"]), "spec": float(m["Specificity"]),
                    "ba": float(m["Balanced accuracy"])})
    return pd.DataFrame(res)


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
def _style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=TEXT2); ax.set_ylabel(ylabel, color=TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bbbbbb")
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)


def _save(fig, path, note=None, note_y=1.02):
    if note:
        fig.text(0.0, note_y, note, ha="left", va="bottom", fontsize=9, color="#b00020", fontweight="bold")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def fig_roc_pr(curves, prev, name, fdir, note):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for s, c in curves.items():
        if s not in FIG_SYSTEMS:
            continue
        col = COLOURS[s]
        axes[0].plot(c["fpr"], c["tpr"], color=col, lw=2, label=s)
        if c["tpr_band"] is not None:
            axes[0].fill_between(c["fpr_grid"], *c["tpr_band"], color=col, alpha=0.15, lw=0)
        axes[1].plot(c["rec"], c["prec"], color=col, lw=2, label=s)
        if c["prec_band"] is not None:
            axes[1].fill_between(c["rec_grid"], *c["prec_band"], color=col, alpha=0.15, lw=0)
    axes[0].plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", label="Chance")
    axes[1].axhline(prev, color="#999999", lw=1, ls="--", label=f"Chance (prevalence {prev:.3f})")
    _style(axes[0], "False-positive rate (1 − specificity)", "Sensitivity")
    _style(axes[1], "Sensitivity (recall)", "Precision")
    axes[0].set_title(f"{name}: ROC (shaded = patient-bootstrap 95% CI)", fontsize=10, color=TEXT, loc="left")
    axes[1].set_title(f"{name}: precision–recall", fontsize=10, color=TEXT, loc="left")
    for ax in axes:
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    h1, l1 = axes[0].get_legend_handles_labels(); h2, l2 = axes[1].get_legend_handles_labels()
    fig.subplots_adjust(bottom=0.27, wspace=0.25)
    fig.legend(h1 + h2[-1:], l1 + l2[-1:], loc="lower center", ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 0.0))
    _save(fig, fdir / f"roc_pr_{name}", note)


def fig_alpha(sweep, alphas, name, fdir, note):
    g = sweep.groupby("alpha")[["test_sens", "test_spec", "test_BA"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6.2, 4))
    for col, lab, c in (("test_sens", "Sensitivity", COLOURS["Neural (SVM)"]),
                        ("test_spec", "Specificity", COLOURS["Rules"]),
                        ("test_BA", "Balanced accuracy", COLOURS["Fusion: fixed α"])):
        ax.plot(g["alpha"], g[col], color=c, lw=2, marker="o", ms=4, label=lab)
    for a in sorted(set(alphas)):
        ax.axvline(a, color="#999999", lw=1, ls=":")
    _style(ax, "α (weight on the neural pathway; 0 = rules only, 1 = network only)", "Test value")
    ax.set_ylim(0, 1.01)
    ax.set_title(f"{name}: fusion weight sweep (threshold chosen on validation; dotted = selected α)",
                 fontsize=9, color=TEXT, loc="left")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, fdir / f"alpha_sweep_{name}", note)


def fig_reliability(cal_rows, name, fdir, note):
    sys_ = [r for r in cal_rows if r["Dataset"] == name]
    names = [n for n in dict.fromkeys(r["System"] for r in sys_) if n in FIG_SYSTEMS]
    fig, axes = plt.subplots(1, len(names), figsize=(3.3 * len(names), 3.4), squeeze=False)
    for ax, s in zip(axes[0], names):
        for r in sys_:
            if r["System"] != s:
                continue
            b = r["_bins"]; m = b[:, 0] >= 20   # hide bins with fewer than 20 windows
            x = b[m, 2] / b[m, 0]; yv = b[m, 1] / b[m, 0]
            ls = "-" if r["Scores"] == "calibrated" else "--"
            ax.plot(x, yv, ls, color=COLOURS[s], lw=2, marker="o", ms=4,
                    label=f"{r['Scores']} (ECE {r['ECE'].split()[0]})", alpha=1 if ls == "-" else 0.55)
        ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls=":")
        _style(ax, "Mean predicted probability", "Observed seizure fraction")
        ax.set_title(s, fontsize=9, color=TEXT, loc="left"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=7)
    _save(fig, fdir / f"reliability_{name}", note)


def fig_risk_coverage(T, name, fdir, note):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for s in SCORED:
        if s not in FIG_SYSTEMS or T[f"prob_{s}"].isna().any():
            continue
        rc = risk_coverage(T, s)
        axes[0].plot(rc["coverage"], rc["sens"], color=COLOURS[s], lw=2, label=s)
        axes[1].plot(rc["coverage"], rc["spec"], color=COLOURS[s], lw=2, label=s)
    _style(axes[0], "Coverage (fraction of windows decided automatically)", "Sensitivity on retained windows")
    _style(axes[1], "Coverage (fraction of windows decided automatically)", "Specificity on retained windows")
    axes[0].set_title(f"{name}: deferring the least certain windows", fontsize=10, color=TEXT, loc="left")
    for ax in axes:
        ax.invert_xaxis(); ax.set_ylim(0, 1.01); ax.legend(frameon=False, fontsize=8)
    _save(fig, fdir / f"risk_coverage_{name}", note)


def fig_confusions(win, name, fdir, note):
    w = win[(win["Dataset"] == name) & (win["System"].isin(FIG_SYSTEMS))]
    fig, axes = plt.subplots(1, len(w), figsize=(3.0 * len(w), 3.1), squeeze=False)
    fig.subplots_adjust(wspace=0.12)
    for j_ax, (ax, (_, r)) in enumerate(zip(axes[0], w.iterrows())):
        M = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]], float)
        frac = M / M.sum(1, keepdims=True)
        ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{int(M[i, j]):,}\n{100*frac[i, j]:.1f}%", ha="center", va="center",
                        fontsize=10, color="white" if frac[i, j] > 0.6 else TEXT)
        ax.set_xticks([0, 1], ["Background", "Seizure"], fontsize=9)
        ax.set_yticks([0, 1], ["Background", "Seizure"] if j_ax == 0 else ["", ""], fontsize=9)
        ax.set_xlabel("Predicted", fontsize=9, color=TEXT2)
        if j_ax == 0:
            ax.set_ylabel("True", fontsize=9, color=TEXT2)
        ax.set_title(r["System"], fontsize=10, color=TEXT, loc="left")
    _save(fig, fdir / f"confusion_{name}", note)


def fig_bars(win, name, fdir, note):
    w = win[(win["Dataset"] == name) & (win["System"].isin(FIG_SYSTEMS))]
    ks = ["Sensitivity", "Specificity", "Balanced accuracy"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, k in zip(axes, ks):
        x = np.arange(len(w))
        v = w[f"_{k}"].values; lo = w[f"_{k}_lo"].values; hi = w[f"_{k}_hi"].values
        ax.bar(x, v, color=[COLOURS[s] for s in w["System"]], width=0.7, edgecolor="white", linewidth=2)
        ax.errorbar(x, v, yerr=[v - lo, hi - v], fmt="none", ecolor=TEXT, elinewidth=1.2, capsize=4)
        short = {"Neural (SVM)": "Neural", "Rules": "Rules", "Fusion: fixed α": "Fixed α",
                 "Fusion: dynamic α": "Dynamic α", "Fusion: logistic": "Logistic"}
        short.update({"NeSy (proposed)": "NeSy", "NeSy w/o concept loss": "w/o concept loss",
                      "NeSy, joint training": "Joint", "NeSy, joint, free logic": "Joint, free",
                      "Joint w/o concept loss": "Joint, no concepts",
                      "Concepts + dense head": "Dense head", "NeSy, fixed ACNS weights": "Fixed weights",
                      "NeSy w/o evolution clause": "w/o evolution", "Rule distillation": "Distillation"})
        ax.set_xticks(x, [short.get(s, s) for s in w["System"]], fontsize=8, rotation=30, ha="right")
        _style(ax, "", ""); ax.set_title(k, fontsize=10, color=TEXT, loc="left")
        ax.set_ylim(0, 1.02); ax.grid(axis="x", visible=False)
    fig.suptitle(f"{name}: window-level performance (error bars = patient-bootstrap 95% CI)",
                 fontsize=10, color=TEXT, x=0.01, ha="left", y=1.04)
    _save(fig, fdir / f"bars_{name}", note, note_y=1.12)


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def check_input(D, neural_cols):
    need = {"dataset", "fold", "role", "patient", "recording", "t_start", "t_end", "y", "r_rule", *RULE_FEATURES,
            *neural_cols, *[c for _, c, _ in EXTRA]}
    miss = need - set(D.columns)
    if miss:
        sys.exit(f"Input is missing columns: {sorted(miss)}")
    D["fold"] = D["fold"].astype(str); D["patient"] = D["patient"].astype(str)
    bad = set(D["role"].unique()) - {"val", "test"}
    if bad:
        sys.exit(f"role must be 'val' or 'test'; found {bad}")
    problems = []
    for (ds, f), g in D.groupby(["dataset", "fold"]):
        vp, tp = set(g.loc[g.role == "val", "patient"]), set(g.loc[g.role == "test", "patient"])
        if vp & tp:
            problems.append(f"{ds} fold {f}: patients in both validation and test: {sorted(vp & tp)[:10]}")
    dup = D[D.role == "test"].duplicated(["dataset", "recording", "t_start"]).sum()
    if dup:
        problems.append(f"{dup} test windows appear in more than one fold")
    if problems:
        sys.exit("LEAKAGE CHECK FAILED:\n  " + "\n  ".join(problems))
    print("Leakage check passed: no patient is both validation and test within any fold; each test window used once.")
    return D


def run(args):
    neural_cols = [c.strip() for c in (args.neural_cols or "p_svm").split(",")]
    register_extra_systems(getattr(args, "extra_systems", ""), int(getattr(args, "temporal_windows", 0)))
    D = check_input(pd.read_csv(args.csv), neural_cols)
    out = Path(args.out); (out / "tables").mkdir(parents=True, exist_ok=True); (out / "figures").mkdir(exist_ok=True)
    rng = np.random.default_rng(args.seed)
    note = "SIMULATED DATA – not results" if args.simulated else None
    all_win, all_ev, all_cal, all_pt, all_dis, all_params, all_choice, summaries = [], [], [], [], [], [], [], []
    for ds, Dd in D.groupby("dataset"):
        folds, sweeps, alphas = [], [], []
        for f, g in Dd.groupby("fold"):
            r = fit_fold(g[g.role == "val"], g[g.role == "test"], args, neural_cols)
            folds.append(r.test); sweeps.append(r.sweep); alphas.append(r.params["alpha_fixed"])
            all_params.append({"dataset": ds, "fold": f, **r.params, **{f"lr_{k}": v for k, v in r.lr_coefs.items()}})
            if r.neural_choice is not None:
                all_choice.append(r.neural_choice.assign(dataset=ds, fold=f))
        T = pd.concat(folds, ignore_index=True)
        T, win, ev, cal, curves, W = evaluate_dataset(T, args, out, ds, rng)
        all_win.append(win); all_ev.append(ev); all_cal += cal
        all_pt.append(paired_tests(T, W, ds))
        if EXTRA:
            all_pt.append(paired_tests(T, W, ds, ref=EXTRA[0][0]))
        dtab, dsum = disagreement(T, ds); all_dis.append(dtab); summaries.append(dsum)
        sweep = pd.concat(sweeps); sweep.to_csv(out / "tables" / f"alpha_sweep_{ds}.csv", index=False)
        # per-patient table (useful for LOPO)
        pp = []
        for s in SCORED:
            if T[f"dec_{s}"].isna().any():
                continue
            for p, g in T.groupby("patient"):
                m = metrics_from_counts(*confusion(g["y"], g[f"dec_{s}"]))
                pp.append({"patient": p, "system": s, "seizure windows": int(g["y"].sum()),
                           "sensitivity": float(m["Sensitivity"]), "specificity": float(m["Specificity"])})
        pd.DataFrame(pp).to_csv(out / "tables" / f"per_patient_{ds}.csv", index=False)
        T.to_csv(out / f"test_predictions_{ds}.csv.gz", index=False)
        prev = float(T["y"].mean())
        fdir = out / "figures"
        fig_roc_pr(curves, prev, ds, fdir, note)
        fig_alpha(sweep, alphas, ds, fdir, note)
        fig_reliability(cal, ds, fdir, note)
        fig_risk_coverage(T, ds, fdir, note)
        fig_confusions(win, ds, fdir, note)
        fig_bars(win, ds, fdir, note)

    win = pd.concat(all_win); ev = pd.concat(all_ev)
    calt = pd.DataFrame([{k: v for k, v in r.items() if k != "_bins"} for r in all_cal])
    pt = pd.concat(all_pt); dis = pd.concat(all_dis)
    show = ["Dataset", "System", "Sensitivity", "Specificity", "PPV", "F1", "Balanced accuracy", "MCC", "AUROC", "AUPRC", "Accuracy"]
    win.drop(columns=[c for c in win.columns if c in ("_bins",)], errors="ignore").to_csv(
        out / "tables" / "T5_window_level_numeric.csv", index=False)
    tables = {"T5_window_level": win[show], "T6_event_level": ev, "T7_calibration": calt,
              "paired_comparisons": pt, "S1_disagreement": dis, "S1_disagreement_summary": pd.DataFrame(summaries),
              "selected_parameters": pd.DataFrame(all_params)}
    if all_choice:
        tables["T4_imbalance_strategies"] = pd.concat(all_choice)
    with open(out / "tables" / "ALL_TABLES.md", "w", encoding="utf-8") as fh:
        if args.simulated:
            fh.write("> **SIMULATED DATA — these numbers are not results.**\n\n")
        for k, t in tables.items():
            t.to_csv(out / "tables" / f"{k}.csv", index=False)
            fh.write(f"## {k}\n\n{t.to_markdown(index=False, floatfmt='.4g')}\n\n")
    print(f"\nDone. Tables in {out/'tables'}, figures in {out/'figures'}.")
    print(win[show].to_string(index=False))


# ---------------------------------------------------------------------------
# synthetic demo data (to test the pipeline end to end)
# ---------------------------------------------------------------------------
def make_demo(path, seed=0):
    rng = np.random.default_rng(seed)
    rows = []

    def recording(ds, pat, rec, hours, n_sz, pskill, rskill):
        n = int(hours * 3600 / 4); y = np.zeros(n, int)
        for _ in range(n_sz):
            s = rng.integers(0, n - 40); y[s:s + rng.integers(8, 30)] = 1
        z_n = rng.normal(0, 1, n) + pskill * y
        p = 1 / (1 + np.exp(-(z_n - 4.0)))
        feats = {}
        for f, k in zip(RULE_FEATURES, (1.2, 0.6, 0.8, 0.9)):
            feats[f] = np.clip(rng.normal(0.35, 0.2, n) + rskill * k * 0.25 * y, 0, 1)
        r = np.clip(0.35 * feats["morphology"] + 0.25 * feats["rhythmicity"] + 0.25 * feats["evolution"]
                    + 0.15 * feats["synchrony"] + rng.normal(0, 0.05, n), 0, 1)
        for i in range(n):
            rows.append((ds, pat, rec, 4.0 * i, 4.0 * i + 4, y[i], p[i], r[i], *(feats[f][i] for f in RULE_FEATURES)))

    # "TUSZ-like": official split, 12 dev patients (val), 12 eval patients (test)
    for i in range(24):
        recording("TUSZ-like", f"t{i:03d}", f"t{i:03d}_s001_t000.edf", 1.0, rng.integers(1, 4), 1.6, 2.0)
    # "Siena-like": 8 patients, LOPO
    for i in range(8):
        recording("Siena-like", f"PN{i:02d}", f"PN{i:02d}-1.edf", 1.5, rng.integers(1, 4), 2.2, 1.6)
    cols = ["dataset", "patient", "recording", "t_start", "t_end", "y", "p_svm", "r_rule", *RULE_FEATURES]
    W = pd.DataFrame(rows, columns=cols)
    W["p_svm_balanced"] = np.clip(W["p_svm"] ** 0.6 + rng.normal(0, 0.02, len(W)), 0, 1)
    parts = []
    t = W[W.dataset == "TUSZ-like"].copy()
    t["fold"] = "official"; t["role"] = np.where(t["patient"].str[1:].astype(int) < 12, "val", "test")
    parts.append(t)
    s = W[W.dataset == "Siena-like"]; pats = sorted(s.patient.unique())
    for k, tp in enumerate(pats):
        others = [p for p in pats if p != tp]; vp = others[k % len(others): k % len(others) + 2]
        if len(vp) < 2:
            vp = others[:2]
        parts.append(s[s.patient == tp].assign(fold=str(k), role="test"))
        parts.append(s[s.patient.isin(vp)].assign(fold=str(k), role="val"))
    pd.concat(parts).to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# utilities
# ---------------------------------------------------------------------------
def check_splits(args):
    def ids(f):
        return {re.split(r"[\\/]", l.strip())[-1].split("_")[0] for l in open(f) if l.strip()}
    S = {k: ids(getattr(args, k)) for k in ("train", "dev", "eval")}
    for k, v in S.items():
        print(f"{k:5s}: {len(v)} patients")
    for a, b in (("train", "dev"), ("train", "eval"), ("dev", "eval")):
        o = S[a] & S[b]
        print(f"{a} ∩ {b}: {len(o)} patients" + (f" -> {sorted(o)[:20]}" if o else ""))


def convert_legacy(args):
    df = pd.read_csv(args.csv)
    lab = df["true_label"].astype(str).str.lower()
    out = pd.DataFrame({
        "dataset": args.dataset, "fold": "legacy", "role": "test",
        "patient": df["edf_file"].astype(str).str.split("_").str[0],
        "recording": df["edf_file"], "t_start": df["segment_start"], "t_end": df["segment_end"],
        "y": (lab != "bckg").astype(int), "p_svm": df["svm_prob"], "r_rule": df["rule_conf"]})
    for f in RULE_FEATURES:
        out[f] = df[f]
    out.to_csv(args.out, index=False)
    print(f"Wrote {len(out)} windows, {out['y'].sum()} seizure windows, {out['patient'].nunique()} patients -> {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); d = sub.add_parser("demo")
    for p in (r, d):
        p.add_argument("--out", required=True)
        p.add_argument("--criterion", choices=["ba", "sens80"], default="ba")
        p.add_argument("--n-boot", type=int, default=2000)
        p.add_argument("--n-boot-auc", type=int, default=200)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--fixed-alpha", type=float, default=0.2)
        p.add_argument("--fixed-threshold", type=float, default=0.5)
        p.add_argument("--no-calibration", action="store_true")
        p.add_argument("--extra-systems", default="",
                       help="extra per-window score columns evaluated as systems, 'col[:Name],...' "
                            "(e.g. p_nesy_full,p_nesy_no_concept_loss); the first is the reference for a "
                            "second set of paired comparisons")
        p.add_argument("--temporal-windows", type=int, default=0,
                       help="also evaluate the first extra system with the temporal rule 'ictal in the last "
                            "K windows' (K=3 gives 12 s, the ACNS 10-s minimum)")
    r.add_argument("--csv", required=True)
    r.add_argument("--neural-cols", default="p_svm_plain,p_svm_balanced,p_svm_smote",
                   help="neural-pathway columns; the best on validation balanced accuracy is used per fold")
    r.add_argument("--simulated", action="store_true")
    c = sub.add_parser("check-splits")
    for k in ("train", "dev", "eval"):
        c.add_argument(f"--{k}", required=True)
    L = sub.add_parser("convert-legacy")
    L.add_argument("--csv", required=True); L.add_argument("--dataset", required=True); L.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "demo":
        Path(a.out).mkdir(parents=True, exist_ok=True)
        a.csv = str(make_demo(Path(a.out) / "demo_windows.csv"))
        a.neural_cols = "p_svm,p_svm_balanced"; a.simulated = True
        run(a)
    elif a.cmd == "run":
        run(a)
    elif a.cmd == "check-splits":
        check_splits(a)
    else:
        convert_legacy(a)


if __name__ == "__main__":
    main()
