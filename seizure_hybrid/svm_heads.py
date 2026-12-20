"""Scaler + PCA + SVM heads on the 128-d deep features (manuscript Section 4.3-4.4).

Changes from the legacy code (reviewer 1 V1, reviewer 3 comment 9):
  * scaler and PCA are fitted on training-patient features only
  * three heads share the same features so imbalance strategies can be compared cheaply:
      plain     SVM on a random subsample with the natural class ratio
      balanced  SVM with class weights inversely proportional to class frequency
      smote     SVM after SMOTE oversampling of the training features (never val/test)
  * C is chosen per head on validation-patient AUROC
  * outputs are sigmoid(decision function); probability calibration is done later, on
    validation patients, by scripts/evaluate.py
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def smote(X: np.ndarray, y: np.ndarray, k: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Minimal SMOTE (Chawla et al., 2002): interpolate minority samples to a 1:1 ratio."""
    Xm = X[y == 1]
    n_new = int((y == 0).sum() - (y == 1).sum())
    if len(Xm) < 2 or n_new <= 0:
        return X, y
    kk = min(k, len(Xm) - 1)
    nn = NearestNeighbors(n_neighbors=kk + 1).fit(Xm)
    neigh = nn.kneighbors(Xm, return_distance=False)[:, 1:]
    base = rng.integers(len(Xm), size=n_new)
    other = neigh[base, rng.integers(kk, size=n_new)]
    lam = rng.random((n_new, 1))
    syn = Xm[base] + lam * (Xm[other] - Xm[base])
    return np.vstack([X, syn]), np.concatenate([y, np.ones(n_new, dtype=y.dtype)])


def _subsample(y: np.ndarray, max_n: int, rng) -> np.ndarray:
    """Random subset with the natural class ratio, keeping at least 50 positives if available."""
    n = len(y)
    if n <= max_n:
        return np.arange(n)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n_pos = min(len(pos), max(50, int(round(max_n * len(pos) / n))))
    return np.sort(np.concatenate([rng.choice(pos, n_pos, replace=False),
                                   rng.choice(neg, max_n - n_pos, replace=False)]))


def fit_heads(F_tr, y_tr, F_val, y_val, scfg: dict, seed: int):
    rng = np.random.default_rng(seed)
    y_tr, y_val = np.asarray(y_tr).astype(int), np.asarray(y_val).astype(int)
    scaler = StandardScaler().fit(F_tr)
    Z_tr = scaler.transform(F_tr)
    n_comp = int(min(scfg["pca_components"], Z_tr.shape[1], len(Z_tr) - 1))
    pca = PCA(n_components=n_comp, random_state=seed).fit(Z_tr)
    P_tr = pca.transform(Z_tr)
    # validation subset for choosing C (all seizures + background), to bound SVM cost
    vi = _subsample(y_val, 50000, rng) if len(y_val) > 50000 else np.arange(len(y_val))
    P_val = pca.transform(scaler.transform(F_val[vi]))
    yv = y_val[vi]
    sub = _subsample(y_tr, int(scfg["max_train_windows"]), rng)
    Xs, ys = P_tr[sub], y_tr[sub]
    heads, report = {}, []
    for head in scfg["heads"]:
        X, y, cw = Xs, ys, None
        if head == "balanced":
            cw = "balanced"
        elif head == "smote":
            neg = np.flatnonzero(ys == 0)
            keep = np.concatenate([np.flatnonzero(ys == 1),
                                   rng.choice(neg, min(len(neg), int(scfg["max_train_windows"]) // 2), replace=False)])
            X, y = smote(Xs[keep], ys[keep], int(scfg["smote_k"]), rng)
        elif head != "plain":
            raise ValueError(f"unknown SVM head {head}")
        best = (None, -1.0, None)
        for C in scfg["C_grid"]:
            svm = SVC(C=float(C), kernel="rbf", gamma="scale", class_weight=cw, random_state=seed).fit(X, y)
            auc = roc_auc_score(yv, svm.decision_function(P_val)) if 0 < yv.sum() < len(yv) else float("nan")
            if best[0] is None or auc > best[1]:
                best = (svm, auc, C)
        heads[head] = best[0]
        report.append({"head": head, "C": best[2], "val_auroc": best[1], "train_windows": len(y),
                       "train_seizure_windows": int(y.sum()), "n_support": int(best[0].n_support_.sum())})
    return scaler, pca, heads, report


def predict_heads(scaler, pca, heads: dict, F: np.ndarray) -> dict:
    P = pca.transform(scaler.transform(F))
    return {f"p_svm_{name}": 1.0 / (1.0 + np.exp(-svm.decision_function(P))) for name, svm in heads.items()}
