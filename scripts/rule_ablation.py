#!/usr/bin/env python3
"""Rule ablation and rule-weight comparison (supplementary table; reviewer 1, V2).

For every fold, each variant of the rule score gets its decision threshold on validation
patients (maximum balanced accuracy); test windows of all folds are then pooled.
Variants: the paper's weights, uniform weights, and the paper's weights with one rule removed.

    python scripts/rule_ablation.py --csv results/Siena/windows_all.csv.gz --out results/Siena/eval/tables/rule_ablation.csv
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RULES = ["morphology", "rhythmicity", "evolution", "synchrony"]
PAPER = {"morphology": 0.35, "rhythmicity": 0.25, "evolution": 0.25, "synchrony": 0.15}


def best_threshold(s, y):
    cand = np.unique(s)
    best, best_ba = 0.5, -1.0
    for t in cand:
        d = s >= t
        sens = d[y == 1].mean() if (y == 1).any() else 0
        spec = (~d[y == 0]).mean() if (y == 0).any() else 0
        if (sens + spec) / 2 > best_ba:
            best, best_ba = t, (sens + spec) / 2
    return best


def variants():
    yield "paper weights (0.35/0.25/0.25/0.15)", PAPER
    yield "uniform weights", {r: 0.25 for r in RULES}
    for r in RULES:
        w = {k: v for k, v in PAPER.items() if k != r}
        tot = sum(w.values())
        yield f"without {r}", {k: v / tot for k, v in w.items()}


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--csv", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
D = pd.read_csv(a.csv, dtype={"fold": str, "patient": str})
rows = []
for ds, Dd in D.groupby("dataset"):
    for name, w in variants():
        ys, ss, ds_ = [], [], []
        for _, g in Dd.groupby("fold"):
            v, t = g[g.role == "val"], g[g.role == "test"]
            sv = sum(w[r] * v[r].to_numpy() for r in w)
            st = sum(w[r] * t[r].to_numpy() for r in w)
            tau = best_threshold(sv, v["y"].to_numpy())
            ys.append(t["y"].to_numpy()); ss.append(st); ds_.append(st >= tau)
        y, s, d = np.concatenate(ys), np.concatenate(ss), np.concatenate(ds_)
        sens, spec = d[y == 1].mean(), (~d[y == 0]).mean()
        rows.append({"dataset": ds, "variant": name, "sensitivity_%": round(100 * sens, 1),
                     "specificity_%": round(100 * spec, 1), "balanced_accuracy": round((sens + spec) / 2, 3),
                     "AUROC": round(roc_auc_score(y, s), 3) if 0 < y.sum() < len(y) else np.nan})
out = pd.DataFrame(rows)
out.to_csv(a.out, index=False)
print(out.to_string(index=False))
