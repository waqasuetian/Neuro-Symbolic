#!/usr/bin/env python3
"""Evidence that the neuro-symbolic model's concepts and logic are real (manuscript Section [x]).

    python scripts/nesy_interpretability.py --run-dir results/Siena_nesy --out results/Siena_nesy/interpretability

Reads windows_all.csv.gz and fold_*/fold_record.json of a `--model nesy` run and writes:
  concept_fidelity.csv      AUROC of each neural predicate against its rule-engine label and
                            against the seizure label; mean truth degree in seizure vs background
  interventions.csv         sensitivity / specificity / balanced accuracy of the full model with
                            its own concepts, with rule-engine concepts (intervention, Koh et al.
                            2020) and with thresholded concepts (leakage check); the threshold is
                            chosen on validation patients for each fold
  deletion.csv              mean drop in P(ictal) when one concept is set to 0, over windows the
                            model calls ictal, next to the mean clause contributions
  learned_parameters.csv    clause weights, literal weights and evolution thresholds per fold,
                            with the mean and range across folds
  explanations.csv / .md    the most confident true and false alarms with concepts and the
                            clause that fired
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CONCEPTS = ["discharges", "rhythmic", "field"]


def best_threshold(s, y):
    best, best_ba = 0.5, -1.0
    for t in np.unique(np.quantile(s, np.linspace(0, 1, 401))):
        d = s >= t
        sens = d[y == 1].mean() if (y == 1).any() else 0.0
        spec = (~d[y == 0]).mean() if (y == 0).any() else 0.0
        if (sens + spec) / 2 > best_ba:
            best, best_ba = t, (sens + spec) / 2
    return best


def metrics(y, d):
    sens = d[y == 1].mean() if (y == 1).any() else np.nan
    spec = (~d[y == 0]).mean() if (y == 0).any() else np.nan
    return sens, spec, (sens + spec) / 2


def auc(y, s):
    return roc_auc_score(y, s) if 0 < np.sum(y) < len(y) else np.nan


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--run-dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n-examples", type=int, default=3)
a = ap.parse_args()
run, out = Path(a.run_dir), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
D = pd.read_csv(run / "windows_all.csv.gz", dtype={"fold": str, "patient": str, "recording": str})
records = sorted(run.glob("fold_*/fold_record.json"))
V = json.load(open(records[0])).get("explained_variant", "full") if records else "full"
P_COL = f"p_nesy_{V}"
if V is None or P_COL not in D or "c_discharges" not in D:
    raise SystemExit("this run has no variant with interpretability columns (sequential, joint or full)")
print(f"Interpretability of variant '{V}'")
T = D[D.role == "test"].copy()
y = T["y"].to_numpy()
md = []

# 1. concept fidelity
rows = []
for n in CONCEPTS:
    c, lbl = T[f"c_{n}"].to_numpy(), T[f"lbl_{n}"].to_numpy()
    rows.append({"concept": n, "AUROC vs rule-engine label": round(auc(lbl, c), 3),
                 "agreement at 0.5": round(float(((c >= 0.5) == (lbl >= 0.5)).mean()), 3),
                 "AUROC vs seizure label": round(auc(y, c), 3),
                 "mean truth degree, seizure": round(float(c[y == 1].mean()), 3),
                 "mean truth degree, background": round(float(c[y == 0].mean()), 3),
                 "rule-engine label rate, seizure": round(float(lbl[y == 1].mean()), 3),
                 "rule-engine label rate, background": round(float(lbl[y == 0].mean()), 3)})
fid = pd.DataFrame(rows)
fid.to_csv(out / "concept_fidelity.csv", index=False)
md.append(("Concept fidelity (test windows)", fid))

# 2. interventions and hard concepts, threshold per fold from validation
res = {k: [] for k in ("own", "intervene", "hard")}
ys = []
for f, g in D.groupby("fold"):
    v, t = g[g.role == "val"], g[g.role == "test"]
    tau = best_threshold(v[P_COL].to_numpy(), v["y"].to_numpy())
    ys.append(t["y"].to_numpy())
    res["own"].append(t[P_COL].to_numpy() >= tau)
    res["intervene"].append(t["p_nesy_intervene"].to_numpy() >= tau)
    res["hard"].append(t["p_nesy_hard"].to_numpy() >= tau)
yy = np.concatenate(ys)
rows = []
for k, label in (("own", "own concepts (model as deployed)"), ("intervene", "rule-engine concepts (intervention)"),
                 ("hard", "own concepts thresholded at 0.5")):
    s_, sp, ba = metrics(yy, np.concatenate(res[k]))
    rows.append({"concepts given to the logic": label, "sensitivity %": round(100 * s_, 1),
                 "specificity %": round(100 * sp, 1), "balanced accuracy": round(ba, 3)})
iv = pd.DataFrame(rows)
iv["AUROC"] = [round(auc(y, T[c].to_numpy()), 3) for c in (P_COL, "p_nesy_intervene", "p_nesy_hard")]
iv.to_csv(out / "interventions.csv", index=False)
md.append(("Interventions on the concepts (test windows)", iv))

# 3. deletion
taus = {f: best_threshold(g[g.role == "val"][P_COL].to_numpy(), g[g.role == "val"]["y"].to_numpy())
        for f, g in D.groupby("fold")}
T["_tau"] = T["fold"].map(taus)
called = T[T[P_COL] >= T["_tau"]]
clauses = [c[len("contrib_"):] for c in T.columns if c.startswith("contrib_")]
rows = []
for n in CONCEPTS:
    drop = (called[P_COL] - called[f"p_nesy_delete_{n}"]).to_numpy()
    rows.append({"concept set to 0": n, "windows called ictal": len(called),
                 "mean drop in P(ictal)": round(float(drop.mean()), 3) if len(drop) else np.nan,
                 "share of alarms lost": round(float((called[f"p_nesy_delete_{n}"] < called["_tau"]).mean()), 3)
                 if len(called) else np.nan})
de = pd.DataFrame(rows)
for c in clauses:
    de[f"mean contribution {c}"] = round(float(called[f"contrib_{c}"].mean()), 3) if len(called) else np.nan
de.to_csv(out / "deletion.csv", index=False)
md.append(("Deletion test (windows the model calls ictal)", de))

# 4. learned parameters across folds
recs = []
for fr in sorted(run.glob("fold_*/fold_record.json")):
    r = json.load(open(fr))
    for variant, params in r.get("learned_parameters", {}).items():
        recs.append({"fold": r["fold"], "variant": variant, **params})
P = pd.DataFrame(recs)
P.to_csv(out / "learned_parameters_by_fold.csv", index=False)
if not P.empty:
    num = [c for c in P.columns if c not in ("fold", "variant")]
    S = P.groupby("variant")[num].agg(["mean", "min", "max"]).T.round(3)
    S.to_csv(out / "learned_parameters.csv")
    full = P[P.variant == V][num].dropna(axis=1, how="all").agg(["mean", "min", "max"]).T.round(3).reset_index()
    full.columns = ["parameter", "mean", "min", "max"]
    md.append((f"Learned parameters of '{V}' across folds", full))

# 5. explanation examples
K = T[[f"contrib_{c}" for c in clauses]].to_numpy()
T["fired"] = ["+".join(c for c, v in zip(clauses, row) if v >= row.max() - 1e-3) for row in K]   # ties named together
cols = ["fold", "patient", "recording", "t_start", "y", P_COL] + [f"c_{n}" for n in CONCEPTS] + \
       ["evolving_atom"] + [f"contrib_{c}" for c in clauses] + ["fired"]
tp = T[(T[P_COL] >= T["_tau"]) & (T["y"] == 1)].nlargest(a.n_examples, P_COL).assign(kind="true alarm")
fp = T[(T[P_COL] >= T["_tau"]) & (T["y"] == 0)].nlargest(a.n_examples, P_COL).assign(kind="false alarm")
fn = T[(T[P_COL] < T["_tau"]) & (T["y"] == 1)].nsmallest(a.n_examples, P_COL).assign(kind="missed seizure")
ex = pd.concat([tp, fp, fn])[["kind"] + cols].round(3)
ex.to_csv(out / "explanations.csv", index=False)
md.append(("Explanation examples (inspect the EEG of each before using them in the paper)", ex))

with open(out / "ALL_INTERPRETABILITY.md", "w", encoding="utf-8") as fh:
    for title, tab in md:
        fh.write(f"## {title}\n\n{tab.to_markdown(index=False)}\n\n")
for title, tab in md:
    print(f"\n== {title}\n{tab.to_string(index=False)}")
