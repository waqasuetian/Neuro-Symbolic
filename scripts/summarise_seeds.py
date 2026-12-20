#!/usr/bin/env python3
"""Mean +/- SD of window-level results over repeated runs (different seeds).

    for s in 1 2 3 4 5; do
      python scripts/run_experiment.py --config configs/siena.yaml --set network.seed=$s --tag seed$s
      python scripts/evaluate.py run --csv results/Siena_seed$s/windows_all.csv.gz --out results/Siena_seed$s/eval
    done
    python scripts/summarise_seeds.py results/Siena_seed*/eval --out results/Siena_seeds.csv
"""
import argparse
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("eval_dirs", nargs="+")
ap.add_argument("--out", required=True)
a = ap.parse_args()
metrics = ["Sensitivity", "Specificity", "PPV", "F1", "Balanced accuracy", "MCC", "AUROC", "AUPRC"]
frames = []
for d in a.eval_dirs:
    t = pd.read_csv(Path(d) / "tables" / "T5_window_level_numeric.csv")
    frames.append(t.assign(run=str(d)))
df = pd.concat(frames)
cols = [f"_{m}" for m in metrics if f"_{m}" in df.columns]
g = df.groupby(["Dataset", "System"])[cols]
mean, sd = g.mean(), g.std()
out = mean.copy()
for c in cols:
    out[c] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(mean[c], sd[c].fillna(0))]
out.columns = [c.lstrip("_") for c in out.columns]
out["runs"] = g.size()
out.reset_index().to_csv(a.out, index=False)
print(out.reset_index().to_string(index=False))
