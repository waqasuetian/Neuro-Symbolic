#!/usr/bin/env python3
"""Window-level sensitivity of each detector per seizure type (reviewer 3, comment 10).

    python scripts/per_type_sensitivity.py --config configs/tusz.yaml \
        --pred results/TUSZ/eval/test_predictions_TUSZ.csv.gz --out results/TUSZ/eval/tables/per_type.csv
"""
import argparse

import pandas as pd

import _bootstrap  # noqa: F401
from seizure_hybrid.config import load_config
from seizure_hybrid.dataset import load_index

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", required=True, help="dataset config of the TEST data")
ap.add_argument("--pred", required=True, help="test_predictions_<dataset>.csv.gz written by evaluate.py")
ap.add_argument("--out", required=True)
a = ap.parse_args()

ix = load_index(load_config(a.config))[["recording", "t_start", "seizure_type"]]
pr = pd.read_csv(a.pred, dtype={"recording": str})
df = pr.merge(ix, on=["recording", "t_start"], how="left", validate="one_to_one")
df = df[df["y"] == 1].copy()
df["seizure_type"] = df["seizure_type"].fillna("").replace("", "unspecified")
systems = [c[4:] for c in df.columns if c.startswith("dec_") and c != "dec_All background" and df[c].notna().all()]
rows = []
for t, g in df.groupby("seizure_type"):
    row = {"seizure_type": t, "patients": g["patient"].nunique(), "seizure_windows": len(g)}
    for s in systems:
        row[f"sensitivity % ({s})"] = round(100 * g[f"dec_{s}"].mean(), 1)
    rows.append(row)
out = pd.DataFrame(rows).sort_values("seizure_windows", ascending=False)
out.to_csv(a.out, index=False)
print(out.to_string(index=False))
