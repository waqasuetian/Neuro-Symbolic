#!/usr/bin/env python3
"""Join the neuro-symbolic run to the baseline run so every system is scored on the same windows.

    python scripts/merge_runs.py --base results/Siena/windows_all.csv.gz \
        --add results/Siena_nesy/windows_all.csv.gz --out results/Siena_all/windows_all.csv.gz

Rows are matched on (fold, role, recording, t_start). The script stops if the two runs do not
contain exactly the same windows or labels (different splits or preprocessing).
"""
import argparse
from pathlib import Path

import pandas as pd

KEYS = ["fold", "role", "recording", "t_start"]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--base", required=True, help="windows_all from the hybrid (baseline) run")
ap.add_argument("--add", required=True, help="windows_all from the --model nesy run")
ap.add_argument("--out", required=True)
a = ap.parse_args()

dt = {"fold": str, "patient": str, "recording": str}
base, add = pd.read_csv(a.base, dtype=dt), pd.read_csv(a.add, dtype=dt)
if len(base) != len(add):
    raise SystemExit(f"different number of windows: base {len(base)}, add {len(add)}")
new_cols = [c for c in add.columns if c not in base.columns]
m = base.merge(add[KEYS + ["y"] + new_cols], on=KEYS, how="inner", suffixes=("", "_add"), validate="one_to_one")
if len(m) != len(base):
    raise SystemExit(f"only {len(m)} of {len(base)} windows matched; the runs used different splits or preprocessing")
if (m["y"] != m["y_add"]).any():
    raise SystemExit("labels differ between the runs")
m = m.drop(columns=["y_add"])
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
m.to_csv(a.out, index=False)
print(f"{len(m)} windows, {len(new_cols)} columns added: {', '.join(new_cols)}\n-> {a.out}")
