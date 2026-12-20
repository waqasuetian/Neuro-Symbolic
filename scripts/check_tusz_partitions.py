#!/usr/bin/env python3
"""Find TUSZ files outside the official train/dev/eval folders, and remove their windows from a
finished run without retraining.

    python scripts/check_tusz_partitions.py --config configs/tusz.yaml       (run from the repository folder)
    python scripts/check_tusz_partitions.py --config configs/tusz.yaml \
        --windows results/TUSZ/windows_all.csv.gz --out results/TUSZ_clean/windows_all.csv.gz

Why: earlier versions assigned windows to a fold by patient ID alone. An EDF file anywhere under
the data root (for example an old merged "test" folder holding copies of dev and eval) therefore
joined the validation or test set of its patient, so those windows were scored twice. Current
versions ignore such files (seizure_hybrid/dataset.py, load_index).

Removing these windows from windows_all is enough: training used only training patients, so no
test information reached the models, and evaluate.py re-fits calibration, thresholds and fusion
weights on the cleaned validation windows.
"""
import argparse
from pathlib import Path

import pandas as pd
import yaml

OFFICIAL = ("train", "dev", "eval")
EXPECTED = {"val": "dev", "test": "eval"}   # official TUSZ fold

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", required=True, help="the TUSZ config (only 'root' and 'cache_dir' are read)")
ap.add_argument("--windows", help="windows_all.csv.gz of a finished TUSZ run (official fold) to check")
ap.add_argument("--out", help="write the cleaned windows_all here (needs --windows)")
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config, encoding="utf-8"))   # standalone: works in any copy of the repository
root, cache = Path(cfg["root"]), Path(cfg["cache_dir"])
R = pd.read_csv(cache / "recordings.csv", dtype={"recording": str, "patient": str, "partition": str})
R["status"] = R["status"].fillna("")

print("== Recordings by partition (all files found under the root)")
print(R.groupby("partition").agg(files=("recording", "size"), processed=("status", lambda s: (s == "ok").sum()),
                                 patients=("patient", "nunique")).to_string())

U = R[~R["partition"].isin(OFFICIAL)]
if U.empty:
    print("\nNo files outside train/dev/eval. Nothing to clean.")
else:
    def top(p):
        try:
            parts = Path(p).relative_to(root).parts
        except ValueError:
            parts = Path(p).parts
        return "/".join(parts[:2]) if len(parts) > 2 else parts[0]
    print(f"\n== {len(U)} files outside train/dev/eval; folders that hold them (relative to {root}):")
    print(U["path"].map(top).value_counts().head(15).to_string())
    pats = {p: set(R.loc[R["partition"] == p, "patient"]) for p in OFFICIAL}
    up = set(U["patient"])
    print("\n== Their patients also found in the official partitions:")
    for p in OFFICIAL:
        print(f"  {p:5s}: {len(up & pats[p])} of {len(up)}")
    print(f"  none : {len(up - set().union(*pats.values()))} of {len(up)}")
    same = set(U["recording"]) & set(R.loc[R["partition"].isin(OFFICIAL), "recording"])
    print(f"\n== Files whose name also exists in train/dev/eval: {len(same)}")
    print("   Example paths:", *U["path"].head(3).tolist(), sep="\n     ")

if a.windows:
    W = pd.read_csv(a.windows, dtype={"fold": str, "patient": str, "recording": str})
    names = R.groupby("recording")["partition"].nunique()
    if (names > 1).any():
        raise SystemExit(f"{int((names > 1).sum())} file names occur in more than one partition, so windows cannot be "
                         "traced to a folder by name. Delete the extra folder, run preprocess.py again, then "
                         "run_experiment.py and evaluate.py.")
    part = R.drop_duplicates("recording").set_index("recording")["partition"]
    W["_partition"] = W["recording"].map(part).fillna("not in recordings.csv")
    print(f"\n== Windows in {a.windows} by role and source folder")
    print(pd.crosstab(W["role"], W["_partition"], margins=True).to_string())
    keep = W["role"].map(EXPECTED) == W["_partition"]
    print(f"\n{(~keep).sum()} of {len(W)} windows come from outside the expected folder "
          f"(validation = dev, test = eval).")
    if a.out:
        C = W[keep].drop(columns="_partition")
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        C.to_csv(a.out, index=False)
        print(f"Kept {len(C)} windows: " + ", ".join(f"{r} {n}" for r, n in C["role"].value_counts().items())
              + f"\n-> {a.out}\nNext: python scripts/evaluate.py run --csv {a.out} --out {Path(a.out).parent / 'eval'}")
