#!/usr/bin/env python3
"""Undo copies of dev/eval recordings placed inside train/ (and of eval recordings inside dev/),
without deleting anything.

    python scripts/clean_tusz_copies.py --config configs/tusz.yaml            # report only
    python scripts/clean_tusz_copies.py --config configs/tusz.yaml --apply    # move the copies out
    python scripts/clean_tusz_copies.py --undo <log.csv>                      # put them back

A recording in train/ whose file name also exists in dev/ or eval/, and a recording in dev/ whose
file name also exists in eval/, is moved together with its annotation files (same name, any
extension) to a folder next to the data root (<root>_removed_from_train/), keeping its relative
path. A log of every move is written there so the change can be undone. eval/ is never touched.
"""
import argparse
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

PARTS = ("train", "dev", "eval")


def scan(root: Path) -> pd.DataFrame:
    rows = []
    for p in PARTS:
        d = root / p
        if not d.is_dir():
            raise SystemExit(f"{d} not found: 'root' must be the folder that directly contains train, dev and eval")
        for f in d.rglob("*.edf"):
            rows.append({"partition": p, "recording": f.stem, "patient": f.stem.split("_")[0], "path": f})
    return pd.DataFrame(rows)


def report(df: pd.DataFrame, title: str):
    print(f"\n== {title}")
    for p in PARTS:
        g = df[df.partition == p]
        print(f"  {p:5s}: {g.patient.nunique():4d} patients, {len(g):5d} EDF files")
    names = {p: set(df.loc[df.partition == p, "recording"]) for p in PARTS}
    pats = {p: set(df.loc[df.partition == p, "patient"]) for p in PARTS}
    for a, b in (("train", "dev"), ("train", "eval"), ("dev", "eval")):
        print(f"  shared {a}-{b}: {len(names[a] & names[b]):5d} file names, {len(pats[a] & pats[b]):4d} patients")
    return names, pats


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", help="the TUSZ config (only 'root' is read)")
ap.add_argument("--apply", action="store_true", help="move the copies (default: report only)")
ap.add_argument("--undo", help="move files back, using the log written by --apply")
a = ap.parse_args()

if a.undo:
    log = pd.read_csv(a.undo)
    for _, r in log.iterrows():
        src, dst = Path(r["moved_to"]), Path(r["original"])
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
    print(f"Moved {len(log)} files back.")
    raise SystemExit

if not a.config:
    ap.error("--config is required")
root = Path(yaml.safe_load(open(a.config, encoding="utf-8"))["root"])
df = scan(root)
names, pats = report(df, f"Now, under {root}")

dup_train = df[(df.partition == "train") & df.recording.isin(names["dev"] | names["eval"])]
dup_dev = df[(df.partition == "dev") & df.recording.isin(names["eval"])]
dup = pd.concat([dup_train, dup_dev])
keep = df.drop(dup.index)
print(f"\n{len(dup_train)} files in train/ are copies of dev/eval recordings.")
if len(dup_dev):
    print(f"{len(dup_dev)} files in dev/ are copies of eval recordings (eval/ is kept as it is).")
report(keep, "After moving the copies out")
left = set(keep.loc[keep.partition == "train", "patient"]) & (pats["dev"] | pats["eval"])
if left:
    print(f"\nNOTE: {len(left)} patients would still have other recordings in train/ as well as in dev/eval "
          f"(e.g. {', '.join(sorted(left)[:5])}). The split will drop them from dev/eval (drop_overlap: true); "
          "if the official folders are available, using them is better.")
print("\nFor reference, official TUSZ v2.0.3 eval has 43 patients and 865 EDF files, and no patient is shared "
      "between partitions.")

if not a.apply:
    print("\nReport only. Add --apply to move the copies (they are moved, not deleted, and can be put back).")
    raise SystemExit

dest = root.parent / f"{root.name}_removed_from_train"
moves = []
for _, r in dup.iterrows():
    f = Path(r["path"])
    for g in f.parent.glob(f.stem + ".*"):          # the EDF and its .csv / .csv_bi annotations
        target = dest / g.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(g), str(target))
        moves.append({"original": str(g), "moved_to": str(target)})
dest.mkdir(parents=True, exist_ok=True)
log = dest / f"moves_{datetime.now():%Y%m%d_%H%M%S}.csv"
pd.DataFrame(moves).to_csv(log, index=False)
print(f"\nMoved {len(moves)} files ({len(dup)} recordings) to {dest}\nUndo with: python scripts/clean_tusz_copies.py --undo \"{log}\"")
report(scan(root), "Check after moving")
