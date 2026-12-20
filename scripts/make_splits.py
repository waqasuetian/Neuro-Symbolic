#!/usr/bin/env python3
"""Step 2. Write patient-independent folds to splits/<name>.json (commit this file).

    python scripts/make_splits.py --config configs/tusz.yaml               # official train/dev/eval
    python scripts/make_splits.py --config configs/siena.yaml              # leave-one-patient-out
    python scripts/make_splits.py --config configs/cross_tusz_to_siena.yaml
"""
import argparse
import json

import _bootstrap  # noqa: F401
from _bootstrap import ROOT
from seizure_hybrid.config import load_config, save_json
from seizure_hybrid.dataset import load_index
from seizure_hybrid.splits import cross_split, lopo_split, official_split

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", required=True)
ap.add_argument("--out-dir", default=str(ROOT / "splits"))
a = ap.parse_args()
cfg = load_config(a.config)
st = cfg["split"]
if st["type"] == "official":
    folds, report = official_split(load_index(cfg), st.get("drop_overlap", True))
elif st["type"] == "lopo":
    folds, report = lopo_split(load_index(cfg), int(st.get("n_val_patients", 2)))
elif st["type"] == "cross":
    src, tgt = cfg["source_config"], cfg["target_config"]
    folds, report = cross_split(load_index(src), load_index(tgt), src["split"].get("drop_overlap", True))
else:
    raise SystemExit(f"unknown split type {st['type']}")
out = f"{a.out_dir}/{cfg['name']}.json"
save_json({"name": cfg["name"], "type": st["type"], "report": report, "folds": folds}, out)
print(json.dumps(report, indent=2))
print(f"{len(folds)} fold(s) -> {out}")
