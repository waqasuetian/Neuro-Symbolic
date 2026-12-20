#!/usr/bin/env python3
"""Step 3. Train and predict every fold, then collect results/<name>/windows_all.csv.gz.

    python scripts/run_experiment.py --config configs/siena.yaml              # all 14 folds
    python scripts/run_experiment.py --config configs/siena.yaml --folds 0,1  # some folds
    python scripts/run_experiment.py --config configs/tusz.yaml --set network.imbalance=focal --tag focal
    python scripts/run_experiment.py --config configs/siena.yaml --model nesy --tag nesy \
        --set 'nesy.variants=[full,no_concept_loss,dense_head,frozen_logic,no_evolution,distill]'

Completed folds are skipped, so an interrupted run can be resumed.
"""
import argparse
import json
from pathlib import Path

import yaml

import _bootstrap  # noqa: F401
from _bootstrap import ROOT
from seizure_hybrid.config import load_config, save_json
from seizure_hybrid.dataset import load_index
from seizure_hybrid.experiment import collect, run_fold, run_fold_nesy


def parse_set(items):
    out = {}
    for it in items or []:
        key, val = it.split("=", 1)
        d = out
        *path, last = key.split(".")
        for p in path:
            d = d.setdefault(p, {})
        d[last] = yaml.safe_load(val)
    return out


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", required=True)
ap.add_argument("--folds", default="all")
ap.add_argument("--set", action="append", help="override a config value, e.g. network.epochs=20")
ap.add_argument("--model", choices=["hybrid", "nesy"], default="hybrid",
                help="hybrid: CNN-LSTM-PCA-SVM + rules (baselines); nesy: neural predicates + clinical logic")
ap.add_argument("--tag", default="", help="suffix for the results folder (e.g. the imbalance strategy)")
ap.add_argument("--results-dir", default=str(ROOT / "results"))
ap.add_argument("--splits-dir", default=str(ROOT / "splits"))
ap.add_argument("--reuse-from", default=None,
                help="cross-dataset only: a finished source fold (e.g. results/TUSZ/fold_official) to reuse "
                     "instead of training again on the same patients")
a = ap.parse_args()

cfg = load_config(a.config, parse_set(a.set))
split = json.load(open(f"{a.splits_dir}/{cfg['name']}.json"))
if cfg["split"]["type"] == "cross":
    src_cfg, tgt_cfg = cfg["source_config"], cfg["target_config"]
    model_cfg = load_config(src_cfg["_config_path"], parse_set(a.set))
    src, tgt = load_index(src_cfg), load_index(tgt_cfg)
else:
    model_cfg = cfg
    src = tgt = load_index(cfg)

run_dir = Path(a.results_dir) / (cfg["name"] + (f"_{a.tag}" if a.tag else ""))
save_json({"config": cfg, "model": a.model, "overrides": a.set or []}, run_dir / "run_config.json")
names = list(split["folds"]) if a.folds == "all" else a.folds.split(",")
for name in names:
    fold_dir = run_dir / f"fold_{name}"
    if (fold_dir / "windows.csv.gz").exists():
        print(f"fold {name}: done, skipping")
        continue
    print(f"=== fold {name} ===")
    runner = run_fold_nesy if a.model == "nesy" else run_fold
    runner(model_cfg, name, split["folds"][name], src, tgt, fold_dir, cfg["name"],
           reuse_dir=Path(a.reuse_from) if a.reuse_from else None)
collect(run_dir)
