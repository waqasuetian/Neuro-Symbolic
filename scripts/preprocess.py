#!/usr/bin/env python3
"""Step 1. Preprocess a corpus into a window index and a cache of network inputs.

    python scripts/preprocess.py --config configs/tusz.yaml --n-jobs 4
    python scripts/preprocess.py --config configs/siena.yaml --n-jobs 4
"""
import argparse

import _bootstrap  # noqa: F401
from seizure_hybrid.config import load_config
from seizure_hybrid.dataset import preprocess

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--config", required=True)
ap.add_argument("--n-jobs", type=int, default=1)
ap.add_argument("--limit", type=int, default=None, help="only the first N recordings per partition (testing)")
ap.add_argument("--overwrite", action="store_true", help="rebuild cached arrays")
a = ap.parse_args()
preprocess(load_config(a.config), n_jobs=a.n_jobs, limit=a.limit, overwrite=a.overwrite)
