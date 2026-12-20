"""Patient-independent splits (reviewer 1 E1, reviewer 3 comment 9; legacy audit items 1-3).

Every fold is a dict {"train": [...patients], "val": [...], "test": [...]} with no patient
in more than one role. `check_disjoint` is called on every fold before anything is trained.
"""
from __future__ import annotations

import pandas as pd


def check_disjoint(fold: dict, name: str) -> None:
    roles = ("train", "val", "test")
    for i, a in enumerate(roles):
        for b in roles[i + 1:]:
            both = set(fold[a]) & set(fold[b])
            if both:
                raise AssertionError(f"fold {name}: patients in both {a} and {b}: {sorted(both)[:10]}")


def official_split(index: pd.DataFrame, drop_overlap: bool = True) -> tuple[dict, dict]:
    pats = {p: set(index.loc[index["partition"] == p, "patient"]) for p in ("train", "dev", "eval")}
    report = {f"{p}_patients": len(v) for p, v in pats.items()}
    report["train_dev_overlap"] = sorted(pats["train"] & pats["dev"])
    report["train_eval_overlap"] = sorted(pats["train"] & pats["eval"])
    report["dev_eval_overlap"] = sorted(pats["dev"] & pats["eval"])
    train, dev, ev = pats["train"], set(pats["dev"]), set(pats["eval"])
    if drop_overlap:
        dev -= train
        ev -= train | dev
    report["dropped_from_dev_eval"] = sorted((pats["dev"] - dev) | (pats["eval"] - ev))
    fold = {"train": sorted(train), "val": sorted(dev), "test": sorted(ev)}
    check_disjoint(fold, "official")
    return {"official": fold}, report


def lopo_split(index: pd.DataFrame, n_val: int = 2) -> tuple[dict, dict]:
    """Leave one patient out; the validation patients follow the test patient in sorted
    order (cyclically), skipping patients without seizures so every validation set can
    tune a threshold."""
    pats = sorted(index["patient"].unique())
    has_sz = set(index.loc[index["y"] == 1, "patient"])
    folds = {}
    for k, test_p in enumerate(pats):
        others = pats[k + 1:] + pats[:k]
        val = [p for p in others if p in has_sz][:n_val]
        train = [p for p in others if p not in val]
        fold = {"train": train, "val": val, "test": [test_p]}
        check_disjoint(fold, str(k))
        folds[str(k)] = fold
    report = {"patients": len(pats), "patients_with_seizures": len(has_sz),
              "patients_without_seizures": sorted(set(pats) - has_sz)}
    return folds, report


def cross_split(source_index: pd.DataFrame, target_index: pd.DataFrame, drop_overlap: bool = True):
    folds, report = official_split(source_index, drop_overlap)
    f = folds["official"]
    return {"cross": {"train": f["train"], "val": f["val"],
                      "test": sorted(target_index["patient"].unique())}}, report
