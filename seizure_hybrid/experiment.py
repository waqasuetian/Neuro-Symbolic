"""One fold end to end: rules tuned on training patients, network trained with early stopping
on validation patients, SVM heads fitted on training features, predictions for validation
and test patients written to windows.csv.gz in the format scripts/evaluate.py reads.
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import environment_record, save_json
from .rules import RULES, EXTRA, rule_flags, rule_score, tune_thresholds
from .splits import check_disjoint

ID_COLS = ["patient", "recording", "t_start", "t_end", "y"]


def _cap(rows: pd.DataFrame, max_n: int, seed: int) -> pd.DataFrame:
    if len(rows) <= max_n:
        return rows
    pos = rows[rows["y"] == 1]
    if len(pos) > max_n // 2:
        pos = pos.sample(max_n // 2, random_state=seed)
    neg = rows[rows["y"] == 0].sample(max_n - len(pos), random_state=seed)
    return pd.concat([pos, neg]).sort_index()


def run_fold(cfg: dict, name: str, fold: dict, src_index: pd.DataFrame, tgt_index: pd.DataFrame,
             outdir: Path, dataset_label: str, reuse_dir: Path | None = None) -> Path:
    """src_index supplies training and validation patients; tgt_index supplies test patients
    (the same index except in the cross-dataset experiment).

    reuse_dir: a finished fold trained on the same training and validation patients (e.g.
    results/TUSZ/fold_official for the cross-dataset test). Its network, SVM heads and rule
    thresholds are loaded instead of being trained again; nothing is refitted.
    """
    from .network import feature_model, predict_rows, train_network  # heavy import kept local
    from .svm_heads import fit_heads

    t0 = time.time()
    outdir.mkdir(parents=True, exist_ok=True)
    check_disjoint(fold, name)
    tr = src_index[src_index["patient"].isin(fold["train"])]
    va = src_index[src_index["patient"].isin(fold["val"])]
    te = tgt_index[tgt_index["patient"].isin(fold["test"])]
    for role, d in (("train", tr), ("val", va), ("test", te)):
        if d.empty:
            raise ValueError(f"fold {name}: no {role} windows")
    if tr["y"].sum() == 0 or va["y"].sum() == 0:
        raise ValueError(f"fold {name}: training and validation patients must contain seizures")
    seed = int(cfg["network"]["seed"])

    rc = cfg["rules"]
    if reuse_dir is not None:
        from tensorflow import keras
        rec = __import__("json").load(open(Path(reuse_dir) / "fold_record.json"))
        if sorted(rec["patients"]["train"]) != sorted(fold["train"]) or sorted(rec["patients"]["val"]) != sorted(fold["val"]):
            raise ValueError(f"{reuse_dir} was trained on different patients; cannot reuse it")
        thresholds = rec["rule_thresholds"]
        model = feature_model(keras.models.load_model(Path(reuse_dir) / "network.keras", compile=False))
        bundle = joblib.load(Path(reuse_dir) / "svm_heads.joblib")
        scaler, pca, heads, svm_report = bundle["scaler"], bundle["pca"], bundle["heads"], rec["svm"]
        F_va, p_cnn_va = predict_rows(model, va)
        F_te, p_cnn_te = predict_rows(model, te)
        return _write_outputs(cfg, name, fold, tr, va, te, F_va, p_cnn_va, F_te, p_cnn_te, scaler, pca, heads,
                              thresholds, svm_report, outdir, dataset_label, t0, reused_from=str(reuse_dir))

    # 1. rules: thresholds from training patients only
    if rc["tune"]:
        tr_r = _cap(tr, int(rc["max_tune_windows"]), seed)
        thresholds, thr_table = tune_thresholds(tr_r, tr_r["y"].to_numpy(), rc["defaults"])
    else:
        thresholds, thr_table = dict(rc["defaults"]), pd.DataFrame()
    thr_table.to_csv(outdir / "rule_thresholds.csv", index=False)

    # 2. network
    model = feature_model(train_network(tr, va, cfg["network"], outdir))

    # 3. deep features -> scaler, PCA, SVM heads (training patients only)
    tr_f = _cap(tr, int(cfg["network"]["max_feature_train_windows"]), seed)
    F_tr, _ = predict_rows(model, tr_f)
    F_va, p_cnn_va = predict_rows(model, va)
    F_te, p_cnn_te = predict_rows(model, te)
    scaler, pca, heads, svm_report = fit_heads(F_tr, tr_f["y"].to_numpy(), F_va, va["y"].to_numpy(),
                                               cfg["svm"], seed)
    joblib.dump({"scaler": scaler, "pca": pca, "heads": heads}, outdir / "svm_heads.joblib")
    return _write_outputs(cfg, name, fold, tr, va, te, F_va, p_cnn_va, F_te, p_cnn_te, scaler, pca, heads,
                          thresholds, svm_report, outdir, dataset_label, t0)


def _write_outputs(cfg, name, fold, tr, va, te, F_va, p_cnn_va, F_te, p_cnn_te, scaler, pca, heads,
                   thresholds, svm_report, outdir, dataset_label, t0, reused_from=None) -> Path:
    from .svm_heads import predict_heads

    rc = cfg["rules"]
    # 4. per-window output for validation and test patients
    parts = []
    for role, d, F, p_cnn in (("val", va, F_va, p_cnn_va), ("test", te, F_te, p_cnn_te)):
        out = d[ID_COLS].copy()
        out.insert(0, "role", role)
        out.insert(0, "fold", name)
        out.insert(0, "dataset", dataset_label)
        out["p_cnn"] = p_cnn
        for k, v in predict_heads(scaler, pca, heads, F).items():
            out[k] = v
        flags = rule_flags(d, thresholds)
        out["r_rule"] = rule_score(flags, rc["weights"])
        for r in RULES:
            out[r] = flags[r].to_numpy()
        for c in list(RULES.values()) + EXTRA:
            out[c] = d[c].to_numpy()
        parts.append(out)
    windows = pd.concat(parts, ignore_index=True)
    path = outdir / "windows.csv.gz"
    windows.to_csv(path, index=False)

    def counts(d):
        return {"patients": int(d["patient"].nunique()), "windows": int(len(d)), "seizure_windows": int(d["y"].sum())}

    save_json({"fold": name, "patients": fold, "counts": {"train": counts(tr), "val": counts(va), "test": counts(te)},
               "rule_thresholds": thresholds, "svm": svm_report, "seconds": round(time.time() - t0, 1),
               "reused_from": reused_from,
               "config": {k: cfg[k] for k in ("preprocessing", "rules", "network", "svm")},
               "environment": environment_record()}, outdir / "fold_record.json")
    return path


def collect(run_dir: Path) -> Path:
    files = sorted(run_dir.glob("fold_*/windows.csv.gz"))
    if not files:
        raise FileNotFoundError(f"no fold outputs in {run_dir}")
    df = pd.concat([pd.read_csv(f, dtype={"fold": str, "patient": str}) for f in files], ignore_index=True)
    out = run_dir / "windows_all.csv.gz"
    df.to_csv(out, index=False)
    print(f"{len(files)} folds, {len(df)} rows -> {out}")
    return out


# ---------------------------------------------------------------------------------------
# neuro-symbolic model (seizure_hybrid/nesy.py)
# ---------------------------------------------------------------------------------------
def run_fold_nesy(cfg: dict, name: str, fold: dict, src_index: pd.DataFrame, tgt_index: pd.DataFrame,
                  outdir: Path, dataset_label: str, reuse_dir: Path | None = None) -> Path:
    """Train (or reuse) every NeSy variant listed in cfg['nesy']['variants'] and write
    windows.csv.gz with p_nesy_<variant> for validation and test patients, plus the
    interpretability columns of the first of sequential / joint / full in the run."""
    from . import nesy as ns

    t0 = time.time()
    outdir.mkdir(parents=True, exist_ok=True)
    check_disjoint(fold, name)
    tr = src_index[src_index["patient"].isin(fold["train"])]
    va = src_index[src_index["patient"].isin(fold["val"])]
    te = tgt_index[tgt_index["patient"].isin(fold["test"])]
    for role, d in (("train", tr), ("val", va), ("test", te)):
        if d.empty:
            raise ValueError(f"fold {name}: no {role} windows")
    if tr["y"].sum() == 0 or va["y"].sum() == 0:
        raise ValueError(f"fold {name}: training and validation patients must contain seizures")
    seed = int(cfg["network"]["seed"])
    rc, ncfg = cfg["rules"], cfg["nesy"]
    variants = list(ncfg["variants"])

    if reuse_dir is not None:
        rec = __import__("json").load(open(Path(reuse_dir) / "fold_record.json"))
        if sorted(rec["patients"]["train"]) != sorted(fold["train"]) or sorted(rec["patients"]["val"]) != sorted(fold["val"]):
            raise ValueError(f"{reuse_dir} was trained on different patients; cannot reuse it")
        thresholds = rec["rule_thresholds"]
        variants = [v for v in variants if (Path(reuse_dir) / f"nesy_{v}.weights.h5").exists()]
    elif rc["tune"]:
        tr_r = _cap(tr, int(rc["max_tune_windows"]), seed)
        thresholds, thr_table = tune_thresholds(tr_r, tr_r["y"].to_numpy(), rc["defaults"])
        thr_table.to_csv(outdir / "rule_thresholds.csv", index=False)
    else:
        thresholds = dict(rc["defaults"])

    def aux(d):
        return {"evo": ns.evolution_inputs(d), "concepts": ns.concept_labels(d, thresholds, ncfg),
                "rule_score": rule_score(rule_flags(d, thresholds), rc["weights"]).astype(np.float32)}

    a_tr, a_va, a_te = aux(tr), aux(va), aux(te)
    outs = {role: d[ID_COLS].copy() for role, d in (("val", va), ("test", te))}
    params = {}
    explain = next((v for v in ns.EXPLAIN_ORDER if v in variants), None)   # gets the interpretability columns
    for v in variants:
        if reuse_dir is not None:
            model = ns.load_nesy(v, ncfg, reuse_dir)
        else:
            model = ns.train_nesy(v, tr, va, a_tr, a_va, cfg["network"], ncfg, outdir)
        params[v] = ns.learned_parameters(model)
        for role, d, a in (("val", va, a_va), ("test", te, a_te)):
            pred = ns.predict_nesy(model, d, a)
            outs[role][f"p_nesy_{v}"] = pred["ictal"][:, 0]
            if v == explain:
                for k, col in ns.interpretability_columns(model, pred, a).items():
                    outs[role][k] = col
    parts = []
    for role, d, a in (("val", va, a_va), ("test", te, a_te)):
        o = outs[role]
        o.insert(0, "role", role)
        o.insert(0, "fold", name)
        o.insert(0, "dataset", dataset_label)
        o["r_rule"] = a["rule_score"]
        flags = rule_flags(d, thresholds)
        for r in RULES:
            o[r] = flags[r].to_numpy()
        o["evol_raw"], o["freq_shift"] = d["evol_raw"].to_numpy(), d["freq_shift"].to_numpy()
        parts.append(o)
    windows = pd.concat(parts, ignore_index=True)
    path = outdir / "windows.csv.gz"
    windows.to_csv(path, index=False)

    def counts(d):
        return {"patients": int(d["patient"].nunique()), "windows": int(len(d)), "seizure_windows": int(d["y"].sum())}

    conc = {role: {n: float(a["concepts"][:, i].mean()) for i, n in enumerate(ns.CONCEPTS)}
            for role, a in (("train", a_tr), ("val", a_va), ("test", a_te))}
    save_json({"fold": name, "model": "nesy", "variants": variants, "explained_variant": explain, "patients": fold,
               "counts": {"train": counts(tr), "val": counts(va), "test": counts(te)},
               "rule_thresholds": thresholds, "concept_label_rates": conc, "learned_parameters": params,
               "seconds": round(time.time() - t0, 1), "reused_from": str(reuse_dir) if reuse_dir else None,
               "config": {k: cfg[k] for k in ("preprocessing", "rules", "network", "nesy")},
               "environment": environment_record()}, outdir / "fold_record.json")
    return path
