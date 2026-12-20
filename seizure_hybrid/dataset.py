"""Preprocess a corpus once: a window index (labels + rule features) and a cache of network inputs.

Output in cfg['cache_dir']:
  index.csv.gz          one row per 4-s window: dataset, partition, patient, recording,
                        win_idx, t_start, t_end, y, overlap_frac and the raw rule features
  arrays/<rec>.npy      network input per recording, shape (n_windows, 1024, 19), z-scored
  recordings.csv        one row per EDF: status (ok / skipped + reason), sampling rate,
                        duration, number of seizures
  dataset_summary.csv   patients, recordings, hours, seizures, seizure windows and
                        prevalence per partition (manuscript Table 2; reviewer 3, comment 7)
"""
from __future__ import annotations

import re
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .annotations import read_seizures
from .config import environment_record, save_json
from .io_edf import MissingChannels, load_recording, zscore_channels
from .rules import rule_features

PARTITIONS = ("train", "dev", "eval")


def discover(cfg: dict) -> pd.DataFrame:
    root = Path(cfg["root"])
    if not root.exists():
        raise FileNotFoundError(f"Data root not found: {root} (edit 'root' in {cfg['_config_path']})")
    rows = []
    if cfg["format"] == "tusz":
        outside = []
        for f in sorted(root.rglob("*.edf")):
            parts = f.relative_to(root).parts
            part = next((p for p in parts[:-1] if p.lower() in PARTITIONS), None)
            if part is None:
                outside.append(f)   # never used: only train/dev/eval define TUSZ
                continue
            rows.append({"path": str(f), "recording": f.stem, "patient": f.stem.split("_")[0],
                         "partition": part.lower()})
        if outside:
            tops = pd.Series([f.relative_to(root).parts[0] for f in outside]).value_counts()
            print(f"NOTE: skipping {len(outside)} EDF files outside train/dev/eval under {root} "
                  f"(top folders: {', '.join(f'{k} ({v})' for k, v in tops.head(5).items())})")
    elif cfg["format"] == "bids":
        for f in sorted(root.rglob("*_eeg.edf")):
            m = re.search(r"(sub-[A-Za-z0-9]+)", f.name)
            rows.append({"path": str(f), "recording": f.name[: -len("_eeg.edf")],
                         "patient": m.group(1) if m else f.parent.name, "partition": "all"})
    else:
        raise ValueError(f"unknown format {cfg['format']}")
    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"No EDF files found under {root}")
    dup = df[df["recording"].duplicated(keep=False)].sort_values(["recording", "path"])
    if not dup.empty:
        out = Path(cfg["cache_dir"])
        out.mkdir(parents=True, exist_ok=True)
        dup.to_csv(out / "duplicate_recordings.csv", index=False)
        ex = dup.groupby("recording")["path"].apply(list).head(3)
        lines = "\n".join(f"  {rec}:\n    " + "\n    ".join(paths) for rec, paths in ex.items())
        raise ValueError(
            f"{dup['recording'].nunique()} recording names occur more than once under {root}, so the data "
            f"folder holds two copies of some files (for example two TUSZ versions, or a copy inside "
            f"train/dev/eval). Examples:\n{lines}\nFull list: {out / 'duplicate_recordings.csv'}. Point 'root' "
            f"at one copy only (the folder that directly contains train, dev and eval), or move the extra copy out.")
    return df


def window_labels(n_win: int, win_s: float, seizures: list[tuple[float, float]]):
    t0 = np.arange(n_win) * win_s
    t1 = t0 + win_s
    ov = np.zeros(n_win)
    for s, e in seizures:
        ov += np.clip(np.minimum(t1, e) - np.maximum(t0, s), 0, None)
    ov = np.minimum(ov, win_s)
    return t0, t1, (ov > 0).astype(int), ov / win_s


def window_types(t0, t1, typed) -> np.ndarray:
    """Seizure type with the largest overlap in each window ('' for background)."""
    out = np.array([""] * len(t0), dtype=object)
    best = np.zeros(len(t0))
    for s, e, lab in typed:
        ov = np.clip(np.minimum(t1, e) - np.maximum(t0, s), 0, None)
        upd = ov > best
        out[upd], best[upd] = lab, ov[upd]
    return out


def preprocess_one(rec: dict, cfg: dict, overwrite: bool = False):
    pp, rc = cfg["preprocessing"], cfg["rules"]
    status = {k: rec[k] for k in ("recording", "patient", "partition", "path")}
    try:
        seizures, ann_file, typed = read_seizures(rec["path"], cfg["format"])
        x, fs, fs_in = load_recording(rec["path"], pp, cfg["notch_hz"])
        L = int(round(fs * pp["window_s"]))
        n_win = x.shape[1] // L
        status.update(fs_in=fs_in, duration_s=x.shape[1] / fs, n_windows=n_win,
                      n_seizures=len(seizures), annotation=ann_file)
        if n_win == 0:
            status["status"] = "skipped: shorter than one window"
            return None, status
        t0, t1, y, frac = window_labels(n_win, pp["window_s"], seizures)
        feats = rule_features(x, fs, pp["window_s"], rc)
        arr_path = Path(cfg["cache_dir"]) / "arrays" / f"{rec['recording']}.npy"
        if overwrite or not arr_path.exists():
            z = zscore_channels(x, pp["zscore_clip"])[:, : n_win * L]
            z = z.reshape(z.shape[0], n_win, L).transpose(1, 2, 0)  # (n_win, time, channels)
            arr_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(arr_path, z.astype(pp["cache_dtype"]))
        rows = pd.DataFrame({"dataset": cfg["name"], "partition": rec["partition"], "patient": rec["patient"],
                             "recording": rec["recording"], "win_idx": np.arange(n_win),
                             "t_start": t0, "t_end": t1, "y": y, "overlap_frac": frac,
                             "seizure_type": window_types(t0, t1, typed)})
        rows = pd.concat([rows, feats.reset_index(drop=True)], axis=1)
        status["status"] = "ok"
        status["n_seizure_windows"] = int(y.sum())
        return rows, status
    except MissingChannels as e:
        status["status"] = f"skipped: {e}"
    except FileNotFoundError as e:
        status["status"] = f"skipped: {e}"
    except Exception as e:  # noqa: BLE001 - report and continue with the other files
        status["status"] = f"error: {type(e).__name__}: {e}"
        status["traceback"] = traceback.format_exc(limit=3)
    return None, status


def summarise(index: pd.DataFrame, recs: pd.DataFrame) -> pd.DataFrame:
    ok = recs[recs["status"] == "ok"]
    rows = []
    groups = list(index.groupby("partition"))
    if set(index["partition"].unique()) != {"all"}:
        # "all" = the official partitions only; files outside them are listed but never used
        official = index[index["partition"].isin(PARTITIONS)] if index["partition"].isin(PARTITIONS).any() else index
        groups.append(("all", official))
    for part, g in groups:
        if part == "all":
            r = ok[ok["partition"].isin(set(g["partition"]))]
        else:
            r = ok[ok["partition"] == part]
        label = "unknown (ignored)" if part == "unknown" else part
        rows.append({"partition": label, "patients": g["patient"].nunique(), "recordings": g["recording"].nunique(),
                     "hours": round(float(r["duration_s"].sum()) / 3600, 1),
                     "seizures": int(r["n_seizures"].sum()), "windows": len(g),
                     "seizure_windows": int(g["y"].sum()),
                     "prevalence_%": round(100 * float(g["y"].mean()), 2),
                     "patients_with_seizures": int(g.groupby("patient")["y"].max().sum())})
    return pd.DataFrame(rows)


def preprocess(cfg: dict, n_jobs: int = 1, limit: int | None = None, overwrite: bool = False) -> pd.DataFrame:
    cache = Path(cfg["cache_dir"])
    cache.mkdir(parents=True, exist_ok=True)
    recs = discover(cfg)
    if limit:
        recs = recs.groupby("partition", group_keys=False).head(limit)
    out = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(preprocess_one)(r, cfg, overwrite) for r in recs.to_dict("records"))
    rows = [o[0] for o in out if o[0] is not None]
    status = pd.DataFrame([o[1] for o in out])
    status.to_csv(cache / "recordings.csv", index=False)
    if not rows:
        raise RuntimeError(f"No recording could be processed; see {cache / 'recordings.csv'}")
    index = pd.concat(rows, ignore_index=True)
    index.to_csv(cache / "index.csv.gz", index=False)
    summary = summarise(index, status)
    summary.to_csv(cache / "dataset_summary.csv", index=False)
    save_json({"config": cfg, "environment": environment_record()}, cache / "preprocess_record.json")
    n_skip = int((status["status"] != "ok").sum())
    print(summary.to_string(index=False))
    print(f"{len(status) - n_skip} recordings processed, {n_skip} skipped (reasons in recordings.csv)")
    if cfg["format"] == "tusz" and (index["partition"] == "unknown").any():
        print("WARNING: some EDF files are outside the train/dev/eval folders (partition 'unknown'). They are "
              "ignored in every experiment; if they are copies of dev/eval (an old merged 'test' folder), "
              "you can delete them from the data root.")
    return index


def load_index(cfg: dict) -> pd.DataFrame:
    f = Path(cfg["cache_dir"]) / "index.csv.gz"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: run scripts/preprocess.py --config {cfg['_config_path']} first")
    df = pd.read_csv(f, dtype={"patient": str, "recording": str, "partition": str})
    if cfg["format"] == "tusz":
        # Only the official train/dev/eval folders define TUSZ. EDF files found anywhere else
        # under the root (for example an old merged "test" folder that copies dev and eval)
        # would otherwise join the fold of their patient and duplicate validation or test data.
        extra = ~df["partition"].isin(PARTITIONS)
        if extra.any():
            print(f"NOTE: ignoring {extra.sum()} windows from {df.loc[extra, 'recording'].nunique()} recordings "
                  f"outside the train/dev/eval folders of {cfg['root']} (listed as 'unknown' in recordings.csv)")
            df = df[~extra].reset_index(drop=True)
    df["cache_dir"] = cfg["cache_dir"]
    return df
