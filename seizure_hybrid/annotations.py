"""Seizure annotations as merged (onset, offset) intervals in seconds.

Fixes legacy audit items 4 and 6: BIDS annotations are read from `_events.tsv`, every
seizure type counts as seizure, and a missing annotation file is an error rather than
a silent "all background".
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

BACKGROUND = {"bckg", "bg", "background", "null", "none", "n/a", ""}


def merge_intervals(iv: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(float(s), float(e)) for s, e in out]


def _read_tusz_table(f: Path) -> pd.DataFrame:
    df = pd.read_csv(f, comment="#", skipinitialspace=True)
    df.columns = [c.strip().lower() for c in df.columns]
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    return df[~df["label"].isin(BACKGROUND)]


def tusz_seizures(edf_path: str | Path):
    """TUSZ v2.x: seizure extent from the term-based `.csv_bi` (fallback: union of the
    per-channel `.csv`); seizure type from the per-channel `.csv` when present.

    Any label that is not background (fnsz, gnsz, cpsz, spsz, absz, tnsz, cnsz, tcsz,
    atsz, mysz, seiz, ...) is a seizure.
    Returns (merged intervals, annotation file name, typed intervals [(start, stop, type)]).
    """
    p = Path(edf_path)
    f_bi, f_ch = p.with_suffix(".csv_bi"), p.with_suffix(".csv")
    if not f_bi.exists() and not f_ch.exists():
        raise FileNotFoundError(f"No .csv_bi or .csv annotation next to {p}")
    main = _read_tusz_table(f_bi if f_bi.exists() else f_ch)
    iv = merge_intervals(list(zip(main["start_time"].astype(float), main["stop_time"].astype(float))))
    typed = []
    if f_ch.exists():
        ch = _read_tusz_table(f_ch)
        for lab, g in ch.groupby("label"):
            typed += [(s, e, lab) for s, e in merge_intervals(list(zip(g["start_time"], g["stop_time"])))]
    else:
        typed = [(s, e, "seiz") for s, e in iv]
    return iv, (f_bi if f_bi.exists() else f_ch).name, typed


def bids_seizures(edf_path: str | Path):
    """BIDS (SzCORE convention): `<stem>_events.tsv` with onset, duration, eventType.

    Every eventType starting with 'sz' (sz, sz_foc_ia, sz_foc_a, sz_foc_f2b, sz_gen, ...)
    is a seizure.
    """
    p = Path(edf_path)
    stem = p.name[: -len("_eeg.edf")] if p.name.endswith("_eeg.edf") else p.stem
    f = p.with_name(f"{stem}_events.tsv")
    if not f.exists():
        raise FileNotFoundError(f"No events file {f.name} next to {p}")
    df = pd.read_csv(f, sep="\t")
    df.columns = [c.strip() for c in df.columns]
    col = "eventType" if "eventType" in df.columns else ("trial_type" if "trial_type" in df.columns else None)
    if col is None:
        raise ValueError(f"{f}: no eventType or trial_type column")
    et = df[col].astype(str).str.strip().str.lower()
    sz = df[et.str.startswith("sz")]
    iv = list(zip(sz["onset"].astype(float), (sz["onset"] + sz["duration"]).astype(float)))
    typed = [(s, e, t) for (s, e), t in zip(iv, et[et.str.startswith("sz")])]
    return merge_intervals(iv), f.name, typed


def read_seizures(edf_path: str | Path, fmt: str):
    if fmt == "tusz":
        return tusz_seizures(edf_path)
    if fmt == "bids":
        return bids_seizures(edf_path)
    raise ValueError(f"unknown format {fmt}")
