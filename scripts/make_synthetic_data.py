#!/usr/bin/env python3
"""Build small SIMULATED corpora in TUSZ and BIDS layout, to test the pipeline end to end.

The files deliberately mimic the awkward parts of the real corpora:
  * TUSZ-like: train/dev/eval partitions, `<patient>_sNNN_tNNN.edf` names, `.csv_bi`
    annotations with comment lines, channel names such as 'EEG FP1-REF' / 'EEG FP1-LE',
    extra non-EEG channels, shuffled channel order, sampling rates of 250, 256 and 400 Hz
  * Siena-like BIDS: `sub-XX/ses-01/eeg/..._eeg.edf` with `_events.tsv`, new 10-20 names
    (T7/T8/P7/P8), several seizure types (sz_foc_ia, sz_foc_a, sz_foc_f2b), 512 Hz

Seizures are evolving rhythmic spike-and-wave discharges (6 -> 3 Hz, rising amplitude) in a
focal group of channels. Nothing here is real EEG; it only exercises the code.

    python scripts/make_synthetic_data.py --out synthetic
"""
import argparse
from pathlib import Path

import mne
import numpy as np
import pandas as pd

STD = ["FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "T3", "C3", "CZ", "C4", "T4", "T5", "P3", "PZ", "P4", "T6", "O1", "O2"]
NEW = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def background(n, fs, rng, n_ch=19):
    white = rng.normal(size=(n_ch, n))
    spec = np.fft.rfft(white, axis=1)
    f = np.fft.rfftfreq(n, 1 / fs)
    spec /= np.maximum(f, 0.5) ** 0.9
    x = np.fft.irfft(spec, n=n, axis=1)
    x = x / x.std(axis=1, keepdims=True) * rng.uniform(15, 30)
    t = np.arange(n) / fs
    for c in (STD.index("O1"), STD.index("O2"), STD.index("P3"), STD.index("P4")):
        x[c] += 12 * np.sin(2 * np.pi * rng.uniform(9, 11) * t + rng.uniform(0, 6))
    for _ in range(int(n / fs / 30)):  # blink artefacts every ~30 s
        s = rng.integers(0, n - fs)
        w = np.hanning(int(0.4 * fs)) * rng.uniform(80, 150)
        for c in (0, 1):
            x[c, s:s + len(w)] += w
    return x


def add_seizure(x, fs, onset, dur, rng):
    n = int(dur * fs)
    s0 = int(onset * fs)
    f_inst = np.linspace(6.0, 3.0, n)
    phase = 2 * np.pi * np.cumsum(f_inst) / fs
    amp = np.linspace(40, 160, n)
    spike = np.where(np.cos(phase) > 0.85, (np.cos(phase) - 0.85) / 0.15, 0) ** 3
    wave = spike * 2.0 - 0.6 * np.sin(phase - 1.0)
    focus = rng.choice(19, size=rng.integers(6, 11), replace=False)
    for c in focus:
        lag = int(rng.uniform(0, 0.05) * fs)
        seg = amp * np.roll(wave, lag) * rng.uniform(0.7, 1.0)
        x[c, s0:s0 + n] += seg[: x.shape[1] - s0]
    return x


def write_edf(path, data_uv, ch_names, fs):
    info = mne.create_info(ch_names, fs, ch_types="eeg")
    raw = mne.io.RawArray(data_uv * 1e-6, info, verbose="error")
    path.parent.mkdir(parents=True, exist_ok=True)
    mne.export.export_raw(str(path), raw, fmt="edf", overwrite=True, verbose="error")


def seizures_for(minutes, rng, n_max=2):
    out, n = [], rng.integers(0, n_max + 1)
    for k in range(n):
        dur = rng.uniform(30, 80)
        onset = rng.uniform(60 + k * minutes * 60 / max(n, 1), (k + 1) * minutes * 60 / max(n, 1) - dur - 10)
        out.append((float(onset), float(dur)))
    return out


def make_tusz(root, rng, minutes):
    plan = {"train": 6, "dev": 3, "eval": 3}
    pid = 0
    for part, n_pat in plan.items():
        for _ in range(n_pat):
            pat = f"aaaaa{pid:03d}"
            pid += 1
            for r in range(2):
                fs = int(rng.choice([250, 256, 400]))
                mont, suffix = (("01_tcp_ar", "REF") if rng.random() < 0.6 else ("02_tcp_le", "LE"))
                n = int(minutes * 60 * fs)
                x = background(n, fs, rng)
                sz = seizures_for(minutes, rng) if (r == 0 or rng.random() < 0.5) else []
                if part != "train" and r == 0 and not sz:
                    sz = [(120.0, 50.0)]
                for on, d in sz:
                    x = add_seizure(x, fs, on, d, rng)
                names = [f"EEG {c}-{suffix}" for c in STD]
                extra = rng.normal(0, 5, size=(2, n))
                order = rng.permutation(21)
                data = np.vstack([x, extra])[order]
                chs = (names + [f"EEG A1-{suffix}", "EKG1-REF"])
                chs = [chs[i] for i in order]
                stem = f"{pat}_s001_t{r:03d}"
                d = root / part / pat / "s001_2020" / mont
                write_edf(d / f"{stem}.edf", data, chs, fs)
                dur_s = n / fs
                lines = ["# version = csv_v1.0.0", f"# bname = {stem}", f"# duration = {dur_s:.4f} secs",
                         "#", "channel,start_time,stop_time,label,confidence"]
                t = 0.0
                for on, dd in sorted(sz):
                    lines.append(f"TERM,{t:.4f},{on:.4f},bckg,1.0000")
                    lines.append(f"TERM,{on:.4f},{on + dd:.4f},{rng.choice(['seiz'])},1.0000")
                    t = on + dd
                lines.append(f"TERM,{t:.4f},{dur_s:.4f},bckg,1.0000")
                (d / f"{stem}.csv_bi").write_text("\n".join(lines) + "\n")


def make_bids(root, rng, minutes, n_pat=6):
    for p in range(n_pat):
        sub = f"sub-{p:02d}"
        fs = 512
        n = int(minutes * 60 * fs)
        x = background(n, fs, rng)
        sz = seizures_for(minutes, rng) or [(150.0, 45.0)]
        for on, d in sz:
            x = add_seizure(x, fs, on, d, rng)
        chs = [NEW.get(c, c).capitalize() if c not in ("FP1", "FP2") else c.capitalize() for c in STD]
        stem = f"{sub}_ses-01_task-szMonitoring_run-00"
        d = root / sub / "ses-01" / "eeg"
        write_edf(d / f"{stem}_eeg.edf", x, chs, fs)
        rows = [{"onset": on, "duration": dd, "eventType": rng.choice(["sz_foc_ia", "sz_foc_a", "sz_foc_f2b"]),
                 "confidence": "n/a", "channels": "n/a", "dateTime": "n/a", "recordingDuration": n / fs}
                for on, dd in sz]
        pd.DataFrame(rows).to_csv(d / f"{stem}_events.tsv", sep="\t", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="synthetic")
    ap.add_argument("--minutes", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    make_tusz(out / "tusz" / "edf", rng, a.minutes)
    make_bids(out / "siena_bids", rng, a.minutes)
    print(f"SIMULATED corpora written to {out}/tusz/edf and {out}/siena_bids")
