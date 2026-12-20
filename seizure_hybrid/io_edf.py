"""EDF loading with named-channel selection, common reference, filtering and resampling.

Fixes legacy audit items 9, 11 and 13: channels are selected by name (not by position),
all recordings are resampled to one rate, and the notch frequency is set per dataset.
"""
from __future__ import annotations

import re
from fractions import Fraction

import mne
import numpy as np
from scipy.signal import resample_poly

# Older (T3/T4/T5/T6) and newer (T7/T8/P7/P8) 10-20 names map to one standard set.
ALIASES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}


class MissingChannels(RuntimeError):
    pass


def normalise_channel_name(name: str) -> str:
    """'EEG FP1-REF', 'EEG Fp1-LE', 'Fp1-Avg', 'EEG T7' -> 'FP1', 'FP1', 'FP1', 'T3'."""
    s = name.upper().strip()
    s = re.sub(r"^EEG[\s_:]*", "", s)
    s = re.split(r"[-–\s]", s)[0]
    return ALIASES.get(s, s)


def channel_map(ch_names: list[str], wanted: list[str]) -> list[int]:
    """Index of each wanted electrode in ch_names (first match wins)."""
    norm = {}
    for i, ch in enumerate(ch_names):
        norm.setdefault(normalise_channel_name(ch), i)
    missing = [w for w in wanted if w not in norm]
    if missing:
        raise MissingChannels(f"missing electrodes: {missing}")
    return [norm[w] for w in wanted]


def load_recording(path: str, pp: dict, notch_hz: float) -> tuple[np.ndarray, float, float]:
    """Return (data_uV, fs_out, fs_in); data shaped (19, n_samples) at pp['fs'] Hz.

    Steps, in order: select the 19 named electrodes; convert to microvolts; common
    average reference; notch at the mains frequency (and its harmonic below Nyquist);
    zero-phase band-pass; polyphase resampling to the target rate.
    """
    raw = mne.io.read_raw_edf(path, preload=False, verbose="error")
    fs_in = float(raw.info["sfreq"])
    idx = channel_map(raw.ch_names, pp["channels"])
    data = raw.get_data(picks=idx) * 1e6  # MNE returns volts
    if pp.get("reference", "average") == "average":
        data = data - data.mean(axis=0, keepdims=True)
    nyq = fs_in / 2.0
    freqs = [f for f in (notch_hz, 2 * notch_hz) if f < nyq - 1]
    if freqs:
        data = mne.filter.notch_filter(data, fs_in, freqs=freqs, verbose="error")
    lo, hi = pp["bandpass_hz"]
    hi = min(hi, nyq - 1)
    data = mne.filter.filter_data(data, fs_in, lo, hi, verbose="error")
    fs_out = float(pp["fs"])
    if abs(fs_in - fs_out) > 1e-6:
        frac = Fraction(fs_out / fs_in).limit_denominator(1000)
        data = resample_poly(data, frac.numerator, frac.denominator, axis=1)
    return data.astype(np.float32), fs_out, fs_in


def zscore_channels(data: np.ndarray, clip: float) -> np.ndarray:
    """Channel-wise z-score over the whole recording (the paper's normalisation)."""
    mu = data.mean(axis=1, keepdims=True)
    sd = data.std(axis=1, keepdims=True) + 1e-6
    return np.clip((data - mu) / sd, -clip, clip)
