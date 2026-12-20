"""Clinically inspired rule engine (one engine, used for every table).

Fixes legacy audit items 7-9. All features are computed on microvolt signals after the
common preprocessing (named channels, average reference, notch, band-pass, 256 Hz), on
exactly the same non-overlapping 4-s windows the network sees. RULES.md gives the
definitions in equation form for the manuscript.

Four continuous features per window (higher = more seizure-like):
  morph_raw   repetitive epileptiform discharges: the largest number of spikes/sharp
              waves (full width at half prominence 10-100 ms, i.e. total duration about
              20-200 ms; prominence above max(40 uV, 4 x robust SD)) in any one channel
  rhythm_raw  rhythmicity: share of baseline-normalised 1-20 Hz power within +/-1 Hz of
              the spectral peak, averaged over the 3 most activated channels
  evol_raw    evolution: line length of the window divided by the median line length of
              the 3 preceding windows
  sync_raw    synchrony: the largest number of channels whose envelope first exceeds
              3 x its median within any 0.2-s span of the window

Each feature becomes a binary rule with a threshold tuned on training patients (maximum
Youden J) or taken from the defaults; the rule score is the weighted sum of the flags
(weights 0.35 / 0.25 / 0.25 / 0.15, paper Eq. 28).
"""
from __future__ import annotations

import mne
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, hilbert, welch

RULES = {"morphology": "morph_raw", "rhythmicity": "rhythm_raw",
         "evolution": "evol_raw", "synchrony": "sync_raw"}
EXTRA = ["n_discharge_channels", "f_dom", "freq_shift", "line_length"]
EPS = 1e-12


def _discharges(x: np.ndarray, fs: float, L: int, n_win: int, p: dict) -> np.ndarray:
    C = x.shape[0]
    counts = np.zeros((C, n_win))
    med = np.median(x, axis=1, keepdims=True)
    rsd = 1.4826 * np.median(np.abs(x - med), axis=1)
    thr = np.maximum(p["discharge_min_uv"], p["discharge_k_mad"] * rsd)
    lo, hi = (np.array(p["discharge_fwhm_ms"]) * fs / 1000.0)
    refractory = int(0.1 * fs)
    for c in range(C):
        pk = []
        for sign in (1.0, -1.0):
            idx, _ = find_peaks(sign * x[c], prominence=thr[c], width=(lo, hi), rel_height=0.5)
            pk.append(idx)
        idx = np.sort(np.concatenate(pk))
        if idx.size:
            keep = np.concatenate([[True], np.diff(idx) > refractory])  # one count per biphasic event
            w = idx[keep] // L
            w = w[w < n_win]
            np.add.at(counts[c], w, 1)
    return counts


def rule_features(x_uV: np.ndarray, fs: float, window_s: float, p: dict) -> pd.DataFrame:
    """Per-window rule features for one recording. x_uV: (channels, samples)."""
    C, N = x_uV.shape
    L = int(round(fs * window_s))
    n_win = N // L
    cols = list(RULES.values()) + EXTRA
    if n_win == 0:
        return pd.DataFrame(columns=cols)
    x = x_uV[:, : n_win * L].astype(np.float64)
    xw = x.reshape(C, n_win, L)

    # morphology
    counts = _discharges(x, fs, L, n_win, p)
    morph_raw = counts.max(axis=0)
    n_dis = (counts > 0).sum(axis=0)

    # rhythmicity on the spectrum normalised by the channel's own median spectrum
    f, P = welch(xw, fs=fs, nperseg=min(L, int(2 * fs)), axis=-1)
    lo, hi = p["rhythm_band_hz"]
    band = (f >= lo) & (f <= hi)
    fb = f[band]
    Pn = P[..., band] / (np.median(P[..., band], axis=1, keepdims=True) + EPS)
    ip = Pn.argmax(axis=-1)
    fpk = fb[ip]
    near = np.abs(fb[None, None, :] - fpk[..., None]) <= p["rhythm_halfwidth_hz"]
    conc = (Pn * near).sum(-1) / (Pn.sum(-1) + EPS)
    k = min(int(p["rhythm_top_channels"]), C)
    top = np.argsort(-Pn.mean(-1), axis=0)[:k]
    rhythm_raw = np.take_along_axis(conc, top, axis=0).mean(axis=0)
    f_raw = fb[P[..., band].argmax(axis=-1)]  # dominant frequency of the raw spectrum
    f_dom = np.median(np.take_along_axis(f_raw, top, axis=0), axis=0)

    # evolution
    ll = np.abs(np.diff(xw, axis=-1)).sum(-1).mean(axis=0)
    h = int(p["evolution_history"])
    ref = pd.Series(ll).shift(1).rolling(h, min_periods=1).median().to_numpy(copy=True)
    ref[np.isnan(ref)] = ll[np.isnan(ref)]
    evol_raw = ll / (ref + EPS)
    fref = pd.Series(f_dom).shift(1).rolling(h, min_periods=1).median().to_numpy()
    freq_shift = np.where(np.isnan(fref), 0.0, fref - f_dom)

    # synchrony
    sb_lo, sb_hi = p["sync_band_hz"]
    xb = mne.filter.filter_data(x, fs, sb_lo, min(sb_hi, fs / 2 - 1), verbose="error")
    env = np.abs(hilbert(xb, axis=1))
    base = np.median(env, axis=1)
    above = env.reshape(C, n_win, L) > (p["sync_k"] * base)[:, None, None]
    first = above.argmax(-1).astype(float)
    first[~above.any(-1)] = np.inf
    S = np.sort(first, axis=0)
    span = p["sync_span_s"] * fs
    best = np.zeros(n_win)
    for i in range(C):
        si = S[i]
        with np.errstate(invalid="ignore"):   # inf - inf where neither channel has an onset; discarded below
            cnt = ((S >= si) & (S - si <= span)).sum(axis=0)
        best = np.maximum(best, np.where(np.isfinite(si), cnt, 0))

    return pd.DataFrame({"morph_raw": morph_raw, "rhythm_raw": rhythm_raw, "evol_raw": evol_raw,
                         "sync_raw": best, "n_discharge_channels": n_dis, "f_dom": f_dom,
                         "freq_shift": freq_shift, "line_length": ll})


def rule_flags(df: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    return pd.DataFrame({r: (df[c].to_numpy() >= thresholds[r]).astype(int) for r, c in RULES.items()},
                        index=df.index)


def rule_score(flags: pd.DataFrame, weights: dict) -> np.ndarray:
    return sum(weights[r] * flags[r].to_numpy() for r in RULES)


def tune_thresholds(df: pd.DataFrame, y: np.ndarray, defaults: dict) -> tuple[dict, pd.DataFrame]:
    """Per rule, the threshold with maximum Youden J on TRAINING windows."""
    y = np.asarray(y).astype(bool)
    out, rows = {}, []
    for r, c in RULES.items():
        v = df[c].to_numpy(dtype=float)
        cand = np.unique(np.quantile(v, np.linspace(0.50, 0.995, 100)))
        best_t, best_j = defaults[r], -1.0
        for t in cand:
            pred = v >= t
            sens = pred[y].mean() if y.any() else 0.0
            spec = (~pred[~y]).mean() if (~y).any() else 0.0
            j = sens + spec - 1
            if j > best_j:
                best_t, best_j = float(t), float(j)
        if best_j <= 0:
            best_t = defaults[r]
        out[r] = best_t
        pred = v >= out[r]
        rows.append({"rule": r, "threshold": out[r], "youden_J": best_j,
                     "firing_rate_seizure": float(pred[y].mean()) if y.any() else np.nan,
                     "firing_rate_background": float(pred[~y].mean())})
    return out, pd.DataFrame(rows)
