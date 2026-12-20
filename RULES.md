# Rule engine: definitions for the manuscript

These are the exact definitions implemented in `seizure_hybrid/rules.py`. They replace
Eqs. 22-28 of the original submission. The rules are **clinically inspired** (derived from
the TUSZ annotation guidelines and the IFCN glossary, Kane et al. 2017); they were **not
validated by clinicians** in this study.

All features use the common preprocessing: the 19 named 10-20 electrodes, common average
reference, mains notch (60 Hz TUSZ, 50 Hz Siena), 0.5-40 Hz zero-phase band-pass,
resampling to 256 Hz, and non-overlapping 4-s windows *t* (the same windows the network
sees). Signals stay in microvolts (no z-score) so amplitude thresholds have units.

## Features

**Morphology: repetitive epileptiform discharges.** In each channel *c*, peaks of either
polarity whose prominence exceeds θ_c and whose full width at half prominence lies between
10 and 100 ms (total duration about 20-200 ms, i.e. spikes and sharp waves); peaks closer
than 100 ms count once.

    θ_c = max(40 µV, 4 × 1.4826 × MAD(x_c))
    M_t = max_c  (number of discharges of channel c in window t)

**Rhythmicity: concentration of power around one frequency.** P_{c,t}(f) is the Welch
spectrum (2-s segments) of channel *c* in window *t*; it is divided by the channel's median
spectrum over the recording so that the ordinary 1/f background is flat.

    P̃_{c,t}(f) = P_{c,t}(f) / median_t' P_{c,t'}(f),     1 ≤ f ≤ 20 Hz
    f*_{c,t}   = argmax_f P̃_{c,t}(f)
    ρ_{c,t}    = Σ_{|f − f*| ≤ 1 Hz} P̃_{c,t}(f) / Σ_f P̃_{c,t}(f)
    Ρ_t        = mean of ρ_{c,t} over the 3 channels with the highest mean P̃_{c,t}

**Evolution: build-up relative to the preceding windows.**

    LL_t = (1/C) Σ_c Σ_n |x_c[n+1] − x_c[n]|            (line length)
    E_t  = LL_t / median(LL_{t−3}, LL_{t−2}, LL_{t−1})

(The change in dominant frequency is stored as the extra feature `freq_shift` but is not
part of the rule.)

**Synchrony: near-simultaneous onset across channels.** env_c is the Hilbert envelope of
channel *c* band-passed to 1-20 Hz; o_{c,t} is the first sample of window *t* at which
env_c exceeds 3 × median(env_c).

    S_t = max_i |{ c : 0 ≤ o_{c,t} − o_{i,t} ≤ 0.2 s }|

## Rules and rule score

    R_M = 1[M_t ≥ τ_M]   R_R = 1[Ρ_t ≥ τ_R]   R_E = 1[E_t ≥ τ_E]   R_S = 1[S_t ≥ τ_S]
    r_t = 0.35 R_M + 0.25 R_R + 0.25 R_E + 0.15 R_S

Thresholds τ are chosen **on training patients only**, per fold, as the value between the
50th and 99.5th percentile of the feature that maximises Youden's J. If no value gives
J > 0 the default is kept (τ_M = 2 discharges, τ_R = 0.30, τ_E = 1.5, τ_S = 3 channels).
Each fold writes the chosen thresholds, J and the firing rate of every rule in seizure and
background windows to `rule_thresholds.csv`; report these in the manuscript.

## Differences from the original submission (for the response letter)

| Original (Eqs. 22-28) | Revised | Why |
|---|---|---|
| Spike ≤ 0.1 s followed by a slow wave at regular intervals | Repetitive spikes/sharp waves, 20-200 ms | The original code never tested the slow wave or the regularity; durations now follow the IFCN glossary |
| Rhythmicity = RMS amplitude of 2-10 Hz ≥ 8 µV | Spectral concentration on the baseline-normalised spectrum | The RMS rule measured amplitude and fired on 99.5% of TUH windows |
| Evolution = amplitude up and frequency down over Δt = 1 s | Line-length ratio to the 3 preceding windows | Implementable on 4-s windows; frequency shift kept as a descriptive feature |
| Synchrony = onsets within 0.2 s in ≥ 3 channels | Same definition, onset from the envelope crossing | The original code counted channels with spikes instead |
| Minimum duration D_min = 10 s (code: 15 s) | Removed from the window-level score | Event-level merging is applied identically to every detector by the SzCORE scoring in `scripts/evaluate.py` |
| Thresholds fixed by hand | Tuned on training patients per fold | Avoids test-set tuning; thresholds are reported |
| Rule engine on raw volts, two different engines | One engine, µV after the common preprocessing, same windows as the network | Tables 4 and 5 used different engines and windowing |
