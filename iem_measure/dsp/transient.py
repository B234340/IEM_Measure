"""Transient response from a measured impulse response.

* Step response: cumulative integral of the IR around the direct peak,
  normalized to its maximum (the low-frequency band limit can make it droop
  after a few milliseconds; the display is focused on the first ms).
* Envelope decay: Hilbert envelope of the IR, used for -20/-40 dB decay times.
* CSD: short-time Fourier transform of the IR tail (time-frequency decay).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as ss

from .analysis import find_peak


@dataclass
class TransientAnalysis:
    time_ms: np.ndarray
    step: np.ndarray          # normalized step response (max = 1)
    rise_ms: float            # 10–90 %
    peak_ms: float            # time of the step maximum
    decay20_ms: float         # envelope -20 dB after the peak
    decay40_ms: float         # envelope -40 dB after the peak
    spec_time_ms: np.ndarray
    spec_freq: np.ndarray
    spec_db: np.ndarray
    peak: int


def _segment(h: np.ndarray, fs: int, peak: int, pre_ms: float, post_ms: float):
    n = len(h)
    pre = max(1, int(round(pre_ms * 1e-3 * fs)))
    post = max(8, int(round(post_ms * 1e-3 * fs)))
    idx = (peak + np.arange(-pre, post)) % n
    # No offset removal: the deconvolved IR has no DC (the low-frequency band
    # limit removes it), and the samples before the peak are band-limit
    # pre-ringing, so their mean is not an offset.  Subtracting it would add a
    # ramp to the step response and a floor to the envelope.
    return np.asarray(h[idx], dtype=float), pre


def _first_below(level_db: np.ndarray, t_ms: np.ndarray, start: int, level: float,
                 persist: int) -> float:
    run = 0
    for i in range(start, len(level_db)):
        if level_db[i] <= level:
            run += 1
            if run >= persist:
                return float(t_ms[i - persist + 1])
        else:
            run = 0
    return float("nan")


def _csd(seg: np.ndarray, fs: int, pre: int, window_ms: float):
    nperseg = int(round(window_ms * 1e-3 * fs))
    nperseg = max(32, min(nperseg, len(seg)))
    noverlap = int(nperseg * 0.75)
    if noverlap >= nperseg:
        noverlap = nperseg - 1
    f, t, Z = ss.stft(seg, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap,
                      boundary=None, padded=False)
    mag = 20 * np.log10(np.maximum(np.abs(Z), 1e-12))
    mag -= float(np.max(mag))
    t_ms = (t - (nperseg / 2.0) / fs - pre / fs) * 1e3  # window start, peak = 0
    keep = f <= min(20000.0, 0.98 * fs / 2.0)
    return t_ms, f[keep], mag[keep]


def analyze_transient(h: np.ndarray, fs: int, peak: int | None = None,
                      pre_ms: float = 1.0, post_ms: float = 20.0,
                      csd_window_ms: float = 5.0,
                      highpass_hz: float = 200.0) -> TransientAnalysis:
    h = np.asarray(h, dtype=float)
    if peak is None:
        peak, _ = find_peak(h)

    # Filter a longer segment so the step/envelope view is not dominated by the
    # bass plateau or by filter edge effects; the CSD keeps the full band.
    edge_ms = 5.0 if highpass_hz > 0 else 0.0
    long_seg, long_pre = _segment(h, fs, peak, pre_ms + edge_ms, post_ms + edge_ms)
    pre = max(1, int(round(pre_ms * 1e-3 * fs)))
    post = max(8, int(round(post_ms * 1e-3 * fs)))
    a = long_pre - pre
    b = long_pre + post
    raw = long_seg[a:b]
    step_seg = raw
    env_seg = step_seg
    if highpass_hz > 0:
        try:
            sos = ss.butter(4, highpass_hz, btype="highpass", fs=fs, output="sos")
            env_seg = ss.sosfiltfilt(sos, long_seg)[a:b]
        except ValueError:
            env_seg = step_seg
    time_ms = (np.arange(len(step_seg)) - pre) / fs * 1e3

    step = np.cumsum(step_seg)
    # Normalize along the polarity of the direct peak: an inverted driver keeps
    # its negative step (-100 %) instead of being scaled by a tiny positive max.
    polarity = -1.0 if len(step_seg) > pre and step_seg[pre] < 0 else 1.0
    scale = float(np.max(polarity * step)) if len(step) else float("nan")
    if np.isfinite(scale) and scale > 0:
        step = step / scale
    else:
        step = np.full(step.shape, np.nan)

    rel = polarity * step  # rises towards +1 for either polarity
    i_peak = int(np.argmax(rel)) if np.isfinite(rel).any() else 0
    rise = float("nan")
    if np.isfinite(rel).any():
        i10 = np.flatnonzero(rel >= 0.1)
        i90 = np.flatnonzero(rel >= 0.9)
        if len(i10) and len(i90):
            rise = max(0.0, float(time_ms[i90[0]] - time_ms[i10[0]]))
    peak_ms = float(time_ms[i_peak]) if np.isfinite(step).any() else float("nan")

    env = np.abs(ss.hilbert(env_seg))
    smooth = max(1, int(round(0.2e-3 * fs)))
    if smooth > 1:
        env = np.convolve(env, np.ones(smooth) / smooth, mode="same")
    with np.errstate(divide="ignore", invalid="ignore"):
        env_db = 20 * np.log10(np.maximum(env, 1e-30) / max(float(np.max(env)), 1e-30))
    persist = max(1, int(round(0.2e-3 * fs)))
    decay20 = _first_below(env_db, time_ms, pre, -20.0, persist)
    decay40 = _first_below(env_db, time_ms, pre, -40.0, persist)

    st, sf, sd = _csd(raw, fs, pre, min(csd_window_ms, max(1.0, post_ms / 4.0)))
    return TransientAnalysis(time_ms=time_ms, step=step, rise_ms=rise, peak_ms=peak_ms,
                             decay20_ms=decay20, decay40_ms=decay40,
                             spec_time_ms=st, spec_freq=sf, spec_db=sd, peak=int(peak))
