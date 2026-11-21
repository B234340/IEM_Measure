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
    idx = (np.arange(-pre, post)) % n
    seg = np.asarray(h[idx], dtype=float)
    seg = seg - float(np.mean(seg[:pre]))  # remove any pre-peak offset
    return seg, pre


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
    step_seg = raw - float(np.mean(raw[:pre]))  # remove any pre-peak offset
    env_seg = step_seg
    if highpass_hz > 0:
        try:
            sos = ss.butter(4, highpass_hz, btype="highpass", fs=fs, output="sos")
            filtered = ss.sosfiltfilt(sos, long_seg)[a:b]
            env_seg = filtered - float(np.mean(filtered[:pre]))
        except ValueError:
            env_seg = step_seg
    time_ms = (np.arange(len(step_seg)) - pre) / fs * 1e3

    step = np.cumsum(step_seg)
    scale = float(np.max(step)) if len(step) else float("nan")
    if np.isfinite(scale) and scale > 0:
        step = step / scale
    else:
        step = np.full(step.shape, np.nan)

    i_peak = int(np.argmax(step)) if np.isfinite(step).any() else 0
    rise = float("nan")
    if np.isfinite(step).any():
        i10 = np.flatnonzero(step >= 0.1 * step[i_peak])
        i90 = np.flatnonzero(step >= 0.9 * step[i_peak])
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
