"""Room / sound-field acoustics from a measured impulse response.

Schroeder backward integration gives the energy decay curve (EDC) per octave
band, from which T20/T30 (and EDT) and RT60 are estimated by linear regression.
Clarity indices (C50, C80, D50) use the early/late energy ratio of the same
noise-compensated IR.  The spectrogram is a short-time Fourier transform of the
decaying tail.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as ss

from .analysis import find_peak

OCTAVE_CENTERS = (125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0)
_FLOOR_DB = -120.0


@dataclass
class DecayCurve:
    time_ms: np.ndarray
    level_db: np.ndarray
    t20: float = float("nan")
    t30: float = float("nan")
    edt: float = float("nan")
    c50: float = float("nan")
    c80: float = float("nan")
    d50: float = float("nan")

    @property
    def rt60(self) -> float:
        """Best available RT60 estimate (T30, else T20).

        A T30 far longer than T20 usually means the regression ran into the
        noise tail (e.g. a short IR in a quiet room); T20 is safer then.
        """
        t20, t30 = self.t20, self.t30
        if np.isfinite(t20) and np.isfinite(t30) and t30 > 2.5 * t20:
            return t20
        return t30 if np.isfinite(t30) else t20


@dataclass
class RoomAnalysis:
    broadband: DecayCurve
    bands: dict[float, DecayCurve]
    spec_time_ms: np.ndarray
    spec_freq: np.ndarray
    spec_db: np.ndarray
    peak: int


def _tail_segment(h: np.ndarray, fs: int, peak: int, max_s: float):
    """Causal part of the IR from slightly before the peak, plus the pre offset."""
    N = len(h)
    n_after = min(int(max_s * fs), max(0, N // 2 - peak - 1))
    n_before = min(peak, int(0.05 * fs))
    if n_after < 32:
        return None, 0
    return np.asarray(h[peak - n_before:peak + n_after], dtype=float), n_before


def _energy(x: np.ndarray) -> np.ndarray:
    """Squared IR with the noise floor subtracted and the noise tail cut off."""
    e = np.asarray(x, dtype=float) ** 2
    if len(e) < 16:
        return np.maximum(e, 0.0)
    tail = max(1, len(e) // 10)
    noise = float(np.mean(e[-tail:]))
    if noise > 0:
        above = np.flatnonzero(e > 4.0 * noise)  # > 6 dB above the noise floor
        if len(above) == 0:
            return np.zeros_like(e)
        n = int(above[-1]) + 1
        if n < 16:
            return np.zeros_like(e)
        e = e[:n]
    return np.maximum(e - noise, 0.0)


def _decay(x: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray]:
    e = _energy(x)
    t = np.arange(len(e)) / fs * 1e3
    total = float(np.sum(e))
    if len(e) < 16 or total <= 0 or not np.isfinite(total):
        return t, np.full(len(e), np.nan)
    edc = np.cumsum(e[::-1])[::-1] / total
    level = 10 * np.log10(np.maximum(edc, 10 ** (_FLOOR_DB / 10.0)))
    return t, level


def _fit_time(t_ms: np.ndarray, level_db: np.ndarray, lo: float, hi: float) -> float:
    """RT60 estimate from the slope between the ``lo`` and ``hi`` dB crossings."""
    below_lo = np.flatnonzero(level_db <= lo)
    below_hi = np.flatnonzero(level_db <= hi)
    if len(below_lo) == 0 or len(below_hi) == 0:
        return float("nan")
    a, b = int(below_lo[0]), int(below_hi[0])
    if b - a < 3:
        return float("nan")
    slope = np.polyfit(t_ms[a:b + 1] / 1e3, level_db[a:b + 1], 1)[0]
    if not np.isfinite(slope) or slope >= 0:
        return float("nan")
    return 60.0 / -slope


def _clarity(x: np.ndarray, fs: int) -> tuple[float, float, float]:
    """Broadband C50 [dB], C80 [dB] and D50 [-]."""
    e = _energy(x)
    total = float(np.sum(e))
    if len(e) < 16 or total <= 0:
        return float("nan"), float("nan"), float("nan")

    def split(ms: float):
        n = min(max(int(round(ms * 1e-3 * fs)), 1), len(e))
        early = float(np.sum(e[:n]))
        late = total - early
        if early <= 0 or late <= 0:
            return float("nan"), float("nan")
        return 10 * np.log10(early / late), early / total

    c50, d50 = split(50.0)
    c80, _ = split(80.0)
    return c50, c80, d50


def _bandpass(x: np.ndarray, fs: int, center: float, order: int = 4):
    lo = center / np.sqrt(2.0)
    hi = min(center * np.sqrt(2.0), 0.98 * fs / 2.0)
    if lo <= 0 or hi <= lo:
        return None
    sos = ss.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    try:
        return ss.sosfiltfilt(sos, x)
    except ValueError:  # segment shorter than the filter padding
        return None


def _spectrogram(x: np.ndarray, fs: int):
    n = len(x)
    if n < 256:
        return np.array([]), np.array([]), np.zeros((0, 0))
    target = max(256.0, min(4096.0, 0.045 * fs))
    nperseg = int(2 ** round(np.log2(target)))
    nperseg = min(nperseg, n)
    noverlap = int(nperseg * 0.75)
    if noverlap >= nperseg:
        noverlap = nperseg - 1
    f, t, Z = ss.stft(x, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap,
                      boundary=None, padded=False)
    mag = 20 * np.log10(np.maximum(np.abs(Z), 1e-12))
    mag -= float(np.max(mag))
    t = t - (nperseg / 2.0) / fs  # first window starts at 0
    keep = f <= min(20000.0, 0.98 * fs / 2.0)
    return t * 1e3, f[keep], mag[keep]


def analyze_room(h: np.ndarray, fs: int, peak: int | None = None,
                 max_s: float = 10.0, bands: tuple[float, ...] = OCTAVE_CENTERS) -> RoomAnalysis:
    h = np.asarray(h, dtype=float)
    if peak is None:
        peak, _ = find_peak(h)
    seg, pre = _tail_segment(h, fs, peak, max_s)
    if seg is None:
        empty = DecayCurve(np.array([]), np.array([]))
        return RoomAnalysis(empty, {}, np.array([]), np.array([]), np.zeros((0, 0)), int(peak))

    t, level = _decay(seg[pre:], fs)
    c50_b, c80_b, d50_b = _clarity(seg[pre:], fs)
    broadband = DecayCurve(
        time_ms=t, level_db=level,
        t20=_fit_time(t, level, -5.0, -25.0),
        t30=_fit_time(t, level, -5.0, -35.0),
        edt=_fit_time(t, level, 0.0, -10.0),
        c50=c50_b, c80=c80_b, d50=d50_b)

    result: dict[float, DecayCurve] = {}
    for center in bands:
        filtered = _bandpass(seg, fs, center)
        if filtered is None:
            continue
        tail = filtered[pre:]
        tb, lb = _decay(tail, fs)
        c50, c80, d50 = _clarity(tail, fs)
        result[float(center)] = DecayCurve(
            time_ms=tb, level_db=lb,
            t20=_fit_time(tb, lb, -5.0, -25.0),
            t30=_fit_time(tb, lb, -5.0, -35.0),
            edt=_fit_time(tb, lb, 0.0, -10.0),
            c50=c50, c80=c80, d50=d50)

    st, sf, sd = _spectrogram(seg[pre:], fs)
    return RoomAnalysis(broadband=broadband, bands=result,
                        spec_time_ms=st, spec_freq=sf, spec_db=sd, peak=int(peak))
