"""Exponential sine sweep generation and deconvolution.

Uses the *synchronized* swept sine (Novak et al., JAES 2015): the sweep rate
L is chosen so that f1*L is an integer, which makes the higher harmonic
impulse responses phase-synchronized and located exactly at
``-L*ln(k)`` seconds relative to the linear impulse response.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import fft as sfft


@dataclass
class SweepConfig:
    f1: float = 10.0            # start frequency [Hz]
    f2: float = 22000.0         # end frequency [Hz] (clamped to 0.48*fs)
    duration: float = 2.0       # approximate sweep length [s]
    level_dbfs: float = -20.0   # sine peak level, 0 dBFS = full-scale sine (IEMs are sensitive)
    repeats: int = 1            # sweeps averaged in one stream
    pre_silence: float = 0.5    # silence before the first sweep [s]
    gap: float = 1.0            # silence after each sweep [s] (>= latency + IR)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SweepConfig":
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in fields})


@dataclass
class Sweep:
    signal: np.ndarray   # unit-amplitude sweep (with fades)
    fs: int
    f1: float
    f2: float
    rate_L: float        # sweep rate L [s]; harmonic k lies at -L*ln(k)


def effective_f2(f2: float, fs: int) -> float:
    return float(min(f2, 0.48 * fs))


def synced_sweep(f1: float, f2: float, duration: float, fs: int) -> Sweep:
    f2 = effective_f2(f2, fs)
    if not (0 < f1 < f2):
        raise ValueError("開始周波数は終了周波数より低くしてください")
    ratio = np.log(f2 / f1)
    L = max(1.0, round(f1 * duration / ratio)) / f1
    T = L * ratio
    n = int(round(T * fs))
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * f1 * L * np.exp(t / L))
    # Fade in over the first half octave-ish (f1 -> 1.5 f1), fade out over
    # the last ~1/14 octave (f2/1.05 -> f2).  The excitation spectrum is
    # divided out exactly, so the fades only limit spectral splatter.
    n_in = max(1, int(L * np.log(1.5) * fs))
    n_out = max(1, int(L * np.log(1.05) * fs))
    n_in = min(n_in, n // 4)
    n_out = min(n_out, n // 4)
    x[:n_in] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(n_in) / n_in)
    x[n - n_out:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(n_out) / n_out)
    return Sweep(signal=x, fs=fs, f1=f1, f2=f2, rate_L=L)


@dataclass
class Playback:
    signal: np.ndarray   # full playback stream (scaled)
    amplitude: float     # sweep peak amplitude
    pre: int             # samples of leading silence
    period: int          # samples per sweep + gap
    repeats: int


def build_playback(sweep: Sweep, cfg: SweepConfig) -> Playback:
    fs = sweep.fs
    amp = 10.0 ** (cfg.level_dbfs / 20.0)
    if amp > 1.0:
        raise ValueError("出力レベルは 0 dBFS 以下にしてください")
    pre = int(round(cfg.pre_silence * fs))
    gap = int(round(cfg.gap * fs))
    period = len(sweep.signal) + gap
    reps = max(1, int(cfg.repeats))
    sig = np.zeros(pre + reps * period, dtype=np.float64)
    for i in range(reps):
        s = pre + i * period
        sig[s:s + len(sweep.signal)] = amp * sweep.signal
    return Playback(signal=sig, amplitude=amp, pre=pre, period=period, repeats=reps)


def average_periods(rec: np.ndarray, pb: Playback) -> np.ndarray:
    """Coherently average the recorded sweep periods (1-D array in, out)."""
    chunks = []
    for i in range(pb.repeats):
        s = pb.pre + i * pb.period
        c = rec[s:s + pb.period]
        if len(c) < pb.period:
            c = np.pad(c, (0, pb.period - len(c)))
        chunks.append(c)
    return np.mean(chunks, axis=0)


def _band_weight(f: np.ndarray, f1: float, f2: float, trans_oct: float = 1 / 3) -> np.ndarray:
    """1 inside [f1, f2], raised-cosine roll-off over ``trans_oct`` outside."""
    w = np.zeros_like(f)
    with np.errstate(divide="ignore"):
        lo = np.log2(np.maximum(f, 1e-12) / f1)
        hi = np.log2(np.maximum(f, 1e-12) / f2)
    w[(lo >= 0) & (hi <= 0)] = 1.0
    m = (lo < 0) & (lo > -trans_oct)
    w[m] = 0.5 + 0.5 * np.cos(np.pi * lo[m] / trans_oct)
    m = (hi > 0) & (hi < trans_oct)
    w[m] = 0.5 + 0.5 * np.cos(np.pi * hi[m] / trans_oct)
    return w


def lf_limit(f: np.ndarray, f1: float) -> np.ndarray:
    """Complex response of the causal low-frequency band limit.

    4th-order Butterworth high-pass at f1/2 (|H| = -0.017 dB at f1).  It is
    analytic, so :func:`analysis.analyze` divides it back out inside the
    band, giving window-independent magnitude *and* undistorted phase.
    """
    fc = 0.5 * f1
    s = 1j * np.asarray(f, dtype=float) / fc
    return s ** 4 / ((s * s + 0.7653668647 * s + 1) * (s * s + 1.8477590650 * s + 1))


def deconvolve(y: np.ndarray, x: np.ndarray, fs: int, f1: float, f2: float) -> np.ndarray:
    """Impulse response h with y = h * x, band-limited to [f1, f2].

    The FFT length is at least twice the input length, so the anti-causal
    harmonic responses land in the second half of the returned buffer
    (negative time, wrapped).
    """
    n = max(len(y), len(x))
    N = sfft.next_fast_len(2 * n, real=True)
    Y = sfft.rfft(y, N)
    X = sfft.rfft(x, N)
    f = sfft.rfftfreq(N, 1.0 / fs)
    Xp = (X * np.conj(X)).real
    mx = Xp[(f >= f1) & (f <= f2)].max()
    # A tiny regularisation keeps the division stable where X ~ 0.  The low
    # band edge is a causal (minimum-phase) Butterworth so its long LF
    # ringing stays after the peak and is independent of the pre-window; the
    # high edge is a short zero-phase raised cosine between f2 and Nyquist.
    H = Y * np.conj(X) / (Xp + 1e-8 * mx)
    H *= lf_limit(f, f1) * _band_weight(f, 1e-6, f2)
    return sfft.irfft(H, N)
