"""Impulse response -> frequency response / phase / harmonic distortion."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import fft as sfft

from .grid import GRID, bins_to_points
from .sweep import lf_limit


@dataclass
class WindowConfig:
    pre_ms: float = 5.0      # rising half-Hann before the peak
    post_ms: float = 300.0   # window length after the peak
    taper: float = 0.5       # fraction of post window used for the falling half-Hann
    min_snr_db: float = 10.0  # frequencies whose SNR is below this are not shown (0 = show everything)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "WindowConfig":
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in fields})


@dataclass
class Analysis:
    mag_db: np.ndarray            # 20log10|H| on GRID (NaN outside band)
    phase_deg: np.ndarray         # wrapped phase on GRID, peak delay removed
    distortion: dict[int, np.ndarray]  # harmonic k -> amplitude ratio on GRID (by fundamental)
    snr_db: np.ndarray | None     # signal-to-noise ratio on GRID (None: no noise-only region in the IR)
    peak: int                     # index of the IR peak
    peak_frac: float              # sub-sample peak position
    delay_s: float


def find_peak(h: np.ndarray) -> tuple[int, float]:
    """Peak of |h| in the causal half; returns (index, fractional index)."""
    half = len(h) // 2
    a = np.abs(h[:half])
    p = int(np.argmax(a))
    frac = float(p)
    if 0 < p < half - 1:
        y0, y1, y2 = a[p - 1], a[p], a[p + 1]
        den = y0 - 2 * y1 + y2
        if den != 0:
            frac = p + 0.5 * (y0 - y2) / den
    return p, frac


def _window(pre: int, post: int, taper: float) -> np.ndarray:
    win = np.ones(pre + post)
    if pre > 0:
        win[:pre] = 0.5 - 0.5 * np.cos(np.pi * np.arange(pre) / pre)
    nt = int(round(post * min(max(taper, 0.0), 1.0)))
    if nt > 0:
        win[pre + post - nt:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(nt) / nt)
    return win


def _segment(h: np.ndarray, center: int, pre: int, post: int, taper: float) -> np.ndarray:
    """Windowed, rotated segment so that ``center`` maps to index 0.

    Returns an array of length pre+post laid out as [post part, pre part]
    suitable for zero-padding in the middle.
    """
    N = len(h)
    idx = (np.arange(center - pre, center + post)) % N
    return h[idx].astype(float) * _window(pre, post, taper)


def _spectrum(seg: np.ndarray, pre: int, nfft: int, fs: int, frac_shift: float = 0.0,
              f1: float | None = None):
    arr = np.zeros(nfft)
    post = len(seg) - pre
    arr[:post] = seg[pre:]
    if pre:
        arr[nfft - pre:] = seg[:pre]
    H = sfft.rfft(arr)
    f = sfft.rfftfreq(nfft, 1.0 / fs)
    if frac_shift:
        H = H * np.exp(2j * np.pi * f * frac_shift / fs)
    if f1:  # undo the deconvolution's LF band limit inside the band
        m = f >= f1
        H[m] = H[m] / lf_limit(f[m], f1)
    return f, H


def analyze(h: np.ndarray, fs: int, f1: float, f2: float, rate_L: float | None,
            window: WindowConfig, max_harmonic: int = 5,
            noise_unit: np.ndarray | None = None) -> Analysis:
    """``noise_unit`` (on GRID, linear power) is the measurement noise per unit window energy, as
    returned by :func:`iem_measure.measure.noise_unit_spectrum`.  With it the response power is
    noise-corrected, the SNR is reported, and bins below ``window.min_snr_db`` are left out."""
    N = len(h)
    peak, frac = find_peak(h)
    pre = max(0, int(round(window.pre_ms * 1e-3 * fs)))
    post = max(8, int(round(window.post_ms * 1e-3 * fs)))
    post = min(post, N // 2 - pre - 1)
    nfft = int(2 ** np.ceil(np.log2(max(pre + post, fs))))

    seg = _segment(h, peak, pre, post, window.taper)
    f, H = _spectrum(seg, pre, nfft, fs, frac_shift=frac - peak, f1=f1)
    p1 = (H * np.conj(H)).real

    band = (GRID >= f1 * 2 ** (1 / 3)) & (GRID <= f2)  # skip the band-edge third octave
    raw = bins_to_points(f, p1, GRID[band])             # signal + noise power
    snr = None
    valid = band.copy()
    if noise_unit is None:
        sig = raw
    else:
        # E|FFT(window * noise)|^2 = (sum of window^2) * noise PSD
        pn = noise_unit[band] * float(np.sum(_window(pre, post, window.taper) ** 2))
        sig = raw - pn                                  # noise power adds to the response power: remove it
        with np.errstate(divide="ignore", invalid="ignore"):
            snr = np.full(GRID.shape, np.nan)
            snr[band] = 10 * np.log10(np.maximum(sig, 1e-30) / np.maximum(pn, 1e-30))
        if window.min_snr_db and window.min_snr_db > 0:
            valid[band] = (sig > 0) & (snr[band] >= window.min_snr_db)
    mag = np.full(GRID.shape, np.nan)
    with np.errstate(divide="ignore"):
        mag[valid] = 10 * np.log10(np.maximum(sig[valid[band]], 1e-30))
    ph = np.unwrap(np.angle(H))
    phase = np.full(GRID.shape, np.nan)
    phase[valid] = np.angle(np.exp(1j * np.interp(GRID[valid], f, ph)), deg=True)

    dist: dict[int, np.ndarray] = {}
    if rate_L and max_harmonic >= 2:
        h1_pow = np.full(GRID.shape, np.nan)
        h1_pow[band] = raw
        pos = [rate_L * np.log(k) * fs for k in range(1, max_harmonic + 2)]  # samples before peak
        for k in range(2, max_harmonic + 1):
            gap_after = pos[k - 1] - pos[k - 2]   # to harmonic k-1 (closer to peak)
            gap_before = pos[k] - pos[k - 1]      # to harmonic k+1
            pre_k = int(min(pre, 0.2 * gap_before))
            post_k = int(min(post, 0.8 * gap_after))
            if post_k < 16:
                break
            center = int(round(peak - pos[k - 1]))
            seg_k = _segment(h, center, pre_k, post_k, window.taper)
            fk, Hk = _spectrum(seg_k, pre_k, nfft, fs, f1=f1)
            pk = (Hk * np.conj(Hk)).real
            ok = valid & (GRID * k <= f2 / 2.0 ** (1 / 6)) & (GRID * k < fs / 2)
            ratio = np.full(GRID.shape, np.nan)
            if ok.any():
                hk = bins_to_points(fk, pk, GRID[ok] * k)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio[ok] = np.sqrt(np.maximum(hk, 0) / h1_pow[ok])
            dist[k] = ratio
    return Analysis(mag_db=mag, phase_deg=phase, distortion=dist, snr_db=snr, peak=peak,
                    peak_frac=frac, delay_s=frac / fs)


def harmonic_energy_db(h: np.ndarray, fs: int, peak: int, rate_L: float | None,
                       max_harmonic: int = 5) -> dict[int, float]:
    """Energy of each harmonic IR relative to the linear IR [dB] (synced sweep).

    Uses the same short window (≤20 ms, never past half the gap to the next
    harmonic) around each position, so the numbers compare like for like.  A
    healthy chain has every value well below 0 dB; a value above 0 dB means the
    recording is dominated by distortion, not by the device's linear response.
    """
    if not rate_L:
        return {}
    n = len(h)
    pos = [rate_L * np.log(k) * fs for k in range(1, max_harmonic + 2)]
    half = min(pos[k] - pos[k - 1] for k in range(1, max_harmonic + 1)) / 2
    pre = int(min(0.002 * fs, half / 4))
    post = int(min(0.020 * fs, half - pre))
    if post <= 0:
        return {}

    def energy(center: float) -> float:
        c = int(round(center))
        idx = np.arange(c - pre, c + post) % n
        return float(np.sum(h[idx] ** 2)) + 1e-30

    e1 = energy(peak)
    return {k: 10 * np.log10(energy(peak - pos[k - 1]) / e1) for k in range(2, max_harmonic + 1)}


def thd_ratio(dist: dict[int, np.ndarray]) -> np.ndarray | None:
    """Total harmonic distortion (amplitude ratio) from harmonic ratios."""
    if not dist:
        return None
    arr = np.array([dist[k] for k in sorted(dist)])
    s = np.nansum(arr ** 2, axis=0)
    out = np.sqrt(s)
    out[~np.isfinite(arr[0])] = np.nan  # use 2nd harmonic validity
    return out


def group_delay_ms(phase_deg: np.ndarray) -> np.ndarray:
    """Group delay from GRID phase: -dphi/domega in ms."""
    out = np.full(GRID.shape, np.nan)
    ok = np.isfinite(phase_deg)
    if ok.sum() < 3:
        return out
    idx = np.flatnonzero(ok)
    ph = np.unwrap(np.deg2rad(phase_deg[idx]))
    w = 2 * np.pi * GRID[idx]
    out[idx] = -np.gradient(ph, w) * 1e3
    return out
