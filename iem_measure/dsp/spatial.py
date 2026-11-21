"""Two-ear spatial characteristics: crosstalk, L/R matching and center ILD/ITD.

The measurement records a left-ear and a right-ear microphone while the left
driver, the right driver and finally both drivers are driven.  Magnitudes and
phases come from the usual windowed FR analysis; the interaural phase
difference/ITD is computed with a *common* window so that the true delay
between the two microphones is preserved.
"""
from __future__ import annotations

import numpy as np

from .analysis import WindowConfig, _segment, _spectrum, find_peak
from .grid import GRID, bins_to_points


def pair_transfer(h_a: np.ndarray, h_b: np.ndarray, fs: int, f1: float, f2: float,
                  window: WindowConfig):
    """Magnitude/phase of two simultaneously recorded IRs on GRID.

    Both IRs are windowed around the earlier of the two peaks and the spectra
    are taken without fractional-delay removal, so the phase difference keeps
    the inter-microphone delay (used for ITD).
    """
    n = min(len(h_a), len(h_b))
    peak_a, _ = find_peak(h_a)
    peak_b, _ = find_peak(h_b)
    center = min(peak_a, peak_b)
    pre = max(0, int(round(window.pre_ms * 1e-3 * fs)))
    post = max(8, int(round(window.post_ms * 1e-3 * fs)))
    post = min(post, n // 2 - pre - 1)
    nfft = int(2 ** np.ceil(np.log2(max(pre + post, fs))))

    seg_a = _segment(h_a, center, pre, post, window.taper)
    seg_b = _segment(h_b, center, pre, post, window.taper)
    f, Ha = _spectrum(seg_a, pre, nfft, fs, frac_shift=0.0, f1=f1)
    _, Hb = _spectrum(seg_b, pre, nfft, fs, frac_shift=0.0, f1=f1)

    band = (GRID >= f1 * 2 ** (1 / 3)) & (GRID <= f2)
    mag_a = np.full(GRID.shape, np.nan)
    mag_b = np.full(GRID.shape, np.nan)
    ph_a = np.full(GRID.shape, np.nan)
    ph_b = np.full(GRID.shape, np.nan)
    if band.any():
        pa = (Ha * np.conj(Ha)).real
        pb = (Hb * np.conj(Hb)).real
        mag_a[band] = 10 * np.log10(np.maximum(bins_to_points(f, pa, GRID[band]), 1e-30))
        mag_b[band] = 10 * np.log10(np.maximum(bins_to_points(f, pb, GRID[band]), 1e-30))
        ua = np.unwrap(np.angle(Ha))
        ub = np.unwrap(np.angle(Hb))
        ph_a[band] = np.angle(np.exp(1j * np.interp(GRID[band], f, ua)), deg=True)
        ph_b[band] = np.angle(np.exp(1j * np.interp(GRID[band], f, ub)), deg=True)
    return (mag_a, ph_a), (mag_b, ph_b)


def wrap_deg(values: np.ndarray) -> np.ndarray:
    return (values + 180.0) % 360.0 - 180.0


def phase_difference_deg(phase_a: np.ndarray, phase_b: np.ndarray) -> np.ndarray:
    """A − B wrapped to ±180°."""
    return wrap_deg(phase_a - phase_b)


def band_median(values: np.ndarray, lo: float = 100.0, hi: float = 10000.0) -> float:
    m = (GRID >= lo) & (GRID <= hi) & np.isfinite(values)
    return float(np.median(values[m])) if m.any() else float("nan")
