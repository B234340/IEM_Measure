"""Common log-spaced frequency grid.

Every frequency curve in the application (measurements, imports, targets,
calibration files) is stored on the same 1/96-octave grid so that averaging,
differences and smoothing are simple array operations.  Values outside the
valid range of a curve are NaN.
"""
from __future__ import annotations

import numpy as np

PPO = 96  # points per octave
F_MIN = 1.0
F_MAX = 100_000.0


def _make_grid() -> np.ndarray:
    n = int(np.floor(np.log2(F_MAX / F_MIN) * PPO)) + 1
    return F_MIN * 2.0 ** (np.arange(n) / PPO)


GRID = _make_grid()
LOG_GRID = np.log10(GRID)


def bins_to_points(f_bins: np.ndarray, power: np.ndarray, centers: np.ndarray,
                   ppo: int = PPO) -> np.ndarray:
    """Evaluate a uniformly spaced power spectrum at log-spaced ``centers``.

    Where a 1/ppo-octave band around a center contains several FFT bins the
    mean power of those bins is used (avoids aliasing at high frequencies);
    where it contains fewer than three bins the spectrum is interpolated.
    """
    f_bins = np.asarray(f_bins, dtype=float)
    power = np.asarray(power, dtype=float)
    df = f_bins[1] - f_bins[0]
    half = 2.0 ** (0.5 / ppo)
    lo = centers / half
    hi = centers * half
    i0 = np.ceil((lo - f_bins[0]) / df).astype(np.int64)
    i1 = np.floor((hi - f_bins[0]) / df).astype(np.int64)
    n = len(f_bins)
    i0 = np.clip(i0, 0, n - 1)
    i1 = np.clip(i1, -1, n - 1)
    count = i1 - i0 + 1
    cs = np.concatenate(([0.0], np.cumsum(power)))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (cs[np.maximum(i1, 0) + 1] - cs[i0]) / np.maximum(count, 1)
    interp = np.interp(centers, f_bins, power)
    out = np.where(count >= 3, mean, interp)
    out[(centers < f_bins[0]) | (centers > f_bins[-1])] = np.nan
    return out


def curve_to_grid(freqs: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Interpolate an arbitrary (freq, value) curve onto GRID in log-frequency.

    Points outside the curve's frequency range become NaN.
    """
    freqs = np.asarray(freqs, dtype=float)
    values = np.asarray(values, dtype=float)
    ok = np.isfinite(freqs) & np.isfinite(values) & (freqs > 0)
    freqs, values = freqs[ok], values[ok]
    out = np.full(GRID.shape, np.nan)
    if len(freqs) < 2:
        return out
    order = np.argsort(freqs)
    freqs, values = freqs[order], values[order]
    lf = np.log10(freqs)
    inside = (GRID >= freqs[0] * (1 - 1e-9)) & (GRID <= freqs[-1] * (1 + 1e-9))
    out[inside] = np.interp(LOG_GRID[inside], lf, values)
    return out


def value_at(curve: np.ndarray, freq: float) -> float:
    """Value of a GRID curve at ``freq`` (log interpolation), NaN if invalid."""
    x = np.log10(freq)
    ok = np.isfinite(curve)
    if not ok.any():
        return float("nan")
    xs, ys = LOG_GRID[ok], curve[ok]
    if x < xs[0] or x > xs[-1]:
        return float("nan")
    return float(np.interp(x, xs, ys))


def valid_range(curve: np.ndarray) -> tuple[int, int] | None:
    """First and last index (inclusive) of finite values, or None."""
    idx = np.flatnonzero(np.isfinite(curve))
    if len(idx) == 0:
        return None
    return int(idx[0]), int(idx[-1])
