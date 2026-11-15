"""Operations on GRID curves: smoothing, normalisation, averaging."""
from __future__ import annotations

import numpy as np

from .grid import GRID, PPO, value_at, valid_range

SMOOTHING_CHOICES = [0, 48, 24, 12, 6, 3, 1]  # 1/N octave, 0 = none


def smooth_db(mag_db: np.ndarray, fraction: int) -> np.ndarray:
    """1/``fraction``-octave smoothing (rectangular in log-frequency, on power).

    The window shrinks at the edges of the valid range instead of
    extrapolating.  ``fraction`` == 0 returns a copy.
    """
    out = np.array(mag_db, dtype=float, copy=True)
    if not fraction:
        return out
    r = valid_range(out)
    if r is None:
        return out
    a, b = r
    seg = out[a:b + 1]
    finite = np.isfinite(seg)
    p = np.where(finite, 10.0 ** (seg / 10.0), 0.0)
    h = max(1, int(round(PPO / (2.0 * fraction))))
    cs = np.concatenate(([0.0], np.cumsum(p)))
    cn = np.concatenate(([0], np.cumsum(finite)))
    n = len(seg)
    i = np.arange(n)
    lo = np.maximum(i - h, 0)
    hi = np.minimum(i + h, n - 1) + 1
    cnt = cn[hi] - cn[lo]
    with np.errstate(divide="ignore", invalid="ignore"):
        sm = (cs[hi] - cs[lo]) / cnt
        res = 10 * np.log10(sm)
    res[~finite] = np.nan
    out[a:b + 1] = res
    return out


def normalization_offset(mag_db: np.ndarray, mode: str, freq: float = 1000.0,
                         band: tuple[float, float] = (300.0, 3000.0),
                         level: float = 0.0) -> float:
    """Offset to add so the curve meets the normalisation rule.

    mode: 'none' | 'freq' | 'band'
    """
    if mode == "freq":
        v = value_at(mag_db, freq)
    elif mode == "band":
        m = (GRID >= band[0]) & (GRID <= band[1]) & np.isfinite(mag_db)
        v = float(np.mean(mag_db[m])) if m.any() else float("nan")
    else:
        return 0.0
    return 0.0 if not np.isfinite(v) else level - v


def average_db(curves: list[np.ndarray], mode: str = "db") -> np.ndarray:
    """Average curves.  mode 'db' = mean of dB values, 'power' = mean power.

    Points where any input is NaN are NaN.
    """
    arr = np.array(curves, dtype=float)
    if mode == "power":
        with np.errstate(divide="ignore"):
            return 10 * np.log10(np.mean(10 ** (arr / 10), axis=0))
    return np.mean(arr, axis=0)


def apply_offset(curve: np.ndarray | None, offset: float) -> np.ndarray | None:
    return None if curve is None else curve + offset


def smooth_linear(values: np.ndarray, fraction: int) -> np.ndarray:
    """Fractional-octave moving average of linear values (e.g. group delay)."""
    out = np.array(values, dtype=float, copy=True)
    if not fraction:
        return out
    finite = np.isfinite(out)
    v = np.where(finite, out, 0.0)
    h = max(1, int(round(PPO / (2.0 * fraction))))
    cs = np.concatenate(([0.0], np.cumsum(v)))
    cn = np.concatenate(([0], np.cumsum(finite)))
    i = np.arange(len(out))
    lo = np.maximum(i - h, 0)
    hi = np.minimum(i + h, len(out) - 1) + 1
    with np.errstate(divide="ignore", invalid="ignore"):
        res = (cs[hi] - cs[lo]) / (cn[hi] - cn[lo])
    res[~finite] = np.nan
    return res
