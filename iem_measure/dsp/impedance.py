"""Electrical impedance from a two-channel (load / source) sweep transfer.

Wiring::

    出力 ch ──[ R ]──┬── IEM (+)
                     └── 入力 ch1 (負荷側電圧 V_load)
    出力 ch ─────────── 入力 ch2 (基準 / ドライバ側電圧 V_ref)

The deconvolved transfer ``H = V_load / V_ref`` and the series resistor ``R``
give the load impedance

    Z = R * H / (1 - H)

because the current through the resistor is ``(V_ref - V_load) / R``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .analysis import WindowConfig, _segment, _spectrum, find_peak
from .grid import GRID


@dataclass
class ImpedanceAnalysis:
    z_ohm: np.ndarray           # |Z| on GRID [ohm]
    z_phase_deg: np.ndarray     # angle(Z) on GRID [deg]
    transfer: np.ndarray        # complex V_load / V_ref on GRID
    peak: int                   # IR peak index
    delay_s: float              # residual delay between the two inputs


def transfer_on_grid(h: np.ndarray, fs: int, f1: float, f2: float,
                     window: WindowConfig) -> tuple[np.ndarray, int, float]:
    """Complex transfer on GRID from the (already deconvolved) IR."""
    N = len(h)
    peak, frac = find_peak(h)
    pre = max(0, int(round(window.pre_ms * 1e-3 * fs)))
    post = max(8, int(round(window.post_ms * 1e-3 * fs)))
    post = min(post, N // 2 - pre - 1)
    nfft = int(2 ** np.ceil(np.log2(max(pre + post, fs))))

    seg = _segment(h, peak, pre, post, window.taper)
    f, H = _spectrum(seg, pre, nfft, fs, frac_shift=frac - peak, f1=f1)

    band = (GRID >= f1 * 2 ** (1 / 3)) & (GRID <= f2)  # same trim as analyze()
    hg = np.full(GRID.shape, np.nan + 0.0j)
    if band.any():
        hg[band] = (np.interp(GRID[band], f, H.real)
                    + 1j * np.interp(GRID[band], f, H.imag))
    return hg, peak, frac / fs


def impedance_from_transfer(h_grid: np.ndarray, series_ohm: float
                            ) -> tuple[np.ndarray, np.ndarray]:
    """|Z| [ohm] and phase [deg] from H = V_load / V_ref.

    Points where the estimate is not physical (1-H ~ 0 or Re(Z) <= 0, e.g.
    noise at the band edges) become NaN.
    """
    series_ohm = float(series_ohm)
    if not np.isfinite(series_ohm) or series_ohm <= 0:
        raise ValueError("直列抵抗は 0 より大きい値を指定してください")
    den = 1.0 - h_grid
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        z = series_ohm * h_grid / den
    bad = ~np.isfinite(z) | (np.abs(den) < 1e-9) | ~(np.real(z) > 0)
    return (np.where(bad, np.nan, np.abs(z)),
            np.where(bad, np.nan, np.degrees(np.angle(z))))


def analyze_impedance(h: np.ndarray, fs: int, f1: float, f2: float, window: WindowConfig,
                      series_ohm: float) -> ImpedanceAnalysis:
    hg, peak, delay = transfer_on_grid(h, fs, f1, f2, window)
    mag, ph = impedance_from_transfer(hg, series_ohm)
    return ImpedanceAnalysis(z_ohm=mag, z_phase_deg=ph, transfer=hg, peak=peak, delay_s=delay)
