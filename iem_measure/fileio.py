"""Import / export of curves, calibration files and impulse responses."""
from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from . import APP_NAME, __version__
from .dsp.curves import smooth_db, smooth_linear
from .dsp.grid import GRID, curve_to_grid

_SPLIT = re.compile(r"[\s,;]+")


def read_curve_text(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Parse a text frequency-response file.

    Accepts REW exports (``* ...`` header), AutoEQ / squig.link CSV
    (``frequency,raw``), miniDSP/Dayton calibration files (``"Sens Factor..."``)
    and generic whitespace/comma/semicolon separated columns.
    Column 1 = frequency [Hz], column 2 = dB, optional column 3 = phase [deg].
    Decimal commas (``1000,5;-3,2``) are handled when ';' is the separator.
    """
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp932", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    freqs, mags, phases = [], [], []
    for line in text.splitlines():
        s = line.strip()
        if not s or s[0] in "*#\"'%;/" or s[0].isalpha():
            continue
        if ";" in s and "," in s:  # European CSV: ';' separator, ',' decimal
            s = s.replace(",", ".")
        parts = [p for p in _SPLIT.split(s) if p]
        try:
            vals = [float(p) for p in parts[:3]]
        except ValueError:
            continue
        if len(vals) < 2 or vals[0] <= 0:
            continue
        freqs.append(vals[0])
        mags.append(vals[1])
        phases.append(vals[2] if len(vals) >= 3 else np.nan)
    if len(freqs) < 2:
        raise ValueError("周波数特性のデータが読み取れませんでした")
    ph = np.array(phases)
    return np.array(freqs), np.array(mags), (ph if np.isfinite(ph).any() else None)


def load_curve_on_grid(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    f, m, p = read_curve_text(path)
    mag = curve_to_grid(f, m)
    phase = None
    if p is not None:
        un = np.rad2deg(np.unwrap(np.deg2rad(np.nan_to_num(p))))
        phase = curve_to_grid(f, un)
        phase = np.where(np.isfinite(phase), (phase + 180) % 360 - 180, np.nan)
    return mag, phase


def load_calibration(path: str | Path) -> np.ndarray:
    """Calibration curve on GRID; held constant beyond the file's range."""
    f, m, _ = read_curve_text(path)
    cal = curve_to_grid(f, m)
    idx = np.flatnonzero(np.isfinite(cal))
    cal[:idx[0]] = cal[idx[0]]
    cal[idx[-1] + 1:] = cal[idx[-1]]
    return cal


def _export_points(mag: np.ndarray, phase: np.ndarray | None, ppo_out: int,
                   f_lo: float, f_hi: float):
    step = max(1, 96 // ppo_out)
    idx = np.arange(0, len(GRID), step)
    keep = idx[(GRID[idx] >= f_lo) & (GRID[idx] <= f_hi) & np.isfinite(mag[idx])]
    return GRID[keep], mag[keep], (phase[keep] if phase is not None else None)


def export_rew_text(path: str | Path, name: str, mag: np.ndarray, phase: np.ndarray | None,
                    smoothing: int = 0, ppo_out: int = 48, f_lo: float = 10, f_hi: float = 24000,
                    note: str = "") -> None:
    m = smooth_db(mag, smoothing)
    f, m, p = _export_points(m, phase, ppo_out, f_lo, f_hi)
    sm = f"1/{smoothing} octave" if smoothing else "None"
    lines = [
        f"* Measurement data measured by {APP_NAME} {__version__}",
        f"* Measurement: {name}",
        f"* Dated: {_dt.datetime.now():%Y-%m-%d %H:%M:%S}",
        f"* Smoothing: {sm}",
        f"* Note: {note}",
        "*",
        "* Freq(Hz) SPL(dB) Phase(degrees)",
    ]
    for i in range(len(f)):
        ph = p[i] if p is not None and np.isfinite(p[i]) else 0.0
        lines.append(f"{f[i]:.3f} {m[i]:.3f} {ph:.4f}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_csv(path: str | Path, mag: np.ndarray, smoothing: int = 0, ppo_out: int = 48,
               f_lo: float = 10, f_hi: float = 24000) -> None:
    """AutoEQ / squig.link compatible ``frequency,raw`` CSV."""
    m = smooth_db(mag, smoothing)
    f, m, _ = _export_points(m, None, ppo_out, f_lo, f_hi)
    rows = ["frequency,raw"] + [f"{f[i]:.3f},{m[i]:.3f}" for i in range(len(f))]
    Path(path).write_text("\n".join(rows) + "\n", encoding="utf-8")


def export_impedance_csv(path: str | Path, z_ohm: np.ndarray, z_phase_deg: np.ndarray | None = None,
                         smoothing: int = 0, ppo_out: int = 48, f_lo: float = 10,
                         f_hi: float = 24000) -> None:
    """``frequency,ohm,phase_deg`` CSV (phase column empty when unknown)."""
    z = np.asarray(z_ohm, dtype=float)
    if smoothing:
        with np.errstate(divide="ignore", invalid="ignore"):
            z = 10 ** (smooth_db(20 * np.log10(z), smoothing) / 20)
    step = max(1, 96 // ppo_out)
    idx = np.arange(0, len(GRID), step)
    keep = idx[(GRID[idx] >= f_lo) & (GRID[idx] <= f_hi) & np.isfinite(z[idx])]
    rows = ["frequency,ohm,phase_deg"]
    for i in keep:
        ph = z_phase_deg[i] if z_phase_deg is not None else np.nan
        rows.append(f"{GRID[i]:.3f},{z[i]:.4f}," + ("" if not np.isfinite(ph) else f"{ph:.3f}"))
    Path(path).write_text("\n".join(rows) + "\n", encoding="utf-8")


def export_spatial_csv(path: str | Path, crosstalk_l: np.ndarray | None,
                       crosstalk_r: np.ndarray | None, match_db: np.ndarray | None,
                       match_phase_deg: np.ndarray | None, ild_db: np.ndarray | None,
                       itd_ms: np.ndarray | None, smoothing: int = 0, ppo_out: int = 48,
                       f_lo: float = 10, f_hi: float = 24000) -> None:
    """Two-ear spatial metrics as one CSV (one column per metric)."""
    def arr(v):
        return np.full(GRID.shape, np.nan) if v is None else np.asarray(v, dtype=float)

    def sm_db(v):
        v = arr(v)
        return smooth_db(v, smoothing) if smoothing else v

    def sm_lin(v):
        v = arr(v)
        return smooth_linear(v, smoothing) if smoothing else v

    cols = [sm_db(crosstalk_l), sm_db(crosstalk_r), sm_db(match_db),
            sm_lin(match_phase_deg), sm_db(ild_db), sm_lin(itd_ms)]
    valid = np.zeros(GRID.shape, dtype=bool)
    for c in cols:
        valid |= np.isfinite(c)
    step = max(1, 96 // ppo_out)
    idx = np.arange(0, len(GRID), step)
    idx = idx[(GRID[idx] >= f_lo) & (GRID[idx] <= f_hi) & valid[idx]]
    rows = ["frequency,crosstalk_L_dB,crosstalk_R_dB,match_dB,match_phase_deg,ILD_dB,ITD_ms"]
    for i in idx:
        vals = ["" if not np.isfinite(c[i]) else f"{c[i]:.4f}" for c in cols]
        rows.append(f"{GRID[i]:.3f}," + ",".join(vals))
    Path(path).write_text("\n".join(rows) + "\n", encoding="utf-8")


def export_distortion_csv(path: str | Path, dist: dict[int, np.ndarray], thd: np.ndarray,
                          ppo_out: int = 24) -> None:
    step = max(1, 96 // ppo_out)
    idx = np.arange(0, len(GRID), step)
    idx = idx[np.isfinite(thd[idx])]
    ks = sorted(dist)
    head = "frequency,THD_percent," + ",".join(f"H{k}_percent" for k in ks)
    rows = [head]
    for i in idx:
        vals = [100 * thd[i]] + [100 * dist[k][i] for k in ks]
        rows.append(f"{GRID[i]:.3f}," + ",".join("" if not np.isfinite(v) else f"{v:.5f}" for v in vals))
    Path(path).write_text("\n".join(rows) + "\n", encoding="utf-8")


def export_ir_wav(path: str | Path, ir: np.ndarray, fs: int, peak: int,
                  pre_ms: float = 10.0, length_ms: float = 500.0) -> None:
    """Write the IR around its peak as 32-bit float WAV."""
    N = len(ir)
    pre = int(pre_ms * 1e-3 * fs)
    n = int(length_ms * 1e-3 * fs)
    idx = (np.arange(peak - pre, peak - pre + n)) % N
    wavfile.write(str(path), int(fs), ir[idx].astype(np.float32))
