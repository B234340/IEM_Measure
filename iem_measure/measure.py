"""Measurement orchestration (UI independent)."""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field

import numpy as np

from .audio.backend import AudioConfig
from .dsp.analysis import WindowConfig, analyze
from .dsp.grid import GRID, value_at
from .dsp.sweep import (SweepConfig, average_periods, build_playback, deconvolve,
                        effective_f2, synced_sweep)
from .model import KIND_MEAS, Trace


@dataclass
class Calibration:
    spl_offset_db: float = 0.0           # dBFS(sine) -> dB SPL; 0 = show dBFS
    spl_calibrated: bool = False
    mic_cal: np.ndarray | None = None    # mic / coupler-mic response on GRID (subtracted)
    mic_cal_name: str = ""
    coupler_cal: np.ndarray | None = None
    coupler_cal_name: str = ""
    coupler_info: dict | None = None     # CouplerInfo.to_dict() (serial, sensitivity, ...)

    def total(self) -> np.ndarray | None:
        """Curve subtracted from measurements.

        The mic response is referenced to 0 dB at 1 kHz, the frequency at which
        the SPL offset is determined (94 dB calibrator / stated sensitivity),
        so applying it never shifts the calibrated level at 1 kHz.
        """
        parts = []
        if self.mic_cal is not None:
            ref = value_at(self.mic_cal, 1000.0)
            parts.append(self.mic_cal - (ref if np.isfinite(ref) else 0.0))
        if self.coupler_cal is not None:
            parts.append(self.coupler_cal)
        return np.sum(parts, axis=0) if parts else None

    @property
    def unit(self) -> str:
        return "dB SPL" if self.spl_calibrated else "dBFS"

    def copy(self) -> "Calibration":
        return Calibration(self.spl_offset_db, self.spl_calibrated, self.mic_cal, self.mic_cal_name,
                           self.coupler_cal, self.coupler_cal_name,
                           dict(self.coupler_info) if self.coupler_info else None)


@dataclass
class MeasureRequest:
    audio: AudioConfig
    sweep: SweepConfig
    window: WindowConfig
    calib: Calibration
    channel: str = "L"                   # "L" or "R"
    name: str = ""
    max_harmonic: int = 5


@dataclass
class MeasureResult:
    trace: Trace
    warnings: list[str] = field(default_factory=list)
    peak_dbfs: float = -np.inf


def run_measurement(backend, req: MeasureRequest) -> MeasureResult:
    a = req.audio
    fs = int(a.samplerate)
    sw = synced_sweep(req.sweep.f1, req.sweep.f2, req.sweep.duration, fs)
    pb = build_playback(sw, req.sweep)
    out_ch = a.out_left if req.channel == "L" else a.out_right
    in_chs = [a.mic_channel] + ([a.ref_channel] if a.ref_enabled else [])
    rec = backend.playrec(pb.signal, a, out_ch, in_chs)
    if rec.ndim == 1:
        rec = rec[:, None]

    warnings = []
    mic = rec[:, 0]
    peak = float(np.max(np.abs(mic))) if len(mic) else 0.0
    peak_dbfs = 20 * np.log10(max(peak, 1e-10))
    if peak >= 0.999:
        warnings.append("マイク入力がクリップしています。入力ゲインか出力レベルを下げてください。")
    elif peak_dbfs < -50:
        warnings.append(f"マイク入力レベルが非常に低いです (ピーク {peak_dbfs:.1f} dBFS)。"
                        "接続とゲインを確認してください。")

    y = average_periods(mic, pb)
    if a.ref_enabled:
        ref = rec[:, 1]
        if np.max(np.abs(ref)) < 1e-4:
            warnings.append("ループバック基準チャンネルに信号がありません。")
        # H = mic / loopback.  The loopback is assumed to carry the digital
        # output level (unity gain), so the level reference stays the same.
        x = average_periods(ref, pb)
        level_ref = 20 * np.log10(pb.amplitude)
    else:
        x = np.zeros(pb.period)
        x[:len(sw.signal)] = pb.amplitude * sw.signal
        level_ref = 20 * np.log10(pb.amplitude)

    h = deconvolve(y, x, fs, sw.f1, sw.f2)
    an = analyze(h, fs, sw.f1, sw.f2, sw.rate_L, req.window, req.max_harmonic)

    if not a.ref_enabled and an.peak > pb.period - int(req.window.post_ms * 1e-3 * fs):
        warnings.append("遅延が大きすぎます。後無音 (gap) を長くしてください。")

    cal = req.calib.total()
    gain_offset = level_ref + req.calib.spl_offset_db
    mag = an.mag_db + gain_offset
    dist = an.distortion
    if cal is not None:
        mag = mag - cal
        dist = {k: _correct_dist(v, cal, k) for k, v in dist.items()}

    meta = {
        "channel": req.channel,
        "date": _dt.datetime.now().isoformat(timespec="seconds"),
        "hostapi": a.hostapi, "in_device": a.in_device, "out_device": a.out_device,
        "samplerate": fs, "out_channel": out_ch, "mic_channel": a.mic_channel,
        "loopback": a.ref_enabled,
        "sweep": req.sweep.to_dict(), "window": req.window.to_dict(),
        "f1": sw.f1, "f2": sw.f2, "rate_L": sw.rate_L,
        "gain_offset_db": gain_offset, "unit": req.calib.unit,
        "spl_offset_db": req.calib.spl_offset_db,
        "mic_cal": req.calib.mic_cal_name, "coupler_cal": req.calib.coupler_cal_name,
        "coupler_serial": (req.calib.coupler_info or {}).get("serial", ""),
        "peak_index": an.peak, "delay_ms": an.delay_s * 1e3, "input_peak_dbfs": peak_dbfs,
        "max_harmonic": req.max_harmonic,
    }
    tr = Trace(name=req.name or f"測定 {req.channel}", mag_db=mag, kind=KIND_MEAS,
               phase_deg=an.phase_deg, distortion=dist, ir=h.astype(np.float32), fs=fs,
               cal_db=cal, meta=meta)
    return MeasureResult(trace=tr, warnings=warnings, peak_dbfs=peak_dbfs)


def _correct_dist(ratio: np.ndarray, cal: np.ndarray, k: int) -> np.ndarray:
    """Correct harmonic ratios for the mic response at f and k*f."""
    lg = np.log10(GRID)
    cal_kf = np.interp(lg + np.log10(k), lg, cal)
    return ratio * 10 ** (-(cal_kf - cal) / 20)


def reanalyze(trace: Trace, window: WindowConfig) -> None:
    """Recompute FR/phase/distortion of a measured trace with a new window."""
    if trace.ir is None or not trace.fs:
        raise ValueError("このトレースにはインパルス応答がありません")
    m = trace.meta
    an = analyze(trace.ir.astype(np.float64), trace.fs, m["f1"], m["f2"], m.get("rate_L"),
                 window, int(m.get("max_harmonic", 5)))
    mag = an.mag_db + m.get("gain_offset_db", 0.0)
    dist = an.distortion
    if trace.cal_db is not None:
        mag = mag - trace.cal_db
        dist = {k: _correct_dist(v, trace.cal_db, k) for k, v in dist.items()}
    trace.mag_db, trace.phase_deg, trace.distortion = mag, an.phase_deg, dist
    m["window"] = window.to_dict()
    m["peak_index"] = an.peak
    m["delay_ms"] = an.delay_s * 1e3


def measure_spl_offset(backend, audio: AudioConfig, ref_spl: float = 94.0,
                       seconds: float = 3.0) -> tuple[float, float]:
    """Record a 1 kHz calibrator; returns (offset dB, measured dBFS)."""
    from scipy import signal as ss
    rec = backend.record(seconds, audio, [audio.mic_channel])[:, 0]
    fs = audio.samplerate
    rec = rec[int(0.3 * fs):]  # skip start-up
    sos = ss.butter(4, [700, 1400], btype="band", fs=fs, output="sos")
    y = ss.sosfiltfilt(sos, rec)
    rms = float(np.sqrt(np.mean(y ** 2)))
    level = 20 * np.log10(max(rms * np.sqrt(2), 1e-10))  # sine-referred dBFS
    if level < -80:
        raise RuntimeError("校正器の信号が検出できません")
    return ref_spl - level, level


def default_f2(fs: int, f2: float) -> float:
    return effective_f2(f2, fs)
