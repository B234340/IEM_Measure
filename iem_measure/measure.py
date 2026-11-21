"""Measurement orchestration (UI independent)."""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field

import numpy as np

from .audio.backend import AudioConfig
from .dsp.analysis import WindowConfig, analyze, group_delay_ms
from .dsp.grid import GRID, value_at
from .dsp.impedance import analyze_impedance
from .dsp.spatial import band_median, pair_transfer, phase_difference_deg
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


@dataclass
class ImpedanceRequest:
    audio: AudioConfig
    sweep: SweepConfig
    window: WindowConfig
    channel: str = "L"                   # "L" or "R"
    name: str = ""
    series_ohm: float = 100.0            # resistor between the output and the IEM


@dataclass
class ImpedanceResult:
    trace: Trace
    warnings: list[str] = field(default_factory=list)
    peak_dbfs: float = -np.inf


@dataclass
class SpatialRequest:
    audio: AudioConfig
    sweep: SweepConfig
    window: WindowConfig
    name: str = ""
    sides: str = "LR"                    # "L", "R" or "LR"


@dataclass
class SpatialResult:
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


def run_impedance_measurement(backend, req: ImpedanceRequest) -> ImpedanceResult:
    """Measure the IEM impedance with a series resistor and two input channels.

    ``mic_channel`` measures the voltage across the IEM (load side) and
    ``ref_channel`` the voltage at the driver (source side).  The complex
    transfer H = V_load / V_ref is deconvolved from the sweep and converted to
    Z = R * H / (1 - H).
    """
    a = req.audio
    if a.ref_channel == a.mic_channel:
        raise RuntimeError("インピーダンス測定では負荷側と基準側に別の入力チャンネルを使ってください")
    fs = int(a.samplerate)
    sw = synced_sweep(req.sweep.f1, req.sweep.f2, req.sweep.duration, fs)
    pb = build_playback(sw, req.sweep)
    out_ch = a.out_left if req.channel == "L" else a.out_right
    rec = backend.playrec(pb.signal, a, out_ch, [a.mic_channel, a.ref_channel],
                          series_ohm=req.series_ohm)
    if rec.ndim == 1:
        rec = rec[:, None]
    if rec.shape[1] < 2:
        raise RuntimeError("インピーダンス測定には 2 チャンネルの入力が必要です")

    warnings = []
    load, ref = rec[:, 0], rec[:, 1]
    load_peak = float(np.max(np.abs(load))) if len(load) else 0.0
    ref_peak = float(np.max(np.abs(ref))) if len(ref) else 0.0
    peak_dbfs = 20 * np.log10(max(load_peak, 1e-10))
    if max(load_peak, ref_peak) >= 0.999:
        warnings.append("入力がクリップしています。出力レベルか入力ゲインを下げてください。")
    elif peak_dbfs < -50:
        warnings.append(f"負荷側の入力レベルが非常に低いです (ピーク {peak_dbfs:.1f} dBFS)。"
                        "直列抵抗と接続を確認してください。")
    if ref_peak < 1e-4:
        raise RuntimeError(f"基準入力 (ch{a.ref_channel}) に信号がありません。"
                           "ドライバ側から基準入力への接続と入力ゲインを確認してください。")

    y = average_periods(load, pb)
    x = average_periods(ref, pb)
    h = deconvolve(y, x, fs, sw.f1, sw.f2)
    ia = analyze_impedance(h, fs, sw.f1, sw.f2, req.window, req.series_ohm)

    meta = {
        "channel": req.channel,
        "quantity": "impedance",
        "date": _dt.datetime.now().isoformat(timespec="seconds"),
        "hostapi": a.hostapi, "in_device": a.in_device, "out_device": a.out_device,
        "samplerate": fs, "out_channel": out_ch,
        "load_channel": a.mic_channel, "ref_channel": a.ref_channel,
        "series_ohm": float(req.series_ohm),
        "sweep": req.sweep.to_dict(), "window": req.window.to_dict(),
        "f1": sw.f1, "f2": sw.f2, "rate_L": sw.rate_L,
        "unit": "Ω",
        "peak_index": ia.peak, "delay_ms": ia.delay_s * 1e3,
        "input_peak_dbfs": peak_dbfs,
        "ref_peak_dbfs": 20 * np.log10(max(ref_peak, 1e-10)),
    }
    tr = Trace(name=req.name or f"Z {req.channel}", mag_db=np.full(GRID.shape, np.nan),
               kind=KIND_MEAS, ir=h.astype(np.float32), fs=fs,
               impedance=ia.z_ohm, z_phase_deg=ia.z_phase_deg, meta=meta)
    return ImpedanceResult(trace=tr, warnings=warnings, peak_dbfs=peak_dbfs)


def run_spatial_measurement(backend, req: SpatialRequest) -> SpatialResult:
    """Two-ear crosstalk / L-R matching / center ILD-ITD.

    ``sides`` selects what is driven: ``"L"`` (left only), ``"R"`` (right only)
    or ``"LR"`` (left, right and both).  Single-side runs only yield the
    crosstalk from that driver; L/R matching and the center ILD/ITD need
    ``"LR"``.  Absolute levels cancel in every displayed quantity, so no
    loopback reference is needed (the second input is the right-ear mic).
    """
    a = req.audio
    sides = str(req.sides).upper()
    if sides not in ("L", "R", "LR"):
        raise ValueError("sides は L / R / LR のいずれかです")
    if a.mic_channel == a.ref_channel:
        raise RuntimeError("空間特性測定では左右のマイクに別の入力チャンネルを使ってください")
    if sides == "LR" and a.out_left == a.out_right:
        raise RuntimeError("空間特性測定では左右の出力チャンネルを分けてください")
    fs = int(a.samplerate)
    sw = synced_sweep(req.sweep.f1, req.sweep.f2, req.sweep.duration, fs)
    pb = build_playback(sw, req.sweep)
    x = np.zeros(pb.period)
    x[:len(sw.signal)] = pb.amplitude * sw.signal
    in_chs = [a.mic_channel, a.ref_channel]

    warnings: list[str] = []
    peaks: list[float] = []

    def run(out_ch, signal):
        rec = backend.playrec(signal, a, out_ch, in_chs, ear_mode=True)
        if rec.ndim == 1:
            rec = rec[:, None]
        if rec.shape[1] < 2:
            raise RuntimeError("空間特性測定には 2 チャンネルの入力が必要です")
        pk = float(np.max(np.abs(rec))) if rec.size else 0.0
        peaks.append(pk)
        if pk >= 0.999:
            warnings.append("入力がクリップしています。出力レベルか入力ゲインを下げてください。")
        y0 = average_periods(rec[:, 0], pb)
        y1 = average_periods(rec[:, 1], pb)
        return (deconvolve(y0, x, fs, sw.f1, sw.f2),
                deconvolve(y1, x, fs, sw.f1, sw.f2))

    def an(h):
        return analyze(h, fs, sw.f1, sw.f2, None, req.window, 0)

    an_ll = an_rl = an_lr = an_rr = None
    xt_l = xt_r = match_db = match_ph = ild = itd = None

    if "L" in sides:
        h_ll, h_rl = run(a.out_left, pb.signal)
        an_ll, an_rl = an(h_ll), an(h_rl)
        xt_l = an_rl.mag_db - an_ll.mag_db      # R ear / L drive, re L ear
    if "R" in sides:
        h_lr, h_rr = run(a.out_right, pb.signal)
        an_lr, an_rr = an(h_lr), an(h_rr)
        xt_r = an_lr.mag_db - an_rr.mag_db      # L ear / R drive, re R ear
    if sides == "LR":
        both = np.column_stack([pb.signal, pb.signal])
        h_lc, h_rc = run([a.out_left, a.out_right], both)
        (_, ph_lc), (_, ph_rc) = pair_transfer(h_lc, h_rc, fs, sw.f1, sw.f2, req.window)
        itd = group_delay_ms(phase_difference_deg(ph_lc, ph_rc))
        an_lc, an_rc = an(h_lc), an(h_rc)
        assert an_ll is not None and an_rr is not None
        match_db = an_ll.mag_db - an_rr.mag_db
        match_ph = phase_difference_deg(an_ll.phase_deg, an_rr.phase_deg)
        ild = an_lc.mag_db - an_rc.mag_db

    peak_dbfs = 20 * np.log10(max(max(peaks), 1e-10))
    if peak_dbfs < -50:
        warnings.append(f"入力レベルが非常に低いです (ピーク {peak_dbfs:.1f} dBFS)。"
                        "接続とゲインを確認してください。")

    def v1(arr):
        return value_at(arr, 1000.0) if arr is not None else None

    def med(arr, lo=100.0, hi=10000.0):
        return band_median(arr, lo, hi) if arr is not None else None

    meta = {
        "channel": sides,
        "sides": sides,
        "quantity": "spatial",
        "date": _dt.datetime.now().isoformat(timespec="seconds"),
        "hostapi": a.hostapi, "in_device": a.in_device, "out_device": a.out_device,
        "samplerate": fs, "out_left": a.out_left, "out_right": a.out_right,
        "left_mic": a.mic_channel, "right_mic": a.ref_channel,
        "sweep": req.sweep.to_dict(), "window": req.window.to_dict(),
        "f1": sw.f1, "f2": sw.f2, "rate_L": sw.rate_L,
        "xt_l_1k": v1(xt_l), "xt_r_1k": v1(xt_r),
        "xt_l_median": med(xt_l), "xt_r_median": med(xt_r),
        "match_db_1k": v1(match_db), "match_db_median": med(match_db),
        "match_phase_1k": v1(match_ph),
        "ild_1k": v1(ild), "ild_median": med(ild),
        "itd_median_ms": med(itd, 300.0, 3000.0) if itd is not None else None,
        "input_peak_dbfs": peak_dbfs,
        "unit": "dB",
    }
    tr = Trace(name=req.name or "空間特性", mag_db=np.full(GRID.shape, np.nan), kind=KIND_MEAS,
               crosstalk_l=xt_l, crosstalk_r=xt_r, match_db=match_db,
               match_phase_deg=match_ph, ild_db=ild, itd_ms=itd, meta=meta)
    return SpatialResult(trace=tr, warnings=list(dict.fromkeys(warnings)), peak_dbfs=peak_dbfs)


def _correct_dist(ratio: np.ndarray, cal: np.ndarray, k: int) -> np.ndarray:
    """Correct harmonic ratios for the mic response at f and k*f."""
    lg = np.log10(GRID)
    cal_kf = np.interp(lg + np.log10(k), lg, cal)
    return ratio * 10 ** (-(cal_kf - cal) / 20)


def reanalyze(trace: Trace, window: WindowConfig) -> None:
    """Recompute FR/phase/distortion of a measured trace with a new window."""
    if trace.ir is None or not trace.fs:
        raise ValueError("このトレースにはインパルス応答がありません")
    if trace.impedance is not None:
        _reanalyze_impedance(trace, window)
        return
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


def _reanalyze_impedance(trace: Trace, window: WindowConfig) -> None:
    m = trace.meta
    ia = analyze_impedance(trace.ir.astype(np.float64), trace.fs, m["f1"], m["f2"], window,
                           float(m.get("series_ohm", 100.0)))
    trace.impedance, trace.z_phase_deg = ia.z_ohm, ia.z_phase_deg
    m["window"] = window.to_dict()
    m["peak_index"] = ia.peak
    m["delay_ms"] = ia.delay_s * 1e3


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
