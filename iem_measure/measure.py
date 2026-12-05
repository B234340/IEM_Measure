"""Measurement orchestration (UI independent)."""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field

import numpy as np

from .audio.backend import SIM_HOSTAPI, AudioConfig
from .audio.winfx import split_device_name
from .dsp.analysis import WindowConfig, analyze, group_delay_ms, harmonic_energy_db
from .dsp.grid import GRID, bins_to_points, value_at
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


def same_audio_device(a: AudioConfig) -> bool:
    """True when input and output are the same physical device (one clock), as far as names tell.

    On Windows the endpoints of one interface read "マイク (USB Sound Device)" / "スピーカー (USB Sound
    Device)": the part in parentheses is the shared device name.  The demo backend is always "same".
    """
    if a.hostapi == SIM_HOSTAPI or not a.in_device or not a.out_device or a.in_device == a.out_device:
        return True
    ni, no = split_device_name(a.in_device)[1], split_device_name(a.out_device)[1]
    return bool(ni) and ni.casefold() == no.casefold()


def noise_unit_spectrum(noise_rec: np.ndarray, x: np.ndarray, n_in: int, fs: int,
                        repeats: int = 1) -> np.ndarray | None:
    """Measurement noise in the windowed impulse response, per unit window energy (on GRID).

    ``noise_rec`` is a recording without signal (the silence before the first sweep).  Its PSD is
    propagated through the same deconvolution (divide by the excitation spectrum).  The noise exists
    only in the first ``n_in`` of the ``N`` IR samples (the recorded period), which gives the factor
    N/n that cancels the 1/N of the DFT normalisation, leaving ``PSD / |X|^2``.  Averaging
    ``repeats`` sweeps lowers it by that factor.  Verified against pure-noise recordings (±0.3 dB).
    """
    from scipy import fft as sfft, signal as ss
    if noise_rec is None or len(noise_rec) < 4096:
        return None
    N = sfft.next_fast_len(2 * max(n_in, len(x)), real=True)
    f, P = ss.welch(noise_rec - np.mean(noise_rec), fs, nperseg=4096, window="hann", scaling="density")
    sigma2 = P * fs / 2                                   # per-bin variance of white noise
    fN = sfft.rfftfreq(N, 1.0 / fs)
    X = sfft.rfft(x, N)
    Xp = (X * np.conj(X)).real
    eps = 1e-8 * Xp[(fN > 10) & (fN < 0.48 * fs)].max()   # the regularisation used by deconvolve()
    r = np.interp(fN, f, sigma2) * Xp / (Xp + eps) ** 2 / max(repeats, 1)
    return bins_to_points(fN, r, GRID)


def loopback_gain(x: np.ndarray, nominal: np.ndarray, fs: int, f1: float, f2: float) -> float:
    """Linear gain of the recorded loopback ``x`` against the nominal sweep, around 1 kHz.

    Magnitude-spectrum ratio (so latency does not matter), median over 300 Hz - 3 kHz clipped to
    the sweep band.  Returns 0 when the band has no signal.
    """
    n = len(x)
    X = np.abs(np.fft.rfft(x - np.mean(x)))
    Xn = np.abs(np.fft.rfft(nominal, n))
    f = np.fft.rfftfreq(n, 1 / fs)
    lo, hi = max(300.0, 2 * f1), min(3000.0, f2 / 2)
    m = (f >= lo) & (f <= hi) & (Xn > 0.05 * np.max(Xn[(f >= f1) & (f <= f2)]))
    return float(np.median(X[m] / Xn[m])) if m.any() else 0.0


def _ranges(freqs: np.ndarray, merge_oct: float = 1 / 3, max_parts: int = 3) -> str:
    """"15.1 kHz〜21.8 kHz, 20 Hz〜31 Hz" for the (sorted) frequencies of a log grid.

    Ranges closer than ``merge_oct`` are merged; only the ``max_parts`` widest are listed.
    """
    if len(freqs) == 0:
        return ""
    breaks = np.flatnonzero(np.diff(np.log2(freqs)) > merge_oct) + 1
    segs = [(seg[0], seg[-1]) for seg in np.split(freqs, breaks)]
    keep = sorted(sorted(segs, key=lambda r: -np.log2(r[1] / r[0]) if r[1] > r[0] else 0.0)[:max_parts])
    fmt = lambda v: f"{v / 1000:.1f} kHz" if v >= 1000 else f"{v:.0f} Hz"
    text = ", ".join(fmt(lo) if lo == hi else f"{fmt(lo)}〜{fmt(hi)}" for lo, hi in keep)
    return text + (" ほか" if len(segs) > max_parts else "")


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
    if not a.ref_enabled and not same_audio_device(a):
        warnings.append("入力と出力が別のオーディオデバイスです。再生と録音のクロックがずれると、"
                        "高域の特性が数 dB 狂います (20 ppm で約 2〜4 dB)。同じオーディオインターフェースを使うか、"
                        "ループバック基準を有効にしてください。")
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
        # The loopback is not necessarily unity gain.  H = mic/loopback is the response relative
        # to the loopback, so the absolute level must use the *measured* loopback amplitude, not
        # the nominal output level.  Like the mic calibration, the gain is referenced around 1 kHz.
        g = loopback_gain(x, pb.amplitude * sw.signal, fs, sw.f1, sw.f2)
        if g > 1e-3:
            level_ref = 20 * np.log10(pb.amplitude * g)
            if abs(20 * np.log10(g)) > 0.5:
                warnings.append(f"ループバックの利得が {20 * np.log10(g):+.1f} dB です。"
                                "実測した振幅で絶対レベルを補正しました。")
        else:
            level_ref = 20 * np.log10(pb.amplitude)
    else:
        x = np.zeros(pb.period)
        x[:len(sw.signal)] = pb.amplitude * sw.signal
        level_ref = 20 * np.log10(pb.amplitude)

    h = deconvolve(y, x, fs, sw.f1, sw.f2)
    noise_unit = noise_unit_spectrum(mic[int(0.1 * fs):max(pb.pre - int(0.02 * fs), 0)], x,
                                     len(y), fs, pb.repeats)
    an = analyze(h, fs, sw.f1, sw.f2, sw.rate_L, req.window, req.max_harmonic, noise_unit=noise_unit)

    if not a.ref_enabled and an.peak > pb.period - int(req.window.post_ms * 1e-3 * fs):
        warnings.append("遅延が大きすぎます。後無音 (gap) を長くしてください。")
    if an.snr_db is not None:
        lost = np.isfinite(an.snr_db) & ~np.isfinite(an.mag_db)
        if lost.any():
            warnings.append(f"SNR が {req.window.min_snr_db:g} dB 未満の帯域は表示していません: "
                            f"{_ranges(GRID[lost])}。出力レベルか入力ゲインを上げる、同期加算を増やす、"
                            "または背景ノイズを下げてください。")
    harm = harmonic_energy_db(h, fs, an.peak, sw.rate_L, max(req.max_harmonic, 5))
    worst = max(harm, key=harm.get) if harm else None
    if worst is not None and harm[worst] > 0.0:
        warnings.append(f"歪みが基本波より大きい異常な記録です ({worst} 次高調波の位置の成分が基本波より "
                        f"{harm[worst]:.0f} dB 大きい)。この結果は IEM の特性ではありません。"
                        "Windows のオーディオ拡張、マイク入力の過大入力、マイク/プリアンプの電源、"
                        "配線、入力レベルの不足 (ノイズ) を確認してください。")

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
        "harmonic_energy_db": {str(k): round(v, 1) for k, v in harm.items()},
        "snr_estimated": an.snr_db is not None,
        "ref_gain_db": float(20 * np.log10(g)) if a.ref_enabled and g > 1e-3 else None,
    }
    tr = Trace(name=req.name or f"測定 {req.channel}", mag_db=mag, kind=KIND_MEAS,
               phase_deg=an.phase_deg, distortion=dist, ir=h.astype(np.float32), fs=fs,
               cal_db=cal, snr_db=an.snr_db,
               noise_unit_db=None if noise_unit is None else 10 * np.log10(np.maximum(noise_unit, 1e-300)),
               meta=meta)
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
    noise_unit = None if trace.noise_unit_db is None else 10 ** (trace.noise_unit_db / 10)
    an = analyze(trace.ir.astype(np.float64), trace.fs, m["f1"], m["f2"], m.get("rate_L"),
                 window, int(m.get("max_harmonic", 5)), noise_unit=noise_unit)
    mag = an.mag_db + m.get("gain_offset_db", 0.0)
    dist = an.distortion
    if trace.cal_db is not None:
        mag = mag - trace.cal_db
        dist = {k: _correct_dist(v, trace.cal_db, k) for k, v in dist.items()}
    trace.mag_db, trace.phase_deg, trace.distortion = mag, an.phase_deg, dist
    trace.snr_db = an.snr_db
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


@dataclass
class CalibratorReading:
    offset_db: float      # ref SPL - level
    level_dbfs: float     # sine peak level of the tone
    freq_hz: float        # fitted tone frequency
    snr_db: float         # tone power / everything else
    spread_db: float      # max - min level over three equal parts of the recording


def fit_tone(rec: np.ndarray, fs: int, f_lo: float = 800.0, f_hi: float = 1250.0):
    """Least-squares sine fit around 1 kHz.  Returns (peak amplitude, freq, snr_db).

    The frequency comes from a windowed FFT peak (parabolic interpolation), the amplitude from an
    exact least-squares fit of a*sin + b*cos + c at that frequency.  Unlike a band-pass RMS the
    noise outside the tone does not bias the amplitude.
    """
    n = len(rec)
    w = np.hanning(n)
    X = np.abs(np.fft.rfft((rec - np.mean(rec)) * w))
    f = np.fft.rfftfreq(n, 1 / fs)
    m = np.flatnonzero((f >= f_lo) & (f <= f_hi))
    k = m[np.argmax(X[m])]
    f0 = f[k]
    if 0 < k < len(X) - 1:
        y0, y1, y2 = np.log(X[k - 1] + 1e-30), np.log(X[k] + 1e-30), np.log(X[k + 1] + 1e-30)
        d = y0 - 2 * y1 + y2
        if d != 0:
            f0 = (k + 0.5 * (y0 - y2) / d) * fs / n
    t = np.arange(n) / fs
    A = np.column_stack([np.sin(2 * np.pi * f0 * t), np.cos(2 * np.pi * f0 * t), np.ones(n)])
    coef, *_ = np.linalg.lstsq(A, rec, rcond=None)
    amp = float(np.hypot(coef[0], coef[1]))
    resid = rec - A @ coef
    snr = 10 * np.log10((amp ** 2 / 2) / max(float(np.mean(resid ** 2)), 1e-30))
    return amp, float(f0), float(snr)


def measure_calibrator(backend, audio: AudioConfig, ref_spl: float = 94.0, seconds: float = 3.0,
                       min_snr_db: float = 6.0, max_spread_db: float = 0.5) -> CalibratorReading:
    """Record a 1 kHz calibrator.  Refuses unusable readings instead of returning a wrong offset."""
    rec = backend.record(seconds, audio, [audio.mic_channel])[:, 0]
    fs = audio.samplerate
    rec = rec[int(0.3 * fs):]  # skip start-up
    if float(np.max(np.abs(rec))) >= 0.999:
        raise RuntimeError("校正器の信号がクリップしています。入力ゲインを下げてください")
    amp, f0, snr = fit_tone(rec, fs)
    level = 20 * np.log10(max(amp, 1e-10))      # sine-referred (peak) dBFS
    if level < -80:
        raise RuntimeError("校正器の信号が検出できません")
    if snr < min_snr_db:
        raise RuntimeError(f"校正器の音がノイズに埋もれています (SNR {snr:.1f} dB)。"
                           "カップラーへの装着と入力ゲインを確認してください")
    third = len(rec) // 3
    parts = [20 * np.log10(max(fit_tone(rec[i * third:(i + 1) * third], fs)[0], 1e-10)) for i in range(3)]
    spread = float(max(parts) - min(parts))
    if spread > max_spread_db:
        raise RuntimeError(f"校正器の読みが安定しません (3 区間で {spread:.2f} dB 変動)。"
                           "校正器をしっかり装着し直してください")
    return CalibratorReading(ref_spl - level, level, f0, snr, spread)


def measure_spl_offset(backend, audio: AudioConfig, ref_spl: float = 94.0,
                       seconds: float = 3.0) -> tuple[float, float]:
    """Record a 1 kHz calibrator; returns (offset dB, measured dBFS)."""
    r = measure_calibrator(backend, audio, ref_spl, seconds)
    return r.offset_db, r.level_dbfs


@dataclass
class AutoLevelResult:
    level_dbfs: float        # recommended output level (sine peak, dBFS)
    peak_dbfs: float         # mic peak measured at that level
    steps: list[tuple[float, float]]  # (output level, measured mic peak) per probe
    converged: bool
    note: str = ""


def auto_level(backend, audio: AudioConfig, channel: str = "L", f1: float = 20.0, f2: float = 20000.0,
               start_dbfs: float = -40.0, target_peak_dbfs: float = -9.0,
               max_out_dbfs: float = -3.0, min_out_dbfs: float = -70.0,
               tolerance_db: float = 1.5, max_steps: int = 7,
               progress=None, duration: float = 2.0) -> AutoLevelResult:
    """Automatically set the output level so the mic peak reaches ``target_peak_dbfs``.

    The probe uses the same sweep length as the real measurement (``duration``), because
    resonances ring up more under a slow sweep and the clip check sees the whole recording.
    A probe sweep is played and the mic peak is read; the chain is linear,
    so the next level is ``level + (target - peak)``.  The first probe starts at
    ``start_dbfs`` (low, to protect ears/drivers) and each step may raise the level
    by at most 20 dB.  Never exceeds ``max_out_dbfs`` and never accepts a clipped probe.
    """
    fs = int(audio.samplerate)
    sw = synced_sweep(f1, f2, duration, fs)
    out_ch = audio.out_left if channel == "L" else audio.out_right
    steps: list[tuple[float, float]] = []
    level = min(start_dbfs, max_out_dbfs)

    def probe(lv: float) -> float:
        pb = build_playback(sw, SweepConfig(f1=f1, f2=f2, duration=duration, level_dbfs=lv,
                                            repeats=1, pre_silence=0.3, gap=0.4))
        rec = backend.playrec(pb.signal, audio, out_ch, [audio.mic_channel])
        mic = rec[:, 0] if rec.ndim > 1 else rec
        pk = float(np.max(np.abs(mic))) if len(mic) else 0.0
        return 20 * np.log10(max(pk, 1e-10))

    for i in range(max_steps):
        if progress:
            progress(i + 1, level)
        pk = probe(level)
        steps.append((level, pk))
        if len(steps) >= 2:
            (l0, p0), (l1, p1) = steps[-2], steps[-1]
            # The chain is linear: a >=15 dB output step must move the mic peak by
            # about as much.  If it does not, the mic hears only noise/leakage.
            if l1 - l0 >= 15 and p1 - p0 < 0.3 * (l1 - l0) and p1 < -30:
                return AutoLevelResult(level, pk, steps, False,
                                       "出力を上げても入力が変化しません。マイクに信号が届いていません。"
                                       "出力先チャンネル (L/R)・IEM の装着・出力デバイスを確認してください。")
        if pk > -0.5:       # clipped: true level unknown, back off hard
            nxt = level - 12.0
        elif pk < -75:      # essentially no signal yet
            if level >= max_out_dbfs:
                return AutoLevelResult(level, pk, steps, False,
                                       "最大出力でもマイク入力が検出できません。接続とゲインを確認してください。")
            nxt = level + 20.0
        else:
            err = target_peak_dbfs - pk
            if abs(err) <= tolerance_db:
                return AutoLevelResult(level, pk, steps, True)
            nxt = level + min(err, 20.0)
        if nxt > max_out_dbfs:
            if level >= max_out_dbfs:
                if pk >= target_peak_dbfs - 4.0:
                    return AutoLevelResult(level, pk, steps, True,
                                           "出力上限に達しましたが、目標に近い入力が得られています。")
                return AutoLevelResult(level, pk, steps, False,
                                       f"出力 {max_out_dbfs:.0f} dBFS でも目標に届きません。"
                                       "インターフェースの入力ゲインを上げてください。")
            nxt = max_out_dbfs
        if nxt < min_out_dbfs:
            return AutoLevelResult(level, pk, steps, False,
                                   "出力を下げても入力が大きすぎます。入力ゲインを下げてください。")
        level = nxt
    # out of steps: report the last probe
    lv, pk = steps[-1]
    return AutoLevelResult(lv, pk, steps, False, "収束しませんでした。もう一度実行してください。")


def default_f2(fs: int, f2: float) -> float:
    return effective_f2(f2, fs)
