import numpy as np
from scipy import signal as ss

from iem_measure.audio.backend import AudioConfig, TestSignal
from iem_measure.audio.simulated import SimulatedBackend, VirtualIEM, _peaking
from iem_measure.dsp.analysis import WindowConfig, analyze, thd_ratio
from iem_measure.dsp.curves import average_db, normalization_offset, smooth_db
from iem_measure.dsp.grid import GRID, bins_to_points, curve_to_grid, value_at
from iem_measure.dsp.sweep import SweepConfig, build_playback, deconvolve, synced_sweep
from iem_measure.measure import Calibration, MeasureRequest, run_measurement

FS = 48000


def _true_response(b, a, freqs):
    _, h = ss.freqz(b, a, worN=freqs, fs=FS)
    return 20 * np.log10(np.abs(h))


def _measure_filter(b, a, nonlin=None, duration=1.0, level=-6.0):
    sw = synced_sweep(10, 22000, duration, FS)
    cfg = SweepConfig(duration=duration, level_dbfs=level, pre_silence=0.1, gap=0.5)
    pb = build_playback(sw, cfg)
    x = pb.signal
    if nonlin:
        x = nonlin(x)
    y = ss.lfilter(b, a, x)
    seg = y[pb.pre:pb.pre + pb.period]
    ref = np.zeros(pb.period)
    ref[:len(sw.signal)] = pb.amplitude * sw.signal
    h = deconvolve(seg, ref, FS, sw.f1, sw.f2)
    return sw, h


def test_synced_sweep_properties():
    sw = synced_sweep(10, 22000, 2.0, FS)
    assert abs(sw.rate_L * sw.f1 - round(sw.rate_L * sw.f1)) < 1e-9
    assert abs(len(sw.signal) / FS - 2.0) < 0.4  # f1*L must be an integer
    assert np.max(np.abs(sw.signal)) <= 1.0
    assert sw.f2 <= 0.48 * FS


def test_frequency_response_matches_filter():
    b, a = _peaking(3000, 8.0, 1.5, FS)
    sw, h = _measure_filter(b, a)
    an = analyze(h, FS, sw.f1, sw.f2, sw.rate_L, WindowConfig())
    band = (GRID >= 30) & (GRID <= 18000)
    truth = _true_response(b, a, GRID[band])
    err = np.abs(an.mag_db[band] - truth)
    assert err.max() < 0.1, err.max()
    # phase of a min-phase peaking EQ is small; delay of 0 -> phase near truth
    _, hc = ss.freqz(b, a, worN=GRID[band], fs=FS)
    ph_err = np.abs(np.angle(np.exp(1j * (np.deg2rad(an.phase_deg[band]) - np.angle(hc))), deg=True))
    assert np.median(ph_err) < 2.0


def test_delay_is_found_and_removed():
    b = np.zeros(301); b[300] = 0.5
    sw, h = _measure_filter(b, [1.0])
    an = analyze(h, FS, sw.f1, sw.f2, sw.rate_L, WindowConfig())
    assert an.peak == 300
    band = (GRID >= 30) & (GRID <= 18000)
    assert np.abs(an.mag_db[band] - 20 * np.log10(0.5)).max() < 0.1
    hf = (GRID >= 100) & (GRID <= 18000)  # below ~100 Hz the 10 Hz band limit + pre-window shift phase
    assert np.nanmax(np.abs(an.phase_deg[hf])) < 1.0


def test_harmonic_distortion_levels():
    a2, a3 = 0.05, 0.02
    level = -6.0
    A = 10 ** (level / 20)
    sw, h = _measure_filter([1.0], [1.0], nonlin=lambda x: x + a2 * x ** 2 + a3 * x ** 3,
                            duration=2.0, level=level)
    an = analyze(h, FS, sw.f1, sw.f2, sw.rate_L, WindowConfig(post_ms=100), max_harmonic=4)
    # For x = A sin: 2nd harmonic amplitude = a2 A^2 / 2, 3rd = a3 A^3 / 4,
    # fundamental = A + 3 a3 A^3 / 4
    fund = A + 0.75 * a3 * A ** 3
    exp2 = (a2 * A ** 2 / 2) / fund
    exp3 = (a3 * A ** 3 / 4) / fund
    m = (GRID >= 100) & (GRID <= 2000)
    d2 = np.nanmedian(an.distortion[2][m])
    d3 = np.nanmedian(an.distortion[3][m])
    assert abs(20 * np.log10(d2 / exp2)) < 0.3, (d2, exp2)
    assert abs(20 * np.log10(d3 / exp3)) < 0.3, (d3, exp3)
    thd = thd_ratio(an.distortion)
    assert np.nanmedian(thd[m]) > d2


def test_bins_to_points_constant():
    f = np.arange(0, 24001, 0.5)
    p = np.ones_like(f) * 4.0
    v = bins_to_points(f, p, GRID[(GRID > 1) & (GRID < 20000)])
    assert np.allclose(v, 4.0)


def test_curve_to_grid_and_value_at():
    f = np.array([20, 1000, 20000.0])
    m = np.array([0, 10, 20.0])
    g = curve_to_grid(f, m)
    assert np.isnan(g[GRID < 19.9]).all()
    assert abs(value_at(g, 1000) - 10) < 1e-2
    assert abs(value_at(g, np.sqrt(20 * 1000)) - 5) < 1e-3  # linear in log f


def test_smoothing_preserves_flat_and_reduces_ripple():
    flat = np.where((GRID > 20) & (GRID < 20000), 3.0, np.nan)
    assert np.allclose(smooth_db(flat, 3)[np.isfinite(flat)], 3.0)
    rng = np.random.default_rng(1)
    noisy = flat + rng.normal(0, 1, len(GRID))
    sm = smooth_db(noisy, 6)
    ok = np.isfinite(flat)
    assert np.std(sm[ok]) < 0.5 * np.std(noisy[ok])
    assert np.isnan(sm[~ok]).all()


def test_normalization_and_average():
    c = np.where((GRID > 20) & (GRID < 20000), np.log2(GRID), np.nan)
    off = normalization_offset(c, "freq", 1000, level=0)
    assert abs(value_at(c + off, 1000)) < 1e-9
    avg = average_db([c, c + 2])
    assert abs(value_at(avg, 1000) - (np.log2(1000) + 1)) < 1e-6


def test_simulated_measurement_end_to_end():
    be = SimulatedBackend(seed=0)
    audio = AudioConfig(samplerate=FS)
    req = MeasureRequest(audio=audio, sweep=SweepConfig(duration=1.0, repeats=2, gap=0.5),
                         window=WindowConfig(), calib=Calibration(), channel="L", name="t")
    res = run_measurement(be, req)
    tr = res.trace
    iem = VirtualIEM(FS, 0)
    # small-signal truth: cascade of sections * gain
    band = (GRID >= 30) & (GRID <= 16000)
    H = np.ones(band.sum(), complex)
    for b, a in iem.sections:
        H *= ss.freqz(b, a, worN=GRID[band], fs=FS)[1]
    truth = 20 * np.log10(np.abs(H) * iem.gain) - 12.0  # level -12 dBFS
    err = tr.mag_db[band] - truth
    assert np.abs(err).max() < 0.3, np.abs(err).max()
    assert abs(tr.meta["delay_ms"] - 1789 / FS * 1e3) < 0.5
    assert not res.warnings, res.warnings
    assert 2 in tr.distortion and np.isfinite(tr.distortion[2][(GRID > 100) & (GRID < 1000)]).all()


def test_loopback_reference_removes_latency_dependence():
    be = SimulatedBackend(seed=0, latency=5000)
    audio = AudioConfig(samplerate=FS, ref_enabled=True, ref_channel=2)
    req = MeasureRequest(audio=audio, sweep=SweepConfig(duration=1.0, gap=0.5),
                         window=WindowConfig(), calib=Calibration(), channel="R")
    res = run_measurement(be, req)
    assert res.trace.meta["delay_ms"] < 0.5  # acoustic path only (virtual = 0)


def test_spl_offset_and_calibration_applied():
    be = SimulatedBackend(seed=0)
    audio = AudioConfig(samplerate=FS)
    cal = np.where(GRID > 5000, 3.0, 0.0)
    base = run_measurement(be, MeasureRequest(audio, SweepConfig(duration=1.0, gap=0.5),
                                              WindowConfig(), Calibration())).trace
    calt = run_measurement(be, MeasureRequest(audio, SweepConfig(duration=1.0, gap=0.5),
                                              WindowConfig(),
                                              Calibration(spl_offset_db=100, spl_calibrated=True,
                                                          mic_cal=cal))).trace
    d = calt.mag_db - base.mag_db
    assert abs(value_at(d, 1000) - 100) < 0.05
    assert abs(value_at(d, 10000) - 97) < 0.05


def test_pink_test_signal_level():
    g = TestSignal("pink", -12, FS)
    x = np.concatenate([g.block(4800) for _ in range(20)])
    rms_sine_ref = 20 * np.log10(np.sqrt(2 * np.mean(x ** 2)))
    assert -27 < rms_sine_ref < -21  # ~12 dB below the sine level
