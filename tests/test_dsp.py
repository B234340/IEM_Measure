import numpy as np
from scipy import signal as ss

from iem_measure.audio.backend import AudioConfig, TestSignal
from iem_measure.audio.simulated import SimulatedBackend, VirtualIEM, _peaking
from iem_measure.dsp.analysis import WindowConfig, analyze, group_delay_ms, thd_ratio
from iem_measure.dsp.curves import average_db, normalization_offset, smooth_db
from iem_measure.dsp.grid import GRID, bins_to_points, curve_to_grid, value_at
from iem_measure.dsp.impedance import impedance_from_transfer
from iem_measure.dsp.room import analyze_room
from iem_measure.dsp.spatial import pair_transfer, phase_difference_deg
from iem_measure.dsp.sweep import SweepConfig, build_playback, deconvolve, synced_sweep
from iem_measure.dsp.transient import analyze_transient
from iem_measure.measure import (Calibration, ImpedanceRequest, MeasureRequest, SpatialRequest,
                                 run_impedance_measurement, run_measurement,
                                 run_spatial_measurement)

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
    truth = 20 * np.log10(np.abs(H) * iem.gain) + req.sweep.level_dbfs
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


def test_impedance_from_transfer_roundtrip():
    r = 100.0
    z = np.array([16 + 0j, 30 + 20j, 12 - 5j, 60 + 0j])
    mag, ph = impedance_from_transfer(z / (z + r), r)
    assert np.allclose(mag, np.abs(z), rtol=1e-9)
    assert np.allclose(ph, np.rad2deg(np.angle(z)), atol=1e-9)


def test_simulated_impedance_measurement():
    be = SimulatedBackend(seed=0)
    audio = AudioConfig(samplerate=FS, ref_enabled=True, ref_channel=2)
    req = ImpedanceRequest(audio=audio, sweep=SweepConfig(duration=1.0, gap=0.5),
                           window=WindowConfig(), channel="L", series_ohm=100.0, name="z")
    res = run_impedance_measurement(be, req)
    tr = res.trace
    band = (GRID >= 30) & (GRID <= 18000)
    z_true = VirtualIEM(FS, 0).impedance(GRID[band])
    rel = np.abs(tr.impedance[band] - np.abs(z_true)) / np.abs(z_true)
    assert np.nanmax(rel) < 0.01, np.nanmax(rel)
    ph_err = np.abs(np.rad2deg(np.angle(np.exp(
        1j * np.deg2rad(tr.z_phase_deg[band] - np.rad2deg(np.angle(z_true)))))))
    assert np.nanmedian(ph_err) < 1.0, np.nanmedian(ph_err)
    assert np.isfinite(tr.impedance).sum() > 0.8 * band.sum()
    assert tr.meta["series_ohm"] == 100.0 and tr.meta["quantity"] == "impedance"
    assert not res.warnings, res.warnings


def test_room_rt60_clarity_and_spectrogram():
    fs = 48000
    tau = 0.2
    m = int(4.0 * fs)  # 20 time constants: the tail is fully captured
    t = np.arange(m) / fs
    rng = np.random.default_rng(7)
    h = np.zeros(2 * m)  # trace layout: causal half + zero half
    h[0] = 5.0
    h[1:m] = rng.standard_normal(m - 1) * np.exp(-t[1:] / tau)

    ra = analyze_room(h, fs)
    rt = 60.0 * tau / (20.0 / np.log(10.0))  # energy decay of exp(-t/tau)
    assert abs(ra.broadband.rt60 - rt) / rt < 0.05, (ra.broadband.rt60, rt)
    assert ra.bands and all(abs(d.rt60 - rt) / rt < 0.1 for d in ra.bands.values())
    x = 2 * 0.05 / tau
    assert abs(ra.broadband.c50 - 10 * np.log10(np.exp(x) - 1)) < 0.2
    x = 2 * 0.08 / tau
    assert abs(ra.broadband.c80 - 10 * np.log10(np.exp(x) - 1)) < 0.2
    assert abs(ra.broadband.d50 - (1 - np.exp(-2 * 0.05 / tau))) < 0.02
    assert len(ra.broadband.time_ms) > len(h) // 2 * 0.9
    assert ra.spec_db.ndim == 2 and ra.spec_db.shape[1] > 20
    assert ra.spec_db.max() <= 0.0 and ra.spec_freq[-1] <= 20000.0


def test_room_silence_is_safe():
    ra = analyze_room(np.zeros(96000), 48000)
    assert not np.isfinite(ra.broadband.rt60)
    assert not np.isfinite(ra.broadband.c50)
    assert ra.spec_db.size == 0 or np.isfinite(ra.spec_db).all()


def test_pair_transfer_preserves_interaural_delay():
    fs = 48000
    n = 96000
    h1 = np.zeros(2 * n)
    h1[100] = 1.0
    h2 = np.zeros(2 * n)
    h2[130] = 1.0  # right ear 30 samples (= 0.625 ms) later
    (mag1, ph1), (mag2, ph2) = pair_transfer(h1, h2, fs, 10, 22000, WindowConfig())
    band = (GRID >= 100) & (GRID <= 5000)
    assert np.nanmax(np.abs(mag1[band] - mag2[band])) < 1e-6
    itd = group_delay_ms(phase_difference_deg(ph1, ph2))
    assert abs(np.median(itd[band]) - (-30 / fs * 1e3)) < 1e-3


def test_simulated_spatial_measurement():
    be = SimulatedBackend(seed=0)
    audio = AudioConfig(samplerate=FS, ref_enabled=True, ref_channel=2,
                        out_left=1, out_right=2)
    req = SpatialRequest(audio, SweepConfig(duration=1.0, gap=0.5), WindowConfig(), name="sp")
    res = run_spatial_measurement(be, req)
    t = res.trace
    band = (GRID >= 100) & (GRID <= 10000)
    assert abs(np.nanmedian(t.crosstalk_l[band]) + 30.0) < 1.0
    assert abs(np.nanmedian(t.crosstalk_r[band]) + 30.0) < 1.0
    assert abs(np.nanmedian(t.match_db[band])) < 1.0
    assert abs(np.nanmedian(t.ild_db[band])) < 1.0
    itd_band = (GRID >= 300) & (GRID <= 3000)
    assert abs(np.nanmedian(t.itd_ms[itd_band])) < 0.05
    assert t.meta["quantity"] == "spatial" and t.meta["channel"] == "LR"
    assert not res.warnings, res.warnings


def test_simulated_spatial_single_sides():
    be = SimulatedBackend(seed=1)
    audio = AudioConfig(samplerate=FS, ref_enabled=True, ref_channel=2,
                        out_left=1, out_right=2)
    band = (GRID >= 100) & (GRID <= 10000)
    left = run_spatial_measurement(
        be, SpatialRequest(audio, SweepConfig(duration=1.0, gap=0.5), WindowConfig(),
                           sides="L")).trace
    assert left.crosstalk_l is not None and left.crosstalk_r is None
    assert left.match_db is None and left.match_phase_deg is None
    assert left.ild_db is None and left.itd_ms is None
    assert abs(np.nanmedian(left.crosstalk_l[band]) + 30.0) < 1.0
    assert left.meta["sides"] == "L" and left.meta["channel"] == "L"

    right = run_spatial_measurement(
        be, SpatialRequest(audio, SweepConfig(duration=1.0, gap=0.5), WindowConfig(),
                           sides="R")).trace
    assert right.crosstalk_r is not None and right.crosstalk_l is None
    assert right.match_db is None and right.ild_db is None and right.itd_ms is None
    assert abs(np.nanmedian(right.crosstalk_r[band]) + 30.0) < 1.0
    assert right.meta["sides"] == "R"


def test_transient_analysis_step_and_csd():
    fs = 48000
    tau = 0.002
    n = int(0.05 * fs)
    t = np.arange(n) / fs
    h = np.cos(2 * np.pi * 1000 * t) * np.exp(-t / tau)  # 1 kHz ringing decay
    ra = analyze_transient(h, fs, peak=0, post_ms=20.0)
    assert abs(np.nanmax(ra.step) - 1.0) < 1e-9
    assert 0 <= ra.rise_ms < 1.0
    assert 0 <= ra.peak_ms < 1.0
    assert abs(ra.decay20_ms - 2.302585 * tau * 1e3) < 1.0
    assert abs(ra.decay40_ms - 4.60517 * tau * 1e3) < 1.0
    assert ra.spec_db.ndim == 2 and ra.spec_db.shape[1] > 5
    assert ra.spec_time_ms[0] < 0 < ra.spec_time_ms[-1]
    assert ra.spec_db.max() <= 0.0


def _ringing_ir(fs=48000, n=int(0.2 * 48000), tau=0.002):
    t = np.arange(n) / fs
    return np.cos(2 * np.pi * 1000 * t) * np.exp(-t / tau)


def test_transient_uses_peak_position():
    """A measured IR has its peak after the latency, not at index 0."""
    fs = 48000
    h0 = _ringing_ir(fs)
    delay = 1789
    hd = np.roll(h0, delay)
    a = analyze_transient(h0, fs, peak=0, post_ms=20.0)
    b = analyze_transient(hd, fs, peak=delay, post_ms=20.0)
    c = analyze_transient(hd, fs, post_ms=20.0)  # peak found automatically
    for r in (b, c):
        assert np.allclose(r.step, a.step, atol=1e-9)
        assert abs(r.rise_ms - a.rise_ms) < 1e-9 and abs(r.peak_ms - a.peak_ms) < 1e-9
        assert abs(r.decay20_ms - a.decay20_ms) < 1e-9
        assert np.allclose(r.spec_db, a.spec_db, atol=1e-6)
    # the CSD is loudest in the frame that contains the direct sound
    j = np.unravel_index(np.argmax(b.spec_db), b.spec_db.shape)[1]
    assert b.spec_time_ms[j] <= 0.0


def test_transient_inverted_polarity():
    fs = 48000
    h = np.roll(_ringing_ir(fs), 500)
    a = analyze_transient(h, fs, peak=500, post_ms=20.0)
    b = analyze_transient(-h, fs, peak=500, post_ms=20.0)
    assert abs(np.nanmin(b.step) + 1.0) < 1e-9  # negative step, -100 %
    assert np.allclose(b.step, -a.step, atol=1e-9)
    assert abs(b.rise_ms - a.rise_ms) < 1e-9 and abs(b.peak_ms - a.peak_ms) < 1e-9


def test_transient_ignores_pre_ringing():
    """Band-limit pre-ringing before the peak must not tilt the step or floor the envelope."""
    fs = 48000
    peak = 1000
    h = np.roll(_ringing_ir(fs), peak)
    pre = 0.03 * (-1.0) ** np.arange(48)  # Nyquist pre-ringing, odd net sum
    pre[-1] += 0.01
    hp = h.copy()
    hp[peak - 48:peak] += pre
    a = analyze_transient(h, fs, peak=peak, post_ms=20.0)
    b = analyze_transient(hp, fs, peak=peak, post_ms=20.0)
    after = a.time_ms >= 0
    assert np.nanmax(np.abs(b.step[after] - a.step[after])) < 0.02
    assert np.isfinite(b.decay40_ms) and abs(b.decay40_ms - a.decay40_ms) < 0.5


def test_transient_on_simulated_measurement():
    be = SimulatedBackend(seed=0)
    tr = run_measurement(be, MeasureRequest(AudioConfig(samplerate=FS), SweepConfig(duration=1.0, gap=0.5),
                                            WindowConfig(), Calibration())).trace
    peak = int(tr.meta["peak_index"])
    assert peak > 100  # latency: the peak is far from index 0
    for post in (5.0, 20.0, 50.0):
        ra = analyze_transient(tr.ir.astype(float), tr.fs, peak=peak, post_ms=post)
        assert 0 < ra.rise_ms < 0.5 and 0 <= ra.peak_ms < 0.5
        assert 0 < ra.decay20_ms < ra.decay40_ms < 5.0
        j = np.unravel_index(np.argmax(ra.spec_db), ra.spec_db.shape)[1]
        assert ra.spec_time_ms[j] <= 0.0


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


def test_auto_level_reaches_target():
    from iem_measure.audio.backend import AudioConfig
    from iem_measure.audio.simulated import SimulatedBackend
    from iem_measure.measure import auto_level
    sim = SimulatedBackend()
    cfg = AudioConfig()
    res = auto_level(sim, cfg, "L", start_dbfs=-50.0, target_peak_dbfs=-9.0)
    assert res.converged, res.note
    assert abs(res.peak_dbfs - (-9.0)) <= 1.0
    assert res.level_dbfs <= -3.0


def test_auto_level_detects_no_signal():
    import numpy as np
    from iem_measure.audio.backend import AudioConfig
    from iem_measure.measure import auto_level

    class Deaf:
        def playrec(self, sig, cfg, out, ins, **k):
            return 1e-3 * np.random.default_rng(0).standard_normal((len(sig), len(ins)))

    res = auto_level(Deaf(), AudioConfig(), "L", start_dbfs=-40.0)
    assert not res.converged and "届いていません" in res.note


def test_distortion_dominated_recording_is_flagged():
    """A chain whose output is mostly 3rd harmonic (e.g. an overdriven or
    unpowered mic preamp) must not be reported as a normal response."""
    import numpy as np
    from iem_measure.audio.backend import AudioConfig
    from iem_measure.audio.simulated import SimulatedBackend
    from iem_measure.dsp.analysis import WindowConfig
    from iem_measure.dsp.sweep import SweepConfig
    from iem_measure.measure import Calibration, MeasureRequest, run_measurement

    def req():
        return MeasureRequest(AudioConfig(samplerate=FS), SweepConfig(duration=1.0, gap=0.5),
                              WindowConfig(), Calibration(), channel="L")

    good = run_measurement(SimulatedBackend(seed=0), req())
    assert not any("歪みが基本波" in w for w in good.warnings)
    assert max(good.trace.meta["harmonic_energy_db"].values()) < -20

    class Cubic:
        def playrec(self, sig, cfg, out, ins, **k):
            x = sig / max(np.max(np.abs(sig)), 1e-9)
            y = 0.02 * x + 0.5 * (4 * x ** 3 - 3 * x)   # T3: pure 3rd harmonic of a sine
            return np.pad(y, (100, 0))[:len(sig), None] * np.ones((1, len(ins)))

    bad = run_measurement(Cubic(), req())
    assert any("歪みが基本波" in w for w in bad.warnings)
