"""Metrological checks: the measurement chain against synthetic systems with a known truth.

Each test drives ``run_measurement`` through a fake backend whose response is
known analytically, so absolute level, magnitude, phase, distortion,
calibration and repeatability are verified quantitatively, not just "runs".
"""
import numpy as np
import pytest
from scipy import signal as ss

from iem_measure.audio.backend import AudioConfig
from iem_measure.dsp.analysis import WindowConfig
from iem_measure.dsp.grid import GRID, value_at
from iem_measure.dsp.sweep import SweepConfig
from iem_measure.measure import Calibration, MeasureRequest, measure_spl_offset, run_measurement

FS = 48000


class FakeSystem:
    """y = gain * sos( d + a2 d^2 + a3 d^3 ) + noise, d = x delayed.  Columns: [mic, loopback]."""

    def __init__(self, sos=None, delay=137, gain=1.0, a2=0.0, a3=0.0, noise_dbfs=None, ppm=0.0,
                 loop_gain=1.0, seed=0):
        self.sos = sos if sos is not None else np.array([[1, 0, 0, 1, 0, 0.0]])
        self.delay, self.gain, self.a2, self.a3 = delay, gain, a2, a3
        self.noise, self.ppm, self.loop_gain = noise_dbfs, ppm, loop_gain
        self.rng = np.random.default_rng(seed)

    def H(self, f):
        return self.gain * ss.sosfreqz(self.sos, worN=2 * np.pi * np.asarray(f) / FS)[1]

    def playrec(self, sig, cfg, out, ins, **k):
        x = np.asarray(sig, float)
        d = np.concatenate([np.zeros(self.delay), x])[:len(x)]
        y = self.gain * ss.sosfilt(self.sos, d + self.a2 * d ** 2 + self.a3 * d ** 3)
        if self.ppm:   # play and record clocks differ; mic AND loopback share the record clock
            t = np.arange(len(y)) * (1 + self.ppm * 1e-6)
            y = np.interp(t, np.arange(len(y)), y)
            d = np.interp(t, np.arange(len(d)), d)
        if self.noise is not None:
            y = y + 10 ** (self.noise / 20) * self.rng.standard_normal(len(y))
        return np.column_stack([y if c == cfg.mic_channel else self.loop_gain * d for c in ins])


def iem_like():
    sos = []
    for f0, q, g in ((2700, 2.0, 10), (8000, 4.0, 6)):
        w0, A = 2 * np.pi * f0 / FS, 10 ** (g / 40)
        al = np.sin(w0) / (2 * q)
        b = np.array([1 + al * A, -2 * np.cos(w0), 1 - al * A])
        a = np.array([1 + al / A, -2 * np.cos(w0), 1 - al / A])
        sos.append(np.r_[b / a[0], a / a[0]])
    hp = ss.butter(2, 100, "hp", fs=FS, output="sos")
    lp = ss.butter(4, 15000, "lp", fs=FS, output="sos")
    return np.vstack([np.array(sos), hp, lp])


def measure(system, level=-20.0, dur=2.0, loop=False, calib=None, win=None, reps=1):
    cfg = AudioConfig(samplerate=FS, ref_enabled=loop, ref_channel=2)
    req = MeasureRequest(cfg, SweepConfig(duration=dur, level_dbfs=level, repeats=reps),
                         win or WindowConfig(), calib or Calibration(), channel="L")
    return run_measurement(system, req)


def band(tr, lo=None, hi=None):
    lo = lo or tr.meta["f1"] * 2 ** (1 / 3)
    return np.isfinite(tr.mag_db) & (GRID >= lo) & (GRID <= (hi or tr.meta["f2"]))


def truth_db(system, f, level):
    return 20 * np.log10(np.abs(system.H(f))) + level


@pytest.mark.parametrize("loop", [False, True])
def test_absolute_level_is_dbfs_of_the_mic_signal(loop):
    """gain -20 dB driven at -20 dBFS -> -40 dBFS across the band, with or without loopback."""
    tr = measure(FakeSystem(gain=0.1), -20, loop=loop).trace
    assert value_at(tr.mag_db, 1000) == pytest.approx(-40.0, abs=0.005)
    e = tr.mag_db[band(tr)] + 40
    assert np.sqrt(np.mean(e ** 2)) < 0.02 and np.max(np.abs(e)) < 0.35   # worst: the last grid point at f2


def test_magnitude_accuracy_vs_analytic_response():
    s = FakeSystem(sos=iem_like(), gain=0.5)
    tr = measure(s, -20).trace
    b = band(tr)
    e = tr.mag_db[b] - truth_db(s, GRID[b], -20)
    assert np.sqrt(np.mean(e ** 2)) < 0.01
    inner = GRID[b] < 20000
    assert np.max(np.abs(e[inner])) < 0.05           # interior of the band
    assert np.max(np.abs(e)) < 0.15                  # last points before f2 (band-edge roll-off)


def test_phase_matches_analytic_after_removing_delay():
    s = FakeSystem(sos=iem_like(), gain=0.5)
    tr = measure(s, -20).trace
    b = band(tr, 200, 12000)
    d = np.unwrap(np.deg2rad(tr.phase_deg[b])) - np.unwrap(np.angle(s.H(GRID[b])))
    res = d - np.polyval(np.polyfit(GRID[b], d, 1), GRID[b])      # a pure delay is not an error
    assert np.degrees(np.max(np.abs(res))) < 0.5


def test_delay_does_not_change_the_result():
    s0 = FakeSystem(sos=iem_like(), gain=0.5, delay=0)
    ref = measure(s0, -20).trace.mag_db
    for delay in (137, 4801, 43200):    # 3 ms ... 0.9 s
        tr = measure(FakeSystem(sos=iem_like(), gain=0.5, delay=delay), -20).trace
        assert np.nanmax(np.abs(tr.mag_db - ref)) < 0.01


def test_harmonic_distortion_matches_polynomial_theory():
    """x + a2 x^2 + a3 x^3 with amplitude A: H2 = a2*A/2, H3 = a3*A^2/4, relative to the actual
    fundamental A*(1 + 3 a3 A^2/4) (the cubic term compresses it)."""
    A, a2, a3 = 10 ** (-6 / 20), 0.2, 0.4
    tr = measure(FakeSystem(a2=a2, a3=a3, delay=200), -6).trace
    fund = A * (1 + 0.75 * a3 * A ** 2)
    for k, amp in ((2, a2 * A ** 2 / 2), (3, a3 * A ** 3 / 4)):
        r = tr.distortion[k]
        m = np.isfinite(r) & (GRID >= 100) & (GRID <= 5000)
        assert np.nanmedian(r[m]) == pytest.approx(amp / fund, rel=0.02)
        assert np.nanmax(r[m]) / np.nanmin(r[m]) < 1.02          # flat, as a static nonlinearity must be


def test_repeatability_and_sync_averaging():
    """Noise-limited standard deviation falls as 1/sqrt(repeats)."""
    def sd(reps):
        runs = np.array([measure(FakeSystem(sos=iem_like(), gain=0.5, noise_dbfs=-50, seed=i), -20, reps=reps)
                         .trace.mag_db for i in range(10)])
        m = (GRID >= 200) & (GRID <= 15000)
        return np.median(np.nanstd(runs, axis=0)[m])
    s1, s4 = sd(1), sd(4)
    assert s1 < 0.1                                  # ~0.04 dB at 30 dB SNR (power-averaged over 1/96 oct)
    assert s4 / s1 == pytest.approx(0.5, abs=0.12)


def test_mic_calibration_sign_and_1khz_reference():
    """A mic that reads +3 dB at 5 kHz must be corrected by -3 dB there and 0 at 1 kHz."""
    mic = 3.0 * np.exp(-0.5 * (np.log2(GRID / 5000) / 0.5) ** 2)

    class Bump(FakeSystem):
        def playrec(self, *a, **k):
            y = super().playrec(*a, **k)
            f = np.fft.rfftfreq(len(y), 1 / FS)
            g = 10 ** (np.interp(np.log10(np.maximum(f, 1)), np.log10(GRID), mic) / 20)
            y[:, 0] = np.fft.irfft(np.fft.rfft(y[:, 0]) * g, len(y))
            return y

    s = FakeSystem(sos=iem_like(), gain=0.5)
    fixed = measure(Bump(sos=iem_like(), gain=0.5), -20, calib=Calibration(mic_cal=mic, mic_cal_name="m")).trace
    for f in (1000, 5000):
        assert value_at(fixed.mag_db, f) == pytest.approx(float(truth_db(s, np.array([f]), -20)[0]), abs=0.02)


def test_spl_offset_from_calibrator_tone():
    class Tone:
        def __init__(self, peak_dbfs, h2=0.0, noise=None):
            self.a, self.h2, self.n, self.rng = peak_dbfs, h2, noise, np.random.default_rng(0)

        def record(self, seconds, cfg, chs):
            t = np.arange(int(seconds * cfg.samplerate)) / cfg.samplerate
            x = 10 ** (self.a / 20) * (np.sin(2 * np.pi * 1000 * t) + self.h2 * np.sin(2 * np.pi * 2000 * t))
            if self.n is not None:
                x = x + 10 ** (self.n / 20) * self.rng.standard_normal(len(t))
            return x[:, None]

    for tone, tol in ((Tone(-20), 0.01), (Tone(-20, h2=0.05), 0.01), (Tone(-40, noise=-60), 0.02)):
        off, lv = measure_spl_offset(tone, AudioConfig(samplerate=FS), 94.0, 3.0)
        assert lv == pytest.approx(tone.a, abs=tol) and off == pytest.approx(94.0 - tone.a, abs=tol)


def test_shared_record_clock_removes_play_record_drift():
    """Without loopback a 20 ppm play/record clock difference corrupts the high band by dB;
    with the loopback recorded on the same clock it cancels."""
    s0 = FakeSystem(sos=iem_like(), gain=0.5)

    def rms_err(loop):
        tr = measure(FakeSystem(sos=iem_like(), gain=0.5, ppm=20), -20, loop=loop).trace
        b = band(tr, 100, 20000)
        return np.sqrt(np.mean((tr.mag_db[b] - truth_db(s0, GRID[b], -20)) ** 2))

    assert rms_err(False) > 0.5          # documents why one interface (one clock) is required
    assert rms_err(True) < 0.05


def test_loopback_gain_is_measured_not_assumed():
    """A loopback attenuated by 6 dB must not shift the absolute level (it is measured around 1 kHz)."""
    ref = measure(FakeSystem(sos=iem_like(), gain=0.1), -20, loop=True)
    att = measure(FakeSystem(sos=iem_like(), gain=0.1, loop_gain=0.5), -20, loop=True)
    d = (att.trace.mag_db - ref.trace.mag_db)[np.isfinite(ref.trace.mag_db)]
    assert np.max(np.abs(d)) < 0.01
    assert att.trace.meta["ref_gain_db"] == pytest.approx(-6.02, abs=0.05)
    assert any("ループバックの利得" in w for w in att.warnings) and not ref.warnings


def test_noise_is_removed_and_unreliable_bands_are_flagged():
    """-50 dBFS noise: the response power is noise-corrected (unbiased) and bins whose SNR is below
    the threshold (above the 15 kHz low-pass, where the signal vanishes) are not displayed."""
    s = FakeSystem(sos=iem_like(), gain=0.5)
    errs, snrs = [], []
    for seed in range(4):
        res = measure(FakeSystem(sos=iem_like(), gain=0.5, noise_dbfs=-50, seed=seed), -20)
        tr = res.trace
        ok = np.isfinite(tr.mag_db)
        errs.append((tr.mag_db - truth_db(s, GRID, -20))[ok])
        snrs.append(tr.snr_db[ok])
        # displayed => SNR >= 10 dB; everything with lower SNR is NaN
        assert np.nanmin(tr.snr_db[ok]) >= 10.0
        low = np.isfinite(tr.snr_db) & (tr.snr_db < 10.0)
        assert low.any() and not np.isfinite(tr.mag_db[low]).any()
        assert any("SNR" in w and "表示していません" in w for w in res.warnings)
    e, snr = np.concatenate(errs), np.concatenate(snrs)
    assert abs(np.mean(e)) < 0.05                         # unbiased (uncorrected: +0.2 .. +0.6 dB at 10-15 dB SNR)
    assert np.sqrt(np.mean(e[snr >= 30] ** 2)) < 0.15     # high-SNR points are essentially exact
    assert np.sqrt(np.mean(e ** 2)) < 0.5                 # statistical scatter of noisy points
    assert np.max(np.abs(e)) < 3.0


def test_noise_spectrum_prediction_matches_a_noise_only_recording():
    """The noise power predicted from the pre-sweep silence equals the power found in the windowed
    IR of a noise-only recording (the N/n factor of the buffer layout included), for 1 and 4 sweeps."""
    from scipy import fft as sfft
    from iem_measure.dsp.analysis import _segment, _spectrum, _window
    from iem_measure.dsp.grid import bins_to_points
    from iem_measure.dsp.sweep import average_periods, build_playback, deconvolve, synced_sweep
    from iem_measure.measure import noise_unit_spectrum
    pre, post = int(0.005 * FS), int(0.3 * FS)
    nfft = int(2 ** np.ceil(np.log2(max(pre + post, FS))))
    we = np.sum(_window(pre, post, 0.5) ** 2)
    for reps in (1, 4):
        s = FakeSystem(gain=0.0, noise_dbfs=-50, seed=reps)          # no signal at all: the IR is pure noise
        sw = synced_sweep(10, 22000, 2.0, FS)
        pb = build_playback(sw, SweepConfig(duration=2.0, level_dbfs=-20, repeats=reps))
        rec = s.playrec(pb.signal, AudioConfig(samplerate=FS), 1, [1])[:, 0]
        x = np.zeros(pb.period)
        x[:len(sw.signal)] = pb.amplitude * sw.signal
        h = deconvolve(average_periods(rec, pb), x, FS, 10, 22000)
        pred = noise_unit_spectrum(rec[int(0.1 * FS):pb.pre - int(0.02 * FS)], x, pb.period, FS, reps) * we
        acc = 0
        starts = range(0, int(0.9 * FS), 2000)                        # where noise exists at every frequency
        for st in starts:
            f, Hn = _spectrum(_segment(h, st + pre, pre, post, 0.5), pre, nfft, FS, f1=10.0)
            acc = acc + (Hn * np.conj(Hn)).real
        meas = bins_to_points(f, acc / len(starts), GRID)
        for lo, hi in ((30, 300), (300, 3000), (3000, 12000), (12000, 20000)):
            m = (GRID >= lo) & (GRID < hi)
            assert 10 * np.log10(np.mean(meas[m]) / np.mean(pred[m])) == pytest.approx(0.0, abs=1.2 if lo < 300 else 0.7), (reps, lo)  # few bins at LF: scatter


def test_snr_mask_can_be_disabled_and_survives_reanalysis():
    from iem_measure.measure import reanalyze
    tr = measure(FakeSystem(sos=iem_like(), gain=0.5, noise_dbfs=-50, seed=3), -20).trace
    n_on = np.isfinite(tr.mag_db).sum()
    reanalyze(tr, WindowConfig(min_snr_db=0.0))
    assert np.isfinite(tr.mag_db).sum() > n_on and tr.snr_db is not None
    reanalyze(tr, WindowConfig())
    assert np.isfinite(tr.mag_db).sum() == n_on


def test_clean_measurement_is_not_masked():
    tr = measure(FakeSystem(sos=iem_like(), gain=0.5), -20).trace
    b = band(tr)
    assert b.sum() > 600 and np.isfinite(tr.mag_db[b]).all()      # nothing hidden when SNR is high
    assert np.nanmin(tr.snr_db[b & (GRID < 12000)]) > 40


def test_different_input_and_output_devices_warn_about_clock_drift():
    def warns(in_dev, out_dev, loop=False):
        cfg = AudioConfig(samplerate=FS, hostapi="Windows WASAPI", in_device=in_dev, out_device=out_dev,
                          ref_enabled=loop, ref_channel=2)
        req = MeasureRequest(cfg, SweepConfig(duration=1.0), WindowConfig(), Calibration(), channel="L")
        return [w for w in run_measurement(FakeSystem(), req).warnings if "クロック" in w]

    assert not warns("マイク (3- USB Sound Device        )", "スピーカー (3- USB Sound Device        )")
    assert warns("マイク (3- USB Sound Device        )", "スピーカー (Realtek(R) Audio)")
    assert not warns("マイク (3- USB Sound Device        )", "スピーカー (Realtek(R) Audio)", loop=True)


def test_calibrator_reading_rejects_noise_and_instability():
    class Rec:
        def __init__(self, f=lambda t: 0 * t, noise=None, seed=0):
            self.f, self.n, self.rng = f, noise, np.random.default_rng(seed)

        def record(self, seconds, cfg, chs):
            t = np.arange(int(seconds * cfg.samplerate)) / cfg.samplerate
            x = self.f(t)
            if self.n is not None:
                x = x + 10 ** (self.n / 20) * self.rng.standard_normal(len(t))
            return x[:, None]

    from iem_measure.measure import measure_calibrator
    cfg = AudioConfig(samplerate=FS)
    tone = lambda a: (lambda t: 10 ** (a / 20) * np.sin(2 * np.pi * 1002.0 * t))
    r = measure_calibrator(Rec(tone(-30), noise=-50), cfg)
    assert r.level_dbfs == pytest.approx(-30, abs=0.02) and r.freq_hz == pytest.approx(1002, abs=1)
    assert r.snr_db == pytest.approx(17, abs=2)
    with pytest.raises(RuntimeError, match="ノイズに埋もれ"):
        measure_calibrator(Rec(tone(-50), noise=-40), cfg)
    drift = lambda t: 10 ** (-30 / 20) * (1 + 0.15 * t / 3) * np.sin(2 * np.pi * 1000 * t)
    with pytest.raises(RuntimeError, match="安定しません"):
        measure_calibrator(Rec(drift), cfg)
    with pytest.raises(RuntimeError, match="クリップ"):
        measure_calibrator(Rec(lambda t: np.clip(3 * np.sin(2 * np.pi * 1000 * t), -1, 1)), cfg)


def test_snr_is_saved_in_the_project(tmp_path):
    from iem_measure.model import load_project, save_project
    tr = measure(FakeSystem(sos=iem_like(), gain=0.5, noise_dbfs=-50, seed=3), -20).trace
    save_project(tmp_path / "p.iemproj", [tr])
    back = load_project(tmp_path / "p.iemproj")[0][0]
    assert np.allclose(back.snr_db, tr.snr_db, equal_nan=True)


def test_long_window_needed_for_sharp_low_frequency_resonance():
    """A 40 Hz, Q=8 resonance: the default 300 ms window keeps the peak within 0.4 dB; 50 ms loses 7 dB."""
    b_, a_ = ss.iirpeak(40, 8, fs=FS)
    s = FakeSystem(sos=ss.tf2sos(b_, a_))
    peaks = {}
    for post in (50, 300):
        tr = measure(s, -20, dur=4.0, win=WindowConfig(post_ms=post)).trace
        b = band(tr, 15, 200)
        peaks[post] = np.max(tr.mag_db[b]) - np.max(truth_db(s, GRID[b], -20))
    assert abs(peaks[300]) < 0.4 and peaks[50] < -5
