import numpy as np

from iem_measure.audio.backend import AudioConfig
from iem_measure.audio.simulated import SimulatedBackend
from iem_measure.dsp.analysis import WindowConfig, thd_ratio
from iem_measure.dsp.grid import GRID, value_at
from iem_measure.dsp.sweep import SweepConfig
from iem_measure.fileio import (export_csv, export_distortion_csv, export_ir_wav, export_rew_text,
                                load_calibration, load_curve_on_grid, read_curve_text)
from iem_measure.measure import Calibration, MeasureRequest, reanalyze, run_measurement
from iem_measure.model import load_project, save_project


def _measure():
    be = SimulatedBackend(seed=3)
    req = MeasureRequest(AudioConfig(), SweepConfig(duration=1.0, gap=0.5), WindowConfig(), Calibration())
    return run_measurement(be, req).trace


def test_read_formats(tmp_path):
    rew = tmp_path / "rew.txt"
    rew.write_text("* Measurement data measured by REW V5.31\n* Freq(Hz) SPL(dB) Phase(degrees)\n"
                   "20.000 80.1 10.0\n1000.000 90.0 -20.0\n20000.0 85.0 30.0\n")
    f, m, p = read_curve_text(rew)
    assert list(f) == [20, 1000, 20000] and p is not None
    csv = tmp_path / "a.csv"
    csv.write_text("frequency,raw\n20,1.5\n20000,-2.5\n")
    f, m, p = read_curve_text(csv)
    assert list(m) == [1.5, -2.5] and p is None
    cal = tmp_path / "umik.txt"
    cal.write_text('"Sens Factor =-1.23dB, SERNO: 7000000"\n10.0\t-1.0\n1000\t0.0\n20000\t2.0\n')
    c = load_calibration(cal)
    assert abs(value_at(c, 1000)) < 0.02
    assert abs(c[0] + 1.0) < 0.01 and abs(c[-1] - 2.0) < 0.01  # held beyond range (grid != file points)
    eu = tmp_path / "eu.csv"
    eu.write_text("Hz;dB\n100,5;1,25\n1000;2,5\n")
    f, m, _ = read_curve_text(eu)
    assert f[0] == 100.5 and m[0] == 1.25


def test_export_roundtrip(tmp_path):
    t = _measure()
    p = tmp_path / "x.txt"
    export_rew_text(p, t.name, t.mag_db, t.phase_deg, smoothing=0, ppo_out=96, f_lo=20, f_hi=20000)
    mag, phase = load_curve_on_grid(p)
    band = (GRID >= 25) & (GRID <= 19000)
    assert np.nanmax(np.abs(mag[band] - t.mag_db[band])) < 0.01
    ph_err = np.angle(np.exp(1j * np.deg2rad(phase[band] - t.phase_deg[band])), deg=True)
    assert np.nanmax(np.abs(ph_err)) < 1.0
    c = tmp_path / "x.csv"
    export_csv(c, t.mag_db, smoothing=12)
    assert c.read_text().startswith("frequency,raw\n")
    d = tmp_path / "thd.csv"
    export_distortion_csv(d, t.distortion, thd_ratio(t.distortion))
    assert d.read_text().splitlines()[0].startswith("frequency,THD_percent,H2_percent")
    w = tmp_path / "ir.wav"
    export_ir_wav(w, t.ir.astype(float), t.fs, t.meta["peak_index"])
    assert w.stat().st_size > 1000


def test_project_roundtrip_and_reanalyze(tmp_path):
    t = _measure()
    t.offset_db = 1.5
    p = tmp_path / "p.iemproj"
    save_project(p, [t], {"smoothing": 6})
    (t2,), view = load_project(p)
    assert view["smoothing"] == 6
    assert t2.name == t.name and t2.offset_db == 1.5
    assert np.allclose(t2.mag_db, t.mag_db, equal_nan=True)
    assert set(t2.distortion) == set(t.distortion)
    assert t2.ir.dtype == np.float32 and t2.meta["delay_ms"] == t.meta["delay_ms"]
    before = t2.mag_db.copy()
    reanalyze(t2, WindowConfig(pre_ms=5, post_ms=300, taper=0.5))
    band = (GRID >= 30) & (GRID <= 18000)
    assert np.nanmax(np.abs(t2.mag_db[band] - before[band])) < 1e-6  # same window -> same result
    reanalyze(t2, WindowConfig(pre_ms=5, post_ms=20, taper=0.5))
    hf = (GRID >= 500) & (GRID <= 18000)
    assert np.nanmax(np.abs(t2.mag_db[hf] - before[hf])) < 0.5  # short window: HF unchanged-ish
