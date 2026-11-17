"""GUI smoke test in simulation mode (runs headless with QT_QPA_PLATFORM=offscreen)."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")


@pytest.fixture()
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("IEM_MEASURE_HOME", str(tmp_path / "home"))
    from PySide6.QtWidgets import QApplication
    a = QApplication.instance() or QApplication([])
    yield a


def _wait(app, cond, timeout=60.0):
    import time
    t0 = time.time()
    while not cond():
        app.processEvents()
        time.sleep(0.01)
        assert time.time() - t0 < timeout, "timeout"


def test_measure_reseat_average_save(app, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    from iem_measure.ui.main_window import MainWindow
    w = MainWindow()
    w.show()
    _wait(app, lambda: w.trace_list.list is not None)
    w.panel.seatings.setValue(2)
    w.panel.length.setCurrentIndex(0)
    w.start_measurement()
    _wait(app, lambda: w._task is None and not w._queue and w._job is None)
    names = [t.name for t in w.traces]
    assert names[-2:] == ["IEM L 平均 (2)", "IEM R 平均 (2)"]
    assert len(w.traces) == 6
    # every view mode renders without error
    for i in range(w.smooth.count()):
        w.smooth.setCurrentIndex(i)
    for i in range(w.norm.count()):
        w.norm.setCurrentIndex(i)
    for i in range(w.dist_mode.count()):
        w.dist_mode.setCurrentIndex(i)
    w.phase_mode.setCurrentIndex(1)
    w.ir_etc.setChecked(True)
    w._trace_action("set_target", [w.traces[-1].id])
    w.deviation.setChecked(True)
    w._trace_action("difference", [w.traces[-2].id, w.traces[-1].id])
    assert w.traces[-1].name.endswith("R 平均 (2)")
    w._trace_action("delete", [w.traces[0].id])
    assert len(w.traces) == 6
    w.project_path = str(tmp_path / "t.iemproj")
    assert w.save_project()
    w.dirty = False
    w.close()


def test_dialogs_construct(app):
    from iem_measure.audio.backend import AudioConfig
    from iem_measure.audio.simulated import SimulatedBackend
    from iem_measure.measure import Calibration
    from iem_measure.ui.dialogs import (AudioSettingsDialog, CalibrationDialog, LevelCheckDialog,
                                        WindowDialog)
    from iem_measure.dsp.analysis import WindowConfig
    sim = SimulatedBackend()
    cfg = AudioConfig()
    d = AudioSettingsDialog({"シミュレーション (デモ)": sim}, cfg, False, "")
    assert d.result_config().in_device
    lc = LevelCheckDialog(sim, cfg, -12)
    lc._start()
    lc._poll()
    assert lc.meters[0][1].text().startswith("ピーク")
    lc._stop()
    cd = CalibrationDialog(sim, cfg, Calibration(), {})
    cd._cal_done((114.0, -20.0))
    c, _ = cd.values()
    assert c.spl_calibrated and c.spl_offset_db == 114.0
    assert WindowDialog(WindowConfig()).value().post_ms == 300.0


def test_open_path_after_autosave_restore(app, tmp_path):
    """A project passed on the command line (file association) must win over the autosave."""
    import numpy as np
    from iem_measure.dsp.grid import GRID
    from iem_measure.model import Trace, save_project
    from iem_measure.ui.main_window import MainWindow
    p = tmp_path / "x.iemproj"
    save_project(p, [Trace(name="from-file", mag_db=np.zeros(len(GRID)))])
    w = MainWindow(open_path=str(p))
    _wait(app, lambda: w._open_path is None and w.traces)
    assert [t.name for t in w.traces] == ["from-file"]
    assert w.project_path == str(p)
    w.dirty = False
    w.close()


def test_portable_marker(tmp_path, monkeypatch):
    import sys
    from iem_measure.ui import paths
    monkeypatch.delenv("IEM_MEASURE_HOME", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "IEM_Measure.exe"))
    assert paths._home() is None
    (tmp_path / "portable.txt").write_text("x")
    assert paths._home() == tmp_path / "data"


def test_calibration_dialog_load_folder(app, tmp_path):
    from iem_measure.audio.backend import AudioConfig
    from iem_measure.audio.simulated import SimulatedBackend
    from iem_measure.measure import Calibration
    from iem_measure.ui.dialogs import CalibrationDialog
    lines = ["Freq      dB\tComment: \t"] + [f"\t{10 * 2 ** (i / 24):.5f}\t0.10000" for i in range(250)]
    (tmp_path / "999_per24.mic").write_bytes(("\r\n".join(lines) + "\r\n").encode())
    d = CalibrationDialog(SimulatedBackend(), AudioConfig(), Calibration(), {})
    cs = d.load_folder(str(tmp_path))
    assert cs.response_path.name == "999_per24.mic"
    c, paths = d.values()
    assert c.mic_cal_name == "999_per24.mic" and paths["folder"] == str(tmp_path)
    d.sens.setValue(26.9)
    d.fs_dbu.setValue(10.0)
    d._from_sensitivity()
    c, _ = d.values()
    assert c.spl_calibrated and abs(c.spl_offset_db - 133.19) < 0.01
