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


def test_impedance_measurement_gui(app, tmp_path):
    from iem_measure.ui.main_window import MainWindow
    w = MainWindow()
    w.show()
    _wait(app, lambda: w.trace_list.list is not None)
    w.audio.ref_enabled = True
    w.audio.ref_channel = 2
    w.panel.mode.setCurrentIndex(w.panel.mode.findData("z"))
    assert w.panel.z_r.isVisibleTo(w.panel)
    w.panel.seatings.setValue(1)
    w.panel.length.setCurrentIndex(0)
    w.start_measurement()
    _wait(app, lambda: w._task is None and not w._queue and w._job is None)
    assert len(w.traces) == 2
    assert all(t.impedance is not None for t in w.traces)
    assert w.z_plot._specs and w.z_phase_plot._specs
    for i in range(w.smooth.count()):
        w.smooth.setCurrentIndex(i)
    w.fit_view()
    w.reset_x()
    w.project_path = str(tmp_path / "z.iemproj")
    assert w.save_project()
    w.dirty = False
    w.close()


def test_room_measurement_gui(app, tmp_path):
    from iem_measure.ui.main_window import MainWindow
    w = MainWindow()
    w.show()
    _wait(app, lambda: w.trace_list.list is not None)
    w.panel.mode.setCurrentIndex(w.panel.mode.findData("room"))
    assert w.panel.room_post.isVisibleTo(w.panel)
    w.panel.seatings.setValue(1)
    w.panel.length.setCurrentIndex(0)
    w.start_measurement()
    _wait(app, lambda: w._task is None and not w._queue and w._job is None)
    assert len(w.traces) == 2
    assert all(t.meta.get("purpose") == "room" for t in w.traces)
    assert w.tabs.currentIndex() == w.room_tab_index
    assert w.room_info.text() and w.room_decay_plot._specs
    w.room_mode.setCurrentIndex(w.room_mode.findData("spec"))
    app.processEvents()
    assert w.room_spec_plot._img.scene() is w.room_spec_plot.scene()
    assert w.room_spec_plot._rows.size > 0
    w.room_mode.setCurrentIndex(w.room_mode.findData("decay"))
    w.fit_view()
    w.project_path = str(tmp_path / "room.iemproj")
    assert w.save_project()
    w.dirty = False
    w.close()


def test_spatial_measurement_gui(app, tmp_path):
    from iem_measure.ui.main_window import MainWindow
    w = MainWindow()
    w.show()
    _wait(app, lambda: w.trace_list.list is not None)
    w.audio.ref_enabled = True
    w.audio.ref_channel = 2
    w.audio.out_left, w.audio.out_right = 1, 2
    w.panel.mode.setCurrentIndex(w.panel.mode.findData("spatial"))
    assert w.panel.spatial_hint.isVisibleTo(w.panel)
    assert all(b.isEnabled() for b in w.panel.ch_group.buttons())
    w.panel.ch_group.button(0).setChecked(True)  # L only
    w.panel.seatings.setValue(1)
    w.panel.length.setCurrentIndex(0)
    w.start_measurement()
    _wait(app, lambda: w._task is None and not w._queue and w._job is None)
    assert len(w.traces) == 1
    t = w.traces[0]
    assert t.crosstalk_l is not None and t.crosstalk_r is None
    assert t.match_db is None and t.ild_db is None and t.itd_ms is None
    assert t.meta.get("purpose") == "spatial" and t.meta.get("sides") == "L"
    assert w.tabs.currentIndex() == w.spatial_tab_index
    assert len(w.spatial_plot._specs) == 1
    for i in range(w.spatial_mode.count()):
        w.spatial_mode.setCurrentIndex(i)
    w.fit_view()
    w.reset_x()
    w.project_path = str(tmp_path / "spatial.iemproj")
    assert w.save_project()
    w.dirty = False
    w.close()


def test_transient_tab_gui(app, tmp_path):
    from iem_measure.ui.main_window import MainWindow
    w = MainWindow()
    w.show()
    _wait(app, lambda: w.trace_list.list is not None)
    w.panel.seatings.setValue(1)
    w.panel.length.setCurrentIndex(0)
    w.start_measurement()
    _wait(app, lambda: w._task is None and not w._queue and w._job is None)
    t = w.traces[-1]
    w.trace_list.select_id(t.id)
    w.tabs.setCurrentIndex(w.transient_tab_index)
    app.processEvents()
    assert w.transient_step_plot._specs
    assert "立ち上がり" in w.transient_metrics.text()
    for i in range(w.transient_range.count()):
        w.transient_range.setCurrentIndex(i)
        app.processEvents()
        assert w.transient_step_plot._specs
    w.transient_mode.setCurrentIndex(w.transient_mode.findData("csd"))
    app.processEvents()
    assert w.transient_spec_plot._rows.size > 0
    w.transient_mode.setCurrentIndex(w.transient_mode.findData("step"))
    app.processEvents()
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


def test_device_watcher_notifies_on_change(app, monkeypatch):
    """Plugging/unplugging a device while the app runs is reported to the GUI."""
    import iem_measure.ui.devicewatch as dw

    state = {"sig": 0, "results": [None, True]}     # first re-scan: busy, then: changed

    class FakeBackend:
        def refresh_devices(self):
            return state["results"].pop(0) if state["results"] else False

    monkeypatch.setattr(dw, "system_signature", lambda: state["sig"])
    w = dw.DeviceWatcher(FakeBackend(), interval=0.05)
    got = []
    w.changed.connect(lambda: got.append(1))
    w.start()
    try:
        import time
        time.sleep(0.2)                              # let the watcher take its baseline first
        state["sig"] = 1                             # a device appears
        _wait(app, lambda: got, timeout=5)
    finally:
        w.stop()
    assert got == [1] and not w.isRunning()


def test_abort_during_measurement_is_quiet(app, monkeypatch):
    """Pressing 中止 must end the job without an error dialog or a crash."""
    from PySide6.QtWidgets import QMessageBox
    shown = []
    for name in ("critical", "warning", "information"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: shown.append(a) or QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    from iem_measure.audio.backend import AbortedError
    from iem_measure.ui.main_window import MainWindow
    import iem_measure.ui.main_window as mw
    import threading

    started, release = threading.Event(), threading.Event()

    def slow(backend, req):
        started.set()
        release.wait(5)
        raise AbortedError("測定を中止しました")

    monkeypatch.setattr(mw, "run_measurement", slow)
    w = MainWindow()
    w.show()
    w.start_measurement()
    _wait(app, started.is_set, timeout=5)
    w.cancel_measurement()
    release.set()
    _wait(app, lambda: w._task is None and w._job is None, timeout=10)
    assert not shown
    assert w.panel.status.text() == "中止しました"
    w.close()


def test_closing_level_check_stops_auto_adjust(app):
    """Closing the dialog while the auto adjustment plays sweeps must stop them at once."""
    import threading
    import time
    from iem_measure.audio.backend import AbortedError, AudioConfig
    from iem_measure.ui.dialogs import LevelCheckDialog

    class Backend:
        def __init__(self):
            self.flag = threading.Event()
            self.calls = 0

        def abort(self):
            self.flag.set()

        def clear_abort(self):
            self.flag.clear()

        def playrec(self, sig, cfg, out, ins, **k):
            self.calls += 1
            if self.flag.wait(10):
                raise AbortedError("中止")
            return np.zeros((len(sig), 1))

    import numpy as np
    be = Backend()
    d = LevelCheckDialog(be, AudioConfig(), -20, duration=0.5)
    d.show()
    d._auto()
    _wait(app, lambda: be.calls == 1, timeout=5)
    t0 = time.time()
    d.reject()
    assert time.time() - t0 < 2.0
    assert not d._task.is_running() and be.calls == 1 and not be.flag.is_set()
    assert not d.auto_applied


def test_window_dialog_carries_min_snr(app):
    from iem_measure.dsp.analysis import WindowConfig
    from iem_measure.ui.dialogs import WindowDialog
    d = WindowDialog(WindowConfig(min_snr_db=12.0))
    assert d.value().min_snr_db == 12.0 and WindowConfig().min_snr_db == 10.0
