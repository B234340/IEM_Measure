"""Application entry point."""
from __future__ import annotations

import os
import sys


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    from PySide6.QtWidgets import QApplication

    from .ui.paths import settings as app_settings

    # ASIO must be selected before sounddevice/PortAudio is loaded.
    settings = app_settings()
    asio = str(settings.value("asio", "false")).lower() in ("true", "1")
    if asio and sys.platform == "win32":
        os.environ["SD_ENABLE_ASIO"] = "1"

    from . import APP_NAME
    from .ui.main_window import MainWindow
    from .ui.theme import THEMES, apply_theme, default_font

    app = QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("IEMMeasure")
    f = default_font()
    if f is not None:
        app.setFont(f)
    apply_theme(app, THEMES.get(settings.value("theme", "dark"), THEMES["dark"]))
    w = MainWindow(asio_enabled=asio)
    w.show()
    if "--selftest" in argv:
        return _selftest(app, w)
    for a in argv[1:]:
        if a.endswith(".iemproj"):
            w.open_project(a)
    return app.exec()


def _selftest(app, w) -> int:
    """Simulated measurement through the full GUI path; exit code 0 on success.

    Used to verify packaged builds:  IEM_Measure.exe --selftest
    """
    import time

    from .audio.backend import SIM_HOSTAPI
    from .audio.backend import AudioConfig
    from .audio.simulated import SIM_IN, SIM_OUT

    saved_audio = AudioConfig.from_dict(w.audio.to_dict())
    w.audio.hostapi, w.audio.in_device, w.audio.out_device = SIM_HOSTAPI, SIM_IN, SIM_OUT
    w.panel.length.setCurrentIndex(0)
    w.panel.seatings.setValue(1)
    n0 = len(w.traces)
    w.start_measurement()
    t0 = time.time()
    while (w._task is not None or w._queue or w._job is not None) and time.time() - t0 < 60:
        app.processEvents()
        time.sleep(0.01)
    ok = len(w.traces) - n0 == len(w.panel.job().channels)
    msg = f"selftest {'OK' if ok else 'FAILED'}: {len(w.traces) - n0} traces"
    print(msg, flush=True)
    try:
        from .ui.paths import data_dir
        (data_dir() / "selftest.log").write_text(msg + "\n", encoding="utf-8")
    except Exception:
        pass
    w.dirty = False
    w.traces = w.traces[:n0]
    w.audio = saved_audio  # do not persist the simulated device
    w.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
