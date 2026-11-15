"""Application entry point."""
from __future__ import annotations

import os
import sys


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    # ASIO must be selected before sounddevice/PortAudio is loaded.
    settings = QSettings("IEMMeasure", "IEMMeasure")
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
    for a in argv[1:]:
        if a.endswith(".iemproj"):
            w.open_project(a)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
