"""Settings / data locations.

Normally QSettings (registry on Windows, plist on macOS, ini on Linux) and the
platform app-data folder are used.  Both are redirected into one folder when

* the environment variable ``IEM_MEASURE_HOME`` is set (tests, custom setups), or
* a packaged build finds ``portable.txt`` next to its executable
  (portable zip) -> ``<exe folder>/data``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import QSettings, QStandardPaths


def _home() -> Path | None:
    h = os.environ.get("IEM_MEASURE_HOME")
    if h:
        return Path(h)
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if (exe_dir / "portable.txt").exists():
            return exe_dir / "data"
    return None


def settings() -> QSettings:
    h = _home()
    if h:
        h.mkdir(parents=True, exist_ok=True)
        return QSettings(str(h / "settings.ini"), QSettings.IniFormat)
    return QSettings("IEMMeasure", "IEMMeasure")


def data_dir() -> Path:
    h = _home()
    d = h if h else Path(QStandardPaths.writableLocation(QStandardPaths.AppDataLocation))
    d.mkdir(parents=True, exist_ok=True)
    return d
