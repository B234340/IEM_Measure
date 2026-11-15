"""Settings / data locations.

Normally QSettings (registry on Windows, plist on macOS, ini on Linux) and the
platform app-data folder are used.  Setting the environment variable
``IEM_MEASURE_HOME`` redirects both into that folder (portable mode, tests).
"""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QSettings, QStandardPaths


def _home() -> Path | None:
    h = os.environ.get("IEM_MEASURE_HOME")
    return Path(h) if h else None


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
