"""Crash reporting for windowed builds (no console to show tracebacks)."""
from __future__ import annotations

import datetime as _dt
import os
import sys
import tempfile
import traceback
from pathlib import Path


def log_dir() -> Path:
    try:
        from .ui.paths import data_dir
        return data_dir()
    except Exception:
        return Path(tempfile.gettempdir())


def write_crash(text: str) -> Path | None:
    for d in (log_dir(), Path(tempfile.gettempdir())):
        try:
            p = d / "crash.log"
            with open(p, "a", encoding="utf-8") as f:
                f.write(f"===== {_dt.datetime.now().isoformat(timespec='seconds')} =====\n{text}\n")
            return p
        except Exception:
            continue
    return None


def show_fatal(text: str, path: Path | None) -> None:
    msg = f"IEM Measure でエラーが発生しました。\n\n{text[-1500:]}"
    if path:
        msg += f"\n\nログ: {path}"
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        return
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox
        if QApplication.instance() is not None:
            QMessageBox.critical(None, "IEM Measure", msg)
            return
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, msg, "IEM Measure", 0x10)
        except Exception:
            pass


def install_excepthook() -> None:
    """Log unhandled exceptions in Qt slots instead of losing them silently."""
    def hook(t, v, tb):
        text = "".join(traceback.format_exception(t, v, tb))
        if sys.stderr:
            sys.stderr.write(text)
        show_fatal(text, write_crash(text))
    sys.excepthook = hook


def run_guarded(fn) -> int:
    try:
        return fn()
    except SystemExit:
        raise
    except BaseException:
        text = traceback.format_exc()
        if sys.stderr:
            sys.stderr.write(text)
        show_fatal(text, write_crash(text))
        return 1
