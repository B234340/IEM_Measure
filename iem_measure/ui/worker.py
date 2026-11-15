"""Run blocking functions off the GUI thread."""
from __future__ import annotations

import traceback

from PySide6.QtCore import QObject, QThread, Signal


class _Worker(QObject):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs

    def run(self):
        try:
            self.done.emit(self.fn(*self.args, **self.kwargs))
        except Exception as e:  # report to the GUI
            traceback.print_exc()
            self.failed.emit(f"{type(e).__name__}: {e}")


class Task(QObject):
    """Keeps thread + worker alive until finished."""

    def __init__(self, fn, on_done, on_error, *args, parent=None, **kwargs):
        super().__init__(parent)
        self.thread = QThread()
        self.worker = _Worker(fn, *args, **kwargs)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.done.connect(on_done)
        self.worker.failed.connect(on_error)
        self.worker.done.connect(self._finish)
        self.worker.failed.connect(self._finish)
        self.thread.start()

    def _finish(self, *_):
        self.thread.quit()
        self.thread.wait()
        self.deleteLater()

    def is_running(self) -> bool:
        return self.thread.isRunning()
