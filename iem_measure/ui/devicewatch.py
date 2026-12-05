"""Background watcher: notices audio devices being plugged in / removed while the app runs."""
from __future__ import annotations

import threading

from PySide6.QtCore import QThread, Signal

from ..audio.winfx import system_signature


class DeviceWatcher(QThread):
    """Polls a cheap system fingerprint; when it changes, re-scans PortAudio.

    PortAudio only lists the devices present at initialisation, so a re-scan
    (``backend.refresh_devices``) is needed to see new ones.  It is skipped while
    a stream is open and retried afterwards.  ``changed`` is emitted (from this
    thread, queued to the GUI) when the device list really differs.
    """

    changed = Signal()

    def __init__(self, backend, interval: float = 2.0, parent=None):
        super().__init__(parent)
        self.backend = backend
        self.interval = interval
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()
        self.wait(5000)

    def run(self) -> None:
        last = system_signature()
        unknown_ticks = 0
        pending = 0           # re-scans still to do (a new endpoint can appear a moment late)
        while not self._stop.wait(self.interval):
            try:
                sig = system_signature()
                if sig is None:             # no cheap fingerprint on this platform: re-scan every ~6 s
                    unknown_ticks += 1
                    if unknown_ticks % 3 == 0:
                        pending = max(pending, 1)
                elif sig != last:
                    last = sig
                    pending = 2
                if pending:
                    res = self.backend.refresh_devices()
                    if res is None:         # busy: try again next tick
                        continue
                    pending -= 1
                    if res:
                        self.changed.emit()
            except Exception:
                pending = 0
