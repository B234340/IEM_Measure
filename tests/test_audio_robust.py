"""Windows enhancement detection, device re-scan and safe measurement abort."""
import threading
import time

import numpy as np
import pytest

from iem_measure.audio import winfx
from iem_measure.audio.backend import AbortedError, AudioConfig, SoundDeviceBackend

ENTRIES = [
    {"id": "a", "state": 1, "desc": "マイク", "iface": "USB Sound Device        ", "disabled": True},
    {"id": "b", "state": 1, "desc": "ライン", "iface": "USB Sound Device        ", "disabled": False},
    {"id": "c", "state": 1, "desc": "スピーカー", "iface": "Realtek(R) Audio", "disabled": False},
    {"id": "d", "state": 4, "desc": "マイク", "iface": "Old Mic", "disabled": False},
    {"id": "e", "state": 1, "desc": "Microphone Array", "iface": "AMD Audio Device", "disabled": False},
]


def test_split_device_name():
    assert winfx.split_device_name("マイク (3- USB Sound Device        )") == ("マイク", "USB Sound Device")
    assert winfx.split_device_name("スピーカー (Realtek(R) Audio)") == ("スピーカー", "Realtek(R) Audio")
    assert winfx.split_device_name("マイク (3- USB Sound Device") == ("マイク", "USB Sound Device")  # MME, truncated
    assert winfx.split_device_name("Default") == ("Default", "")


def test_match_endpoint():
    m = winfx.match_endpoint("マイク (3- USB Sound Device        )", ENTRIES)
    assert m["id"] == "a" and m["disabled"]
    assert winfx.match_endpoint("ライン (USB Sound Device)", ENTRIES)["id"] == "b"
    assert winfx.match_endpoint("スピーカー (Realtek(R) Audio)", ENTRIES)["id"] == "c"
    assert winfx.match_endpoint("ライン (3- USB Sound Dev", ENTRIES)["id"] == "b"      # truncated iface
    assert winfx.match_endpoint("マイク (Old Mic)", ENTRIES) is None     # inactive endpoint
    assert winfx.match_endpoint("Nothing (Else)", ENTRIES) is None


def test_enhancement_warnings(monkeypatch):
    monkeypatch.setattr(winfx.sys, "platform", "win32")
    monkeypatch.setattr(winfx, "_endpoints", lambda kind: ENTRIES)
    # input "ライン" has enhancements on; shared mode -> warn
    w = winfx.enhancement_warnings("Windows WASAPI", "ライン (USB Sound Device)", "スピーカー (Realtek(R) Audio)", False)
    assert w and "入力" in w[0] and "出力" in w[0]
    # exclusive mode bypasses -> no warning; ASIO is not affected either
    assert not winfx.enhancement_warnings("Windows WASAPI", "ライン (USB Sound Device)", "x", True)
    assert not winfx.enhancement_warnings("ASIO", "ライン (USB Sound Device)", "x", False)
    # disabled input, unknown output -> nothing to report
    assert not winfx.enhancement_warnings("Windows WASAPI", "マイク (USB Sound Device)", "x (y)", False)


def test_no_warning_off_windows(monkeypatch):
    monkeypatch.setattr(winfx.sys, "platform", "linux")
    assert not winfx.enhancement_warnings("Windows WASAPI", "ライン (USB Sound Device)", "x", False)


class _FakeStream:
    def __init__(self):
        self.active = True
        self.closed = 0

    def stop(self):
        self.active = False

    def close(self):
        self.closed += 1


class _FakeSD:
    """Just enough of sounddevice to drive playrec/_wait_stream."""

    def __init__(self, seconds):
        self.stream = None
        self.seconds = seconds
        self.stops = 0
        self.stop_threads = set()

    def get_stream(self):
        if self.stream is None:
            raise RuntimeError("no stream")
        return self.stream

    def playrec(self, data, **kw):
        self.stream = _FakeStream()
        threading.Timer(self.seconds, lambda: setattr(self.stream, "active", False)).start()
        return np.zeros((len(data), 1))

    def wait(self):
        pass

    def stop(self):
        self.stops += 1
        self.stop_threads.add(threading.current_thread())
        self.stream.stop()
        self.stream.close()


def _backend(sd):
    be = SoundDeviceBackend.__new__(SoundDeviceBackend)
    be.sd = sd
    be._lock = threading.Lock()
    be._dev_lock = threading.RLock()
    be._state_lock = threading.Lock()
    be._busy = 0
    be._abort = threading.Event()
    be._resolve = lambda cfg: (0, 0)
    be._extra = lambda cfg: None
    return be


def test_abort_is_stopped_by_the_owning_thread():
    sd = _FakeSD(seconds=5.0)
    be = _backend(sd)
    result = {}

    def run():
        try:
            be.playrec(np.zeros(100), AudioConfig(), 1, [1])
        except BaseException as e:   # noqa: BLE001
            result["exc"] = e
        result["thread"] = threading.current_thread()

    t = threading.Thread(target=run)
    t.start()
    time.sleep(0.2)
    t0 = time.time()
    be.abort()                       # from "the GUI thread": only sets a flag
    t.join(2)
    assert not t.is_alive() and time.time() - t0 < 1.0
    assert isinstance(result["exc"], AbortedError)
    assert sd.stops == 1 and sd.stop_threads == {result["thread"]}   # stopped by the worker, once
    assert sd.stream.closed == 1
    assert be._busy == 0
    be.clear_abort()


def test_playrec_completes_normally():
    sd = _FakeSD(seconds=0.1)
    be = _backend(sd)
    rec = be.playrec(np.zeros(100), AudioConfig(), 1, [1])
    assert rec.shape == (100, 1) and sd.stops == 0 and be._busy == 0


def test_refresh_is_skipped_while_a_stream_is_open():
    class SD:
        n = 0

        def _terminate(self):
            SD.n += 1

        def _initialize(self):
            pass

        def query_hostapis(self):
            return [{"name": "X"}]

        def query_devices(self):
            return []

    be = _backend(SD())
    be._busy_enter()
    assert be.refresh_devices() is None and SD.n == 0      # busy -> not touched
    be._busy_exit()
    assert be.refresh_devices() is False and SD.n == 1


def test_resolve_never_falls_back_to_another_device():
    from iem_measure.audio.backend import DeviceInfo
    be = _backend(_FakeSD(0.1))
    del be._resolve                                   # use the real method
    devs = [DeviceInfo(0, "Other Mic", "X", 2, 0, 48000), DeviceInfo(1, "Other Out", "X", 0, 2, 48000)]
    be.devices = lambda api: devs
    with pytest.raises(RuntimeError, match="見つかりません"):
        be._resolve(AudioConfig(hostapi="X", in_device="USB Mic", out_device="Other Out"))
    # nothing configured yet -> first capable device is fine
    assert be._resolve(AudioConfig(hostapi="X", in_device="", out_device="")) == (0, 1)
