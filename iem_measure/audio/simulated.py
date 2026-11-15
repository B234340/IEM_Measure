"""Virtual IEM + coupler + microphone for demo mode and tests."""
from __future__ import annotations

import numpy as np
from scipy import signal as ss

from .backend import AudioConfig, DeviceInfo, LevelMonitor, SIM_HOSTAPI, TestSignal, _db

SIM_IN = "仮想カップラー (マイク入力)"
SIM_OUT = "仮想 IEM (L/R 出力)"


def _peaking(f0, gain_db, q, fs):
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / fs
    al = np.sin(w0) / (2 * q)
    b = [1 + al * A, -2 * np.cos(w0), 1 - al * A]
    a = [1 + al / A, -2 * np.cos(w0), 1 - al / A]
    return np.array(b) / a[0], np.array(a) / a[0]


def _shelf(f0, gain_db, fs, high: bool, s=0.8):
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / fs
    al = np.sin(w0) / 2 * np.sqrt((A + 1 / A) * (1 / s - 1) + 2)
    c = np.cos(w0)
    sq = 2 * np.sqrt(A) * al
    if high:
        b = [A * ((A + 1) + (A - 1) * c + sq), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - sq)]
        a = [(A + 1) - (A - 1) * c + sq, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - sq]
    else:
        b = [A * ((A + 1) - (A - 1) * c + sq), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - sq)]
        a = [(A + 1) + (A - 1) * c + sq, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - sq]
    return np.array(b) / a[0], np.array(a) / a[0]


class VirtualIEM:
    """A plausible IEM response: bass shelf, ear-gain peak, 6k dip, 8.5k peak."""

    def __init__(self, fs: int, variant: int = 0):
        d = 0.6 * variant  # small L/R mismatch
        self.fs = fs
        self.sections = [
            _shelf(120, 7.0 + d, fs, high=False),
            _peaking(2800 + 120 * variant, 9.0 - d, 1.3, fs),
            _peaking(6000, -7.0, 3.0, fs),
            _peaking(8500 + 300 * variant, 6.0 + d, 4.0, fs),
            _shelf(14000, -10.0, fs, high=True),
            ss.butter(2, 8.0, btype="high", fs=fs),  # leak / coupler LF roll-off
        ]
        self.gain = 10 ** (-14 / 20)
        # memoryless nonlinearity (2nd + 3rd order), level dependent
        self.a2 = 0.02
        self.a3 = 0.03

    def process(self, x: np.ndarray) -> np.ndarray:
        y = x + self.a2 * x ** 2 + self.a3 * x ** 3
        y = y - self.a2 * np.mean(x ** 2)  # remove DC from x^2 term
        for b, a in self.sections:
            y = ss.lfilter(b, a, y)
        return self.gain * y


class SimulatedBackend:
    name = "simulated"

    def __init__(self, latency: int = 1789, noise_dbfs: float = -100.0, seed: int | None = None):
        self.latency = latency
        self.noise = 10 ** (noise_dbfs / 20)
        self.rng = np.random.default_rng(seed)
        self._iems: dict[tuple[int, int], VirtualIEM] = {}

    def hostapis(self) -> list[str]:
        return [SIM_HOSTAPI]

    def devices(self, hostapi: str) -> list[DeviceInfo]:
        return [DeviceInfo(0, SIM_IN, SIM_HOSTAPI, 2, 0, 48000.0),
                DeviceInfo(1, SIM_OUT, SIM_HOSTAPI, 0, 2, 48000.0)]

    def default_hostapi(self) -> str:
        return SIM_HOSTAPI

    def supported_rates(self, cfg: AudioConfig, rates: list[int]) -> list[int]:
        return list(rates)

    def _iem(self, fs, ch) -> VirtualIEM:
        key = (fs, ch)
        if key not in self._iems:
            self._iems[key] = VirtualIEM(fs, variant=0 if ch == 1 else 1)
        return self._iems[key]

    def playrec(self, signal: np.ndarray, cfg: AudioConfig, out_channel: int,
                in_channels: list[int]) -> np.ndarray:
        fs = cfg.samplerate
        n = len(signal)
        delayed = np.concatenate([np.zeros(self.latency), signal])[:n]
        out = np.zeros((n, len(in_channels)))
        for j, ch in enumerate(in_channels):
            if ch == cfg.mic_channel and out_channel in (1, 2):
                y = self._iem(fs, out_channel).process(delayed)
            elif cfg.ref_enabled and ch == cfg.ref_channel:
                y = delayed.copy()
            else:
                y = np.zeros(n)
            out[:, j] = y + self.noise * self.rng.standard_normal(n)
        return np.clip(out, -1, 1)

    def record(self, seconds: float, cfg: AudioConfig, in_channels: list[int]) -> np.ndarray:
        """Simulates a 94 dB SPL calibrator at 1 kHz reading -20 dBFS."""
        fs = cfg.samplerate
        n = int(seconds * fs)
        t = np.arange(n) / fs
        x = 10 ** (-20 / 20) * np.sin(2 * np.pi * 1000 * t)
        return np.column_stack([x + self.noise * self.rng.standard_normal(n) for _ in in_channels])

    def abort(self) -> None:
        pass

    def monitor(self, cfg: AudioConfig, in_channels: list[int], signal: str,
                level_dbfs: float, out_channel: int) -> LevelMonitor:
        return _SimMonitor(self, cfg, in_channels, signal, level_dbfs, out_channel)


class _SimMonitor(LevelMonitor):
    def __init__(self, be: SimulatedBackend, cfg, in_channels, signal, level, out_channel):
        self.be, self.cfg, self.in_ch, self.out_ch = be, cfg, in_channels, out_channel
        self.gen = TestSignal(signal, level, cfg.samplerate)
        self._clip = False

    def levels(self):
        n = self.cfg.samplerate // 10
        x = self.gen.block(n)
        res = []
        for ch in self.in_ch:
            if ch == self.cfg.mic_channel and self.out_ch in (1, 2):
                y = self.be._iem(self.cfg.samplerate, self.out_ch).process(x)
            elif self.cfg.ref_enabled and ch == self.cfg.ref_channel:
                y = x
            else:
                y = np.zeros(n)
            y = y + self.be.noise * self.be.rng.standard_normal(n)
            pk = float(np.max(np.abs(y)))
            if pk >= 0.999:
                self._clip = True
            res.append((_db(pk), _db(np.sqrt(2 * np.mean(y ** 2)))))
        return res

    def clipped(self) -> bool:
        c, self._clip = self._clip, False
        return c
