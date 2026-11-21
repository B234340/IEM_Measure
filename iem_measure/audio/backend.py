"""Audio I/O abstraction.

Two implementations:
* :class:`SoundDeviceBackend` – real hardware through PortAudio (sounddevice).
  On Windows the bundled PortAudio supports MME, DirectSound, WASAPI, WDM-KS
  and (when ``SD_ENABLE_ASIO=1`` is set before import) ASIO.
* :class:`~iem_measure.audio.simulated.SimulatedBackend` – a virtual IEM in a
  coupler, for trying the software and for automated tests.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field, asdict

import numpy as np

SIM_HOSTAPI = "シミュレーション (デモ)"


@dataclass
class DeviceInfo:
    index: int
    name: str
    hostapi: str
    max_in: int
    max_out: int
    default_sr: float


@dataclass
class AudioConfig:
    hostapi: str = SIM_HOSTAPI
    in_device: str = ""       # device names are stored (indices change between sessions)
    out_device: str = ""
    samplerate: int = 48000
    mic_channel: int = 1      # 1-based
    ref_enabled: bool = False
    ref_channel: int = 2      # loopback reference input
    out_left: int = 1         # output channel driving the left IEM
    out_right: int = 2
    exclusive: bool = False   # WASAPI exclusive mode

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "AudioConfig":
        fields = cls.__dataclass_fields__
        out = cls()
        for k, v in d.items():
            if k in fields:
                try:
                    setattr(out, k, type(getattr(out, k))(v) if not isinstance(getattr(out, k), bool)
                            else (v in (True, "true", "True", 1, "1")))
                except (TypeError, ValueError):
                    pass
        return out


class LevelMonitor:
    """Running input level meter (+ optional test signal output)."""

    def levels(self) -> list[tuple[float, float]]:  # per input: (peak dBFS, rms dBFS)
        raise NotImplementedError

    def clipped(self) -> bool:
        return False

    def stop(self) -> None:
        pass


def _db(x: float) -> float:
    return 20 * np.log10(max(x, 1e-10))


class TestSignal:
    __test__ = False  # not a pytest class

    """Generator for the level-check output signal."""

    def __init__(self, kind: str, level_dbfs: float, fs: int):
        self.kind = kind
        self.amp = 10 ** (level_dbfs / 20)
        self.fs = fs
        self.phase = 0.0
        self.rng = np.random.default_rng()
        # Pink-noise IIR (Julius O. Smith, -3 dB/oct within +-0.3 dB)
        self._b = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786])
        self._a = np.array([1.0, -2.494956002, 2.017265875, -0.522189400])
        self._zi = np.zeros(3)

    def block(self, n: int) -> np.ndarray:
        if self.kind == "sine1k":
            ph = self.phase + 2 * np.pi * 1000 * np.arange(n) / self.fs
            self.phase = float((self.phase + 2 * np.pi * 1000 * n / self.fs) % (2 * np.pi))
            return self.amp * np.sin(ph)
        if self.kind == "pink":
            from scipy.signal import lfilter
            w = self.rng.standard_normal(n)
            out, self._zi = lfilter(self._b, self._a, w, zi=self._zi)
            # filter output RMS ~0.1 for unit white noise; scale so the RMS
            # is 12 dB below a sine of the chosen level (crest-factor headroom)
            out = out * (self.amp / np.sqrt(2) / 4.0 / 0.1)
            return np.clip(out, -1, 1)
        return np.zeros(n)


class SoundDeviceBackend:
    name = "sounddevice"

    def __init__(self) -> None:
        import sounddevice as sd  # noqa: F401  (raises OSError if PortAudio missing)
        self.sd = sd
        self._lock = threading.Lock()

    # -- enumeration -------------------------------------------------------
    def hostapis(self) -> list[str]:
        return [h["name"] for h in self.sd.query_hostapis()]

    def devices(self, hostapi: str) -> list[DeviceInfo]:
        apis = self.sd.query_hostapis()
        out = []
        for i, d in enumerate(self.sd.query_devices()):
            api = apis[d["hostapi"]]["name"]
            if api != hostapi:
                continue
            out.append(DeviceInfo(i, d["name"], api, d["max_input_channels"],
                                  d["max_output_channels"], d["default_samplerate"]))
        return out

    def default_hostapi(self) -> str:
        apis = self.hostapis()
        for pref in ("Windows WASAPI", "Core Audio", "ALSA", "MME"):
            if pref in apis:
                return pref
        return apis[0] if apis else SIM_HOSTAPI

    def _resolve(self, cfg: AudioConfig) -> tuple[int, int]:
        devs = self.devices(cfg.hostapi)
        def find(name, need_in):
            for d in devs:
                if d.name == name and ((d.max_in > 0) if need_in else (d.max_out > 0)):
                    return d.index
            for d in devs:  # fallback: first capable device
                if (d.max_in > 0) if need_in else (d.max_out > 0):
                    return d.index
            raise RuntimeError(f"{'入力' if need_in else '出力'}デバイスが見つかりません ({cfg.hostapi})")
        return find(cfg.in_device, True), find(cfg.out_device, False)

    def _extra(self, cfg: AudioConfig):
        if cfg.exclusive and "WASAPI" in cfg.hostapi:
            s = self.sd.WasapiSettings(exclusive=True)
            return (s, s)
        return None

    def supported_rates(self, cfg: AudioConfig, rates: list[int]) -> list[int]:
        """Sample rates both selected devices accept (no stream is opened)."""
        try:
            in_dev, out_dev = self._resolve(cfg)
        except Exception:
            return []
        extra = self._extra(cfg)
        ok = []
        for r in rates:
            try:
                self.sd.check_input_settings(device=in_dev, channels=1, samplerate=r, dtype="float32",
                                             extra_settings=extra[0] if extra else None)
                self.sd.check_output_settings(device=out_dev, channels=1, samplerate=r, dtype="float32",
                                              extra_settings=extra[1] if extra else None)
                ok.append(r)
            except Exception:
                pass
        return ok

    def _friendly(self, e: Exception, cfg: AudioConfig) -> Exception:
        msg = str(e)
        if "-9997" in msg or "Invalid sample rate" in msg:
            hint = (f"{cfg.samplerate} Hz はこのデバイスで使えません。")
            if "WASAPI" in cfg.hostapi and not cfg.exclusive:
                hint += ("WASAPI 共有モードでは Windows のサウンド設定 (デバイスのプロパティ → 詳細) "
                         "と同じサンプリング周波数のみ使用できます。周波数を合わせるか、排他モードを有効にしてください。")
            return RuntimeError(hint + f"\n({msg})")
        if "-9998" in msg or "Invalid number of channels" in msg:
            return RuntimeError(f"指定したチャンネル番号がデバイスのチャンネル数を超えています。\n({msg})")
        if "-9985" in msg or "Device unavailable" in msg:
            return RuntimeError("デバイスが使用中か利用できません (排他モードで他アプリが使用中など)。\n"
                                f"({msg})")
        return e

    # -- measurement -------------------------------------------------------
    def playrec(self, signal: np.ndarray, cfg: AudioConfig,
                out_channel: int | list[int] | tuple[int, ...], in_channels: list[int],
                series_ohm: float | None = None, ear_mode: bool = False) -> np.ndarray:
        """Play ``signal`` and record ``in_channels``.

        ``signal`` may be 1-D (one output channel) or 2-D with one column per
        entry of ``out_channel``.  ``series_ohm``/``ear_mode`` are only used by
        :class:`SimulatedBackend`; real hardware measured the signals itself.
        """
        sd = self.sd
        in_dev, out_dev = self._resolve(cfg)
        data = np.asarray(signal, dtype=np.float32)
        if data.ndim == 1:
            data = data[:, None]
            out_map = [int(out_channel)]
        else:
            out_map = (list(out_channel) if isinstance(out_channel, (list, tuple))
                       else [int(out_channel)] * data.shape[1])
            if len(out_map) != data.shape[1]:
                raise ValueError("出力チャンネル数と信号の列数が一致しません")
        data = np.ascontiguousarray(data)
        try:
            with self._lock:
                rec = sd.playrec(data, samplerate=cfg.samplerate, device=(in_dev, out_dev),
                                 input_mapping=list(in_channels), output_mapping=out_map,
                                 dtype="float32", extra_settings=self._extra(cfg), blocking=True)
        except Exception as e:
            raise self._friendly(e, cfg) from e
        return np.asarray(rec, dtype=np.float64)

    def record(self, seconds: float, cfg: AudioConfig, in_channels: list[int]) -> np.ndarray:
        in_dev, _ = self._resolve(cfg)
        extra = self._extra(cfg)
        try:
            with self._lock:
                rec = self.sd.rec(int(seconds * cfg.samplerate), samplerate=cfg.samplerate,
                                  device=in_dev, mapping=list(in_channels), dtype="float32",
                                  extra_settings=extra[0] if extra else None, blocking=True)
        except Exception as e:
            raise self._friendly(e, cfg) from e
        return np.asarray(rec, dtype=np.float64)

    def abort(self) -> None:
        try:
            self.sd.stop()
        except Exception:
            pass

    def monitor(self, cfg: AudioConfig, in_channels: list[int], signal: str,
                level_dbfs: float, out_channel: int) -> LevelMonitor:
        return _SDMonitor(self, cfg, in_channels, signal, level_dbfs, out_channel)


class _SDMonitor(LevelMonitor):
    def __init__(self, be: SoundDeviceBackend, cfg: AudioConfig, in_channels: list[int],
                 signal: str, level: float, out_channel: int):
        sd = be.sd
        in_dev, out_dev = be._resolve(cfg)
        self._peak = np.zeros(len(in_channels))
        self._ms = np.zeros(len(in_channels))
        self._clip = False
        self._lock = threading.Lock()
        self._gen = TestSignal(signal, level, cfg.samplerate)
        in_ch = list(in_channels)
        n_in = max(in_ch)
        out_ch = out_channel
        extra = be._extra(cfg)

        def on_input(indata):
            x = indata[:, [c - 1 for c in in_ch]]
            pk = np.max(np.abs(x), axis=0)
            ms = np.mean(x.astype(np.float64) ** 2, axis=0)
            with self._lock:
                self._peak = np.maximum(self._peak, pk)
                self._ms = 0.7 * self._ms + 0.3 * ms
                if np.any(pk >= 0.999):
                    self._clip = True

        def on_output(outdata, frames):
            outdata.fill(0)
            if signal != "off":
                outdata[:, out_ch - 1] = self._gen.block(frames)

        self._streams = []
        if in_dev == out_dev and signal != "off":
            def cb(indata, outdata, frames, t, status):
                on_input(indata)
                on_output(outdata, frames)
            st = sd.Stream(device=(in_dev, out_dev), channels=(n_in, out_ch),
                           samplerate=cfg.samplerate, dtype="float32", callback=cb,
                           blocksize=1024, extra_settings=extra)
            self._streams.append(st)
        else:
            st = sd.InputStream(device=in_dev, channels=n_in, samplerate=cfg.samplerate,
                                dtype="float32", blocksize=1024,
                                callback=lambda i, f, t, s: on_input(i),
                                extra_settings=extra[0] if extra else None)
            self._streams.append(st)
            if signal != "off":
                so = sd.OutputStream(device=out_dev, channels=out_ch, samplerate=cfg.samplerate,
                                     dtype="float32", blocksize=1024,
                                     callback=lambda o, f, t, s: on_output(o, f),
                                     extra_settings=extra[1] if extra else None)
                self._streams.append(so)
        for s in self._streams:
            s.start()

    def levels(self):
        with self._lock:
            pk = self._peak.copy()
            ms = self._ms.copy()
            self._peak *= 0.0
        # RMS shown relative to a full-scale sine (sine-referred dBFS)
        return [(_db(p), _db(np.sqrt(2 * m))) for p, m in zip(pk, ms)]

    def clipped(self) -> bool:
        with self._lock:
            c, self._clip = self._clip, False
        return c

    def stop(self) -> None:
        for s in self._streams:
            try:
                s.stop()
                s.close()
            except Exception:
                pass
        self._streams = []


def create_backend(prefer_sim: bool = False):
    """Return (real_backend or None, error message or '')."""
    if prefer_sim:
        return None, ""
    try:
        return SoundDeviceBackend(), ""
    except Exception as e:  # PortAudio missing etc.
        return None, str(e)


def asio_env_from_setting(enabled: bool) -> None:
    """Must be called before sounddevice is imported."""
    if enabled:
        os.environ["SD_ENABLE_ASIO"] = "1"
