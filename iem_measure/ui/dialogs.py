"""Dialogs: audio settings, level check, calibration, analysis window."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from ..audio.backend import SIM_HOSTAPI, AudioConfig
from ..dsp.analysis import WindowConfig
from ..fileio import load_calibration
from ..measure import Calibration, measure_spl_offset
from .worker import Task

SAMPLE_RATES = [44100, 48000, 88200, 96000, 176400, 192000]


class AudioSettingsDialog(QDialog):
    def __init__(self, backends: dict, cfg: AudioConfig, asio_enabled: bool, backend_error: str,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("オーディオデバイス設定")
        self.setMinimumWidth(520)
        self.backends = backends  # hostapi name -> backend
        self.cfg = AudioConfig.from_dict(cfg.to_dict())
        lay = QVBoxLayout(self)

        f = QFormLayout()
        self.api = QComboBox()
        for name in backends:
            self.api.addItem(name)
        f.addRow("ドライバ (Host API)", self.api)
        self.in_dev = QComboBox()
        self.out_dev = QComboBox()
        f.addRow("入力デバイス", self.in_dev)
        f.addRow("出力デバイス", self.out_dev)
        self.sr = QComboBox()
        for r in SAMPLE_RATES:
            self.sr.addItem(f"{r} Hz", r)
        f.addRow("サンプリング周波数", self.sr)
        lay.addLayout(f)

        g = QGroupBox("チャンネル割り当て")
        gf = QFormLayout(g)
        self.mic_ch = QSpinBox(minimum=1, maximum=64)
        gf.addRow("測定マイク入力 ch", self.mic_ch)
        row = QHBoxLayout()
        self.ref_on = QCheckBox("ループバック基準を使う")
        self.ref_on.setToolTip("出力をそのまま入力へ戻した信号で割り算します。\n"
                               "インターフェースの特性と遅延の揺らぎが除去されます。")
        self.ref_ch = QSpinBox(minimum=1, maximum=64)
        row.addWidget(self.ref_on)
        row.addWidget(QLabel("入力 ch"))
        row.addWidget(self.ref_ch)
        row.addStretch(1)
        gf.addRow("", row)
        self.out_l = QSpinBox(minimum=1, maximum=64)
        self.out_r = QSpinBox(minimum=1, maximum=64)
        gf.addRow("左 IEM 出力 ch", self.out_l)
        gf.addRow("右 IEM 出力 ch", self.out_r)
        lay.addWidget(g)

        self.excl = QCheckBox("WASAPI 排他モード (OS ミキサーをバイパス)")
        lay.addWidget(self.excl)
        self.asio = QCheckBox("ASIO ドライバを有効にする (再起動後に反映)")
        self.asio.setChecked(asio_enabled)
        self.asio.setVisible(sys.platform == "win32")
        lay.addWidget(self.asio)

        info = QLabel(
            "推奨: 入力と出力は同じオーディオインターフェースを使用してください "
            "(別デバイスではクロックずれで高域が不正確になります)。"
            "Windows では WASAPI 排他モードか ASIO を推奨します。")
        info.setWordWrap(True)
        info.setObjectName("muted")
        lay.addWidget(info)
        if backend_error:
            w = QLabel(f"実デバイスが使えません: {backend_error}\n"
                       "(Linux では libportaudio2 をインストールしてください)")
            w.setObjectName("warn")
            w.setWordWrap(True)
            lay.addWidget(w)

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

        self.api.currentTextChanged.connect(self._fill_devices)
        self.in_dev.currentIndexChanged.connect(self._limits)
        self.out_dev.currentIndexChanged.connect(self._limits)
        self.excl.toggled.connect(self._check_rates)
        i = self.api.findText(self.cfg.hostapi)
        self.api.setCurrentIndex(max(i, 0))
        self._fill_devices(self.api.currentText())
        self.sr.setCurrentIndex(max(0, self.sr.findData(self.cfg.samplerate)))
        self._check_rates()
        self.mic_ch.setValue(self.cfg.mic_channel)
        self.ref_on.setChecked(self.cfg.ref_enabled)
        self.ref_ch.setValue(self.cfg.ref_channel)
        self.out_l.setValue(self.cfg.out_left)
        self.out_r.setValue(self.cfg.out_right)
        self.excl.setChecked(self.cfg.exclusive)

    def _fill_devices(self, api: str):
        be = self.backends.get(api)
        self.in_dev.clear()
        self.out_dev.clear()
        if be is None:
            return
        devs = be.devices(api)
        for d in devs:
            if d.max_in > 0:
                self.in_dev.addItem(f"{d.name}  ({d.max_in} ch)", (d.name, d.max_in))
            if d.max_out > 0:
                self.out_dev.addItem(f"{d.name}  ({d.max_out} ch)", (d.name, d.max_out))
        for combo, name in ((self.in_dev, self.cfg.in_device), (self.out_dev, self.cfg.out_device)):
            for i in range(combo.count()):
                if combo.itemData(i)[0] == name:
                    combo.setCurrentIndex(i)
                    break
        self.excl.setEnabled("WASAPI" in api)
        self._limits()

    def _limits(self):
        di = self.in_dev.currentData()
        do = self.out_dev.currentData()
        if di:
            self.mic_ch.setMaximum(di[1])
            self.ref_ch.setMaximum(di[1])
        if do:
            self.out_l.setMaximum(do[1])
            self.out_r.setMaximum(do[1])
        self._check_rates()

    def _check_rates(self, *_):
        """Label sample rates the selected devices do not accept."""
        be = self.backends.get(self.api.currentText())
        if be is None or not hasattr(self, "sr"):
            return
        cfg = self.result_config_preview()
        ok = set(be.supported_rates(cfg, SAMPLE_RATES))
        cur = self.sr.currentData()
        for i, r in enumerate(SAMPLE_RATES):
            self.sr.setItemText(i, f"{r} Hz" + ("" if r in ok else "  (非対応)"))
        self._rates_ok = ok
        if ok and cur not in ok:
            self.sr.setCurrentIndex(self.sr.findData(max(ok, key=lambda r: (r == 48000, -abs(r - 48000)))))

    def result_config_preview(self) -> AudioConfig:
        c = AudioConfig.from_dict(self.cfg.to_dict())
        c.hostapi = self.api.currentText()
        c.in_device = (self.in_dev.currentData() or ("",))[0]
        c.out_device = (self.out_dev.currentData() or ("",))[0]
        c.exclusive = self.excl.isChecked() and "WASAPI" in c.hostapi
        return c

    def result_config(self) -> AudioConfig:
        c = self.cfg
        c.hostapi = self.api.currentText()
        c.in_device = (self.in_dev.currentData() or ("",))[0]
        c.out_device = (self.out_dev.currentData() or ("",))[0]
        c.samplerate = int(self.sr.currentData())
        c.mic_channel = self.mic_ch.value()
        c.ref_enabled = self.ref_on.isChecked()
        c.ref_channel = self.ref_ch.value()
        c.out_left = self.out_l.value()
        c.out_right = self.out_r.value()
        c.exclusive = self.excl.isChecked() and "WASAPI" in c.hostapi
        return c

    def accept(self):
        c = self.result_config()
        if getattr(self, "_rates_ok", None) and c.samplerate not in self._rates_ok:
            r = QMessageBox.question(self, "設定", f"{c.samplerate} Hz はこのデバイスで使えない可能性があります。"
                                     "このまま保存しますか？")
            if r != QMessageBox.Yes:
                return
        if c.ref_enabled and c.ref_channel == c.mic_channel:
            QMessageBox.warning(self, "設定", "マイク入力とループバック入力に同じチャンネルは使えません。")
            return
        super().accept()


class LevelMeter(QWidget):
    """Horizontal dBFS meter with peak marker."""

    LO = -70.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(22)
        self.peak = self.LO
        self.rms = self.LO
        self.hold = self.LO
        self._hold_t = 0

    def set_levels(self, peak: float, rms: float):
        self.peak, self.rms = peak, rms
        if peak >= self.hold:
            self.hold, self._hold_t = peak, 15
        else:
            self._hold_t -= 1
            if self._hold_t <= 0:
                self.hold = max(self.hold - 1.0, peak)
        self.update()

    def _x(self, db: float) -> float:
        return (min(max(db, self.LO), 0.0) - self.LO) / -self.LO * self.width()

    def paintEvent(self, _):
        p = QPainter(self)
        r = self.rect()
        p.fillRect(r, QColor("#101215"))
        h = r.height()
        # zones: green < -12, yellow < -3, red
        for lo, hi, col in ((self.LO, -12, "#2fb36b"), (-12, -3, "#d9b43a"), (-3, 0, "#e5533d")):
            x0, x1 = self._x(lo), self._x(min(self.rms, hi))
            if x1 > x0:
                p.fillRect(QRectF(x0, h * 0.25, x1 - x0, h * 0.5), QColor(col))
            x1p = self._x(min(self.peak, hi))
            if x1p > x0:
                c = QColor(col)
                c.setAlpha(110)
                p.fillRect(QRectF(x0, 2, x1p - x0, h - 4), c)
        p.setPen(QColor("#ffffff"))
        xh = self._x(self.hold)
        p.drawLine(int(xh), 1, int(xh), h - 2)
        p.setPen(QColor("#5d6570"))
        for db in range(-60, 1, 10):
            x = int(self._x(db))
            p.drawLine(x, h - 4, x, h)
        p.end()


class LevelCheckDialog(QDialog):
    def __init__(self, backend, cfg: AudioConfig, level_dbfs: float, parent=None):
        super().__init__(parent)
        self.setWindowTitle("レベル確認")
        self.setMinimumWidth(520)
        self.backend, self.cfg = backend, cfg
        self.monitor = None
        lay = QVBoxLayout(self)
        f = QFormLayout()
        self.sig = QComboBox()
        self.sig.addItem("ピンクノイズ", "pink")
        self.sig.addItem("1 kHz サイン", "sine1k")
        self.sig.addItem("出力なし (入力のみ)", "off")
        f.addRow("テスト信号", self.sig)
        self.ch = QComboBox()
        self.ch.addItem(f"左 IEM (出力 ch {cfg.out_left})", cfg.out_left)
        self.ch.addItem(f"右 IEM (出力 ch {cfg.out_right})", cfg.out_right)
        f.addRow("出力先", self.ch)
        self.level = QDoubleSpinBox(decimals=1, minimum=-80, maximum=0, suffix=" dBFS")
        self.level.setValue(level_dbfs)
        f.addRow("出力レベル", self.level)
        lay.addLayout(f)

        self.meters = []
        chans = [("マイク", cfg.mic_channel)] + ([("ループバック", cfg.ref_channel)] if cfg.ref_enabled else [])
        for label, ch in chans:
            row = QHBoxLayout()
            row.addWidget(QLabel(f"{label} (ch {ch})"), 0)
            m = LevelMeter()
            row.addWidget(m, 1)
            val = QLabel("-")
            val.setMinimumWidth(170)
            row.addWidget(val)
            lay.addLayout(row)
            self.meters.append((m, val))
        self.clip = QLabel("")
        self.clip.setObjectName("warn")
        lay.addWidget(self.clip)
        hint = QLabel("目安: 測定時の入力ピークが -12 〜 -6 dBFS 程度になるようにゲインを調整します。\n"
                      "ピンクノイズは同じ dBFS 設定のサイン波より約 12 dB 低い RMS で出力されます。")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        row = QHBoxLayout()
        self.btn = QPushButton("開始")
        self.btn.clicked.connect(self.toggle)
        row.addWidget(self.btn)
        row.addStretch(1)
        close = QPushButton("閉じる")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        lay.addLayout(row)
        self.timer = QTimer(self)
        self.timer.setInterval(80)
        self.timer.timeout.connect(self._poll)
        for w in (self.sig, self.ch):
            w.currentIndexChanged.connect(self._restart)
        self.level.editingFinished.connect(self._restart)

    def _in_channels(self):
        return [self.cfg.mic_channel] + ([self.cfg.ref_channel] if self.cfg.ref_enabled else [])

    def toggle(self):
        if self.monitor:
            self._stop()
        else:
            self._start()

    def _start(self):
        try:
            self.monitor = self.backend.monitor(self.cfg, self._in_channels(), self.sig.currentData(),
                                                self.level.value(), self.ch.currentData())
        except Exception as e:
            QMessageBox.critical(self, "レベル確認", f"オーディオストリームを開けません:\n{e}")
            self.monitor = None
            return
        self.btn.setText("停止")
        self.timer.start()

    def _stop(self):
        self.timer.stop()
        if self.monitor:
            self.monitor.stop()
        self.monitor = None
        self.btn.setText("開始")

    def _restart(self):
        if self.monitor:
            self._stop()
            self._start()

    def _poll(self):
        if not self.monitor:
            return
        try:
            lv = self.monitor.levels()
        except Exception as e:
            self._stop()
            QMessageBox.critical(self, "レベル確認", str(e))
            return
        for (m, val), (pk, rms) in zip(self.meters, lv):
            m.set_levels(pk, rms)
            val.setText(f"ピーク {pk:6.1f} / RMS {rms:6.1f} dBFS")
        if self.monitor.clipped():
            self.clip.setText("⚠ クリップを検出しました")

    def done(self, r):
        self._stop()
        super().done(r)


class CalibrationDialog(QDialog):
    def __init__(self, backend, cfg: AudioConfig, calib: Calibration, paths: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("校正")
        self.setMinimumWidth(560)
        self.backend, self.cfg = backend, cfg
        self.calib = Calibration(calib.spl_offset_db, calib.spl_calibrated, calib.mic_cal,
                                 calib.mic_cal_name, calib.coupler_cal, calib.coupler_cal_name)
        self.paths = dict(paths)
        self._task = None
        lay = QVBoxLayout(self)

        g = QGroupBox("補正ファイル (周波数 [Hz], dB の 2 列テキスト)")
        gf = QFormLayout(g)
        self.mic_lbl = QLabel()
        self.cpl_lbl = QLabel()
        gf.addRow("マイク校正", self._file_row(self.mic_lbl, "mic"))
        gf.addRow("カップラー補正", self._file_row(self.cpl_lbl, "coupler"))
        note = QLabel("ファイルの値は測定値から差し引かれます (マイク/カップラーの偏差)。"
                      "変更は以降の測定に適用されます。")
        note.setObjectName("muted")
        note.setWordWrap(True)
        gf.addRow(note)
        lay.addWidget(g)

        g = QGroupBox("SPL 校正 (dBFS → dB SPL)")
        v = QVBoxLayout(g)
        row = QHBoxLayout()
        row.addWidget(QLabel("オフセット"))
        self.offset = QDoubleSpinBox(decimals=2, minimum=-50, maximum=250, suffix=" dB")
        self.offset.setValue(self.calib.spl_offset_db)
        row.addWidget(self.offset)
        self.use_spl = QCheckBox("dB SPL で表示")
        self.use_spl.setChecked(self.calib.spl_calibrated)
        row.addWidget(self.use_spl)
        row.addStretch(1)
        v.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel("校正器"))
        self.ref_spl = QComboBox()
        for s in (94.0, 114.0):
            self.ref_spl.addItem(f"{s:.0f} dB SPL @ 1 kHz", s)
        row.addWidget(self.ref_spl)
        self.cal_btn = QPushButton("校正器で測定 (3 秒)")
        self.cal_btn.clicked.connect(self._run_calibrator)
        row.addWidget(self.cal_btn)
        row.addStretch(1)
        v.addLayout(row)
        self.cal_status = QLabel("")
        self.cal_status.setObjectName("muted")
        self.cal_status.setWordWrap(True)
        v.addWidget(self.cal_status)
        note = QLabel("校正器をカップラーに装着し、測定時と同じ入力ゲインで実行してください。"
                      "ゲインを変えたら再校正が必要です。")
        note.setObjectName("muted")
        note.setWordWrap(True)
        v.addWidget(note)
        lay.addWidget(g)

        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self._refresh()

    def _file_row(self, label: QLabel, kind: str) -> QWidget:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        label.setWordWrap(True)
        h.addWidget(label, 1)
        b = QPushButton("選択…")
        b.clicked.connect(lambda: self._choose(kind))
        h.addWidget(b)
        c = QPushButton("解除")
        c.clicked.connect(lambda: self._clear(kind))
        h.addWidget(c)
        return w

    def _refresh(self):
        self.mic_lbl.setText(self.calib.mic_cal_name or "なし")
        self.cpl_lbl.setText(self.calib.coupler_cal_name or "なし")

    def _choose(self, kind: str):
        start = self.paths.get(kind, "")
        path, _ = QFileDialog.getOpenFileName(self, "補正ファイルを選択", start,
                                              "テキスト (*.txt *.cal *.frd *.csv);;すべて (*)")
        if not path:
            return
        try:
            cal = load_calibration(path)
        except Exception as e:
            QMessageBox.critical(self, "校正", f"読み込めません:\n{e}")
            return
        if kind == "mic":
            self.calib.mic_cal, self.calib.mic_cal_name = cal, Path(path).name
        else:
            self.calib.coupler_cal, self.calib.coupler_cal_name = cal, Path(path).name
        self.paths[kind] = path
        self._refresh()

    def _clear(self, kind: str):
        if kind == "mic":
            self.calib.mic_cal, self.calib.mic_cal_name = None, ""
        else:
            self.calib.coupler_cal, self.calib.coupler_cal_name = None, ""
        self.paths[kind] = ""
        self._refresh()

    def _run_calibrator(self):
        self.cal_btn.setEnabled(False)
        self.cal_status.setText("測定中…")
        ref = self.ref_spl.currentData()
        self._task = Task(measure_spl_offset, self._cal_done, self._cal_failed,
                          self.backend, self.cfg, ref, parent=self)

    def _cal_done(self, res):
        off, level = res
        self.offset.setValue(off)
        self.use_spl.setChecked(True)
        self.cal_status.setText(f"校正器の読み: {level:.2f} dBFS → オフセット {off:.2f} dB")
        self.cal_btn.setEnabled(True)

    def _cal_failed(self, msg):
        self.cal_status.setText(f"失敗: {msg}")
        self.cal_btn.setEnabled(True)

    def values(self) -> tuple[Calibration, dict]:
        self.calib.spl_offset_db = self.offset.value() if self.use_spl.isChecked() else 0.0
        self.calib.spl_calibrated = self.use_spl.isChecked()
        return self.calib, self.paths


class WindowDialog(QDialog):
    def __init__(self, w: WindowConfig, parent=None):
        super().__init__(parent)
        self.setWindowTitle("解析窓")
        f = QFormLayout(self)
        self.pre = QDoubleSpinBox(decimals=2, minimum=0, maximum=100, suffix=" ms")
        self.pre.setValue(w.pre_ms)
        self.post = QDoubleSpinBox(decimals=1, minimum=1, maximum=5000, suffix=" ms")
        self.post.setValue(w.post_ms)
        self.taper = QDoubleSpinBox(decimals=2, minimum=0, maximum=1, singleStep=0.05)
        self.taper.setValue(w.taper)
        f.addRow("ピーク前", self.pre)
        f.addRow("ピーク後", self.post)
        f.addRow("テーパー比率", self.taper)
        note = QLabel("ピーク後の窓が長いほど低域の分解能が上がり、ノイズの影響は増えます。\n"
                      "カップラー測定では 100〜500 ms が目安です。")
        note.setObjectName("muted")
        f.addRow(note)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def value(self) -> WindowConfig:
        return WindowConfig(self.pre.value(), self.post.value(), self.taper.value())
