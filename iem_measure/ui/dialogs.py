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
from ..audio.winfx import enhancement_warnings
from ..dsp.analysis import WindowConfig
from ..calfiles import (CalibrationSet, CouplerInfo, find_calibration_set, read_coupler_info,
                        spl_offset_from_sensitivity)
from ..fileio import load_calibration
from ..measure import Calibration, auto_level, measure_calibrator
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
                               "空間特性測定では、この入力を右耳マイクとして使います。")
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

        self.excl = QCheckBox("WASAPI 排他モード (OS ミキサーと Windows のオーディオ拡張をバイパス)")
        self.excl.setToolTip("排他モードでは Windows のミキサーと「オーディオ拡張」(自動ゲイン・ノイズ抑制など) を通りません。\n"
                             "デバイスの設定サンプリング周波数を自由に選べますが、他のアプリは同じデバイスを使えなくなります。")
        lay.addWidget(self.excl)
        self.fx_lbl = QLabel("")
        self.fx_lbl.setObjectName("warn")
        self.fx_lbl.setWordWrap(True)
        lay.addWidget(self.fx_lbl)
        self.dev_note = QLabel("")
        self.dev_note.setObjectName("muted")
        lay.addWidget(self.dev_note)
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
        for sig in (self.api.currentTextChanged, self.in_dev.currentIndexChanged,
                    self.out_dev.currentIndexChanged, self.excl.toggled):
            sig.connect(self._update_fx)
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
        self._update_fx()

    def _update_fx(self, *_):
        """Warn when Windows enhancements may be active on the selected devices."""
        if not hasattr(self, "fx_lbl") or not hasattr(self, "excl"):
            return
        c = self.result_config_preview()
        w = enhancement_warnings(c.hostapi, c.in_device, c.out_device, c.exclusive)
        self.fx_lbl.setText("⚠ " + "\n".join(w) if w else "")

    def refresh_devices(self):
        """Re-read the device list (a device was plugged in / removed while this dialog is open)."""
        cur = self.result_config_preview()
        self.cfg.in_device, self.cfg.out_device = cur.in_device, cur.out_device
        self._fill_devices(self.api.currentText())
        self._update_fx()
        now = self.result_config_preview()
        lost = [n for n, m in ((cur.in_device, now.in_device), (cur.out_device, now.out_device)) if n and n != m]
        self.dev_note.setObjectName("warn" if lost else "muted")
        self.dev_note.style().unpolish(self.dev_note)
        self.dev_note.style().polish(self.dev_note)
        self.dev_note.setText("デバイスの変更を検出し、一覧を更新しました。"
                              + (f"\n⚠ 選択していたデバイスが見つかりません: {', '.join(lost)}" if lost else ""))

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
    def __init__(self, backend, cfg: AudioConfig, level_dbfs: float, parent=None,
                 f1: float = 20.0, f2: float = 20000.0, channel: str = "L",
                 duration: float = 2.0):
        super().__init__(parent)
        self.setWindowTitle("レベル確認")
        self.f1, self.f2, self.duration = f1, f2, duration
        self.auto_applied = False
        self._task = None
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
        if channel == "R":
            self.ch.setCurrentIndex(1)
        self.level = QDoubleSpinBox(decimals=1, minimum=-80, maximum=0, suffix=" dBFS")
        self.level.setValue(level_dbfs)
        f.addRow("出力レベル", self.level)
        lay.addLayout(f)

        g = QGroupBox("ゲイン自動校正")
        gl = QVBoxLayout(g)
        r = QHBoxLayout()
        r.addWidget(QLabel("目標ピーク"))
        self.target = QDoubleSpinBox(decimals=1, minimum=-30, maximum=-1, suffix=" dBFS")
        self.target.setValue(-9.0)
        self.target.setToolTip("測定時のマイク入力ピークの目標 (推奨 -12 〜 -6 dBFS)")
        r.addWidget(self.target)
        self.auto_btn = QPushButton("自動調整")
        self.auto_btn.setToolTip("実測と同じ長さのスイープを数回再生し、マイク入力ピークが目標になる出力レベルを求めます。\n"
                                 "低いレベル (-40 dBFS) から段階的に上げます。")
        self.auto_btn.clicked.connect(self._auto)
        r.addWidget(self.auto_btn)
        r.addStretch(1)
        gl.addLayout(r)
        self.auto_lbl = QLabel("")
        self.auto_lbl.setWordWrap(True)
        self.auto_lbl.setObjectName("muted")
        gl.addWidget(self.auto_lbl)
        lay.addWidget(g)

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

    def _auto(self):
        self._stop()
        self.auto_btn.setEnabled(False)
        self.btn.setEnabled(False)
        self.auto_lbl.setText("調整中… (スイープを再生します)")
        ch = "L" if self.ch.currentData() == self.cfg.out_left else "R"
        start = min(self.level.value(), -40.0)
        if hasattr(self.backend, "clear_abort"):
            self.backend.clear_abort()
        self._task = Task(auto_level, self._auto_done, self._auto_failed, self.backend, self.cfg, ch,
                          self.f1, self.f2, start, self.target.value(),
                          duration=self.duration, parent=self)

    def _auto_done(self, res):
        if not self.isVisible():
            return
        self.auto_btn.setEnabled(True)
        self.btn.setEnabled(True)
        self.level.setValue(res.level_dbfs)
        self.auto_applied = True
        trail = " → ".join(f"{lv:.0f}/{pk:.1f}" for lv, pk in res.steps)
        head = ("✔ 調整完了 " + res.note) if res.converged else "⚠ " + res.note
        self.auto_lbl.setText(f"{head}\n出力レベル {res.level_dbfs:.1f} dBFS で入力ピーク {res.peak_dbfs:.1f} dBFS "
                              f"(試行: {trail})")

    def _auto_failed(self, msg):
        self.auto_btn.setEnabled(True)
        self.btn.setEnabled(True)
        self.auto_lbl.setText(f"失敗: {msg}")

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
        t = self._task
        if t is not None and t.is_running():
            # Closing while the auto adjustment still plays sweeps: stop it now
            # instead of letting it play on behind a closed dialog.
            self.backend.abort()
            t.thread.quit()          # leaves the worker's event loop once run() returns
            t.thread.wait(5000)
            if hasattr(self.backend, "clear_abort"):
                self.backend.clear_abort()
        super().done(r)


CAL_FILTER = "校正ファイル (*.mic *.txt *.cal *.frd *.csv);;すべて (*)"
INFO_FILTER = "カップラー情報 (*.xls *.xlsx);;すべて (*)"


class CalibrationDialog(QDialog):
    def __init__(self, backend, cfg: AudioConfig, calib: Calibration, paths: dict, parent=None,
                 fullscale_dbu: float = 10.0):
        super().__init__(parent)
        self.setWindowTitle("校正")
        self.setMinimumWidth(620)
        self.backend, self.cfg = backend, cfg
        self.calib = calib.copy()
        self.paths = dict(paths)
        self._task = None
        lay = QVBoxLayout(self)

        # --- one-step folder load ----------------------------------------
        row = QHBoxLayout()
        b = QPushButton("校正フォルダを読み込む…")
        b.setToolTip("フォルダ内の校正データ (.mic など) とカップラー情報 (.xls) をまとめて読み込みます")
        b.clicked.connect(self._choose_folder)
        row.addWidget(b)
        hint = QLabel("カップラーに付属の校正データ一式 (例: 12345.mic, coupler_information\\12345.xls) を選択")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        row.addWidget(hint, 1)
        lay.addLayout(row)

        g = QGroupBox("補正ファイル (周波数 [Hz], dB の 2 列テキスト / .mic)")
        gf = QFormLayout(g)
        self.mic_lbl = QLabel()
        self.cpl_lbl = QLabel()
        self.info_lbl = QLabel()
        gf.addRow("マイク校正", self._file_row(self.mic_lbl, "mic"))
        gf.addRow("カップラー補正", self._file_row(self.cpl_lbl, "coupler"))
        gf.addRow("カップラー情報", self._file_row(self.info_lbl, "info"))
        self.info_detail = QLabel()
        self.info_detail.setObjectName("muted")
        self.info_detail.setWordWrap(True)
        gf.addRow("", self.info_detail)
        note = QLabel("校正ファイルの値は測定値から差し引かれます (1 kHz を 0 dB として適用)。"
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
        row.addWidget(QLabel("① 校正器"))
        self.ref_spl = QComboBox()
        for sp in (94.0, 114.0):
            self.ref_spl.addItem(f"{sp:.0f} dB SPL @ 1 kHz", sp)
        row.addWidget(self.ref_spl)
        self.cal_btn = QPushButton("校正器で測定 (3 秒)")
        self.cal_btn.clicked.connect(self._run_calibrator)
        row.addWidget(self.cal_btn)
        row.addStretch(1)
        v.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("② 感度"))
        self.sens = QDoubleSpinBox(decimals=2, minimum=0.01, maximum=10000, suffix=" mV/Pa")
        self.sens.setValue(26.9 if not self.calib.coupler_info else
                           float(self.calib.coupler_info.get("sensitivity_mv_pa") or 26.9))
        row.addWidget(self.sens)
        row.addWidget(QLabel("入力フルスケール"))
        self.fs_dbu = QDoubleSpinBox(decimals=1, minimum=-40, maximum=40, suffix=" dBu")
        self.fs_dbu.setValue(fullscale_dbu)
        self.fs_dbu.setToolTip("入力が 0 dBFS (フルスケールのサイン波) になる電圧。\n"
                               "インターフェースの仕様の「最大入力レベル」(その時のゲイン設定) を入力します。")
        row.addWidget(self.fs_dbu)
        b = QPushButton("感度から計算")
        b.clicked.connect(self._from_sensitivity)
        row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)

        self.cal_status = QLabel("")
        self.cal_status.setObjectName("muted")
        self.cal_status.setWordWrap(True)
        v.addWidget(self.cal_status)
        note = QLabel("① は校正器をカップラーに装着し、測定時と同じ入力ゲインで実行します (最も正確)。\n"
                      "② は入力ゲインが既知 (最小ゲインなど仕様値が分かる設定) の場合に使えます。"
                      "マイクの電源 (IEPE/CCP など) による利得も含めて考えてください。"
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
        info = CouplerInfo.from_dict(self.calib.coupler_info)
        if info is None:
            self.info_lbl.setText("なし")
            self.info_detail.setText("")
            return
        self.info_lbl.setText(Path(info.source).name if info.source else "読み込み済み")
        lines = [info.summary()]
        if info.conditions:
            lines.append("校正条件: " + ", ".join(f"{k} {v}" for k, v in info.conditions.items()))
        if info.response_note:
            lines.append(f"周波数特性: {info.response_note}")
        age = info.age_days()
        if age is not None and age > 365:
            lines.append(f"⚠ 校正から {age // 30} か月経過しています")
        self.info_detail.setText("\n".join(lines))

    def _set_response(self, kind: str, path: str) -> bool:
        try:
            cal = load_calibration(path)
        except Exception as e:
            QMessageBox.critical(self, "校正", f"読み込めません:\n{path}\n{e}")
            return False
        if kind == "mic":
            self.calib.mic_cal, self.calib.mic_cal_name = cal, Path(path).name
        else:
            self.calib.coupler_cal, self.calib.coupler_cal_name = cal, Path(path).name
        self.paths[kind] = path
        return True

    def _set_info(self, path: str) -> bool:
        try:
            info = read_coupler_info(path)
        except Exception as e:
            QMessageBox.critical(self, "校正", f"カップラー情報を読み込めません:\n{path}\n{e}")
            return False
        self.calib.coupler_info = info.to_dict()
        self.paths["info"] = path
        if info.sensitivity_mv_pa:
            self.sens.setValue(info.sensitivity_mv_pa)
        return True

    def _choose(self, kind: str):
        start = self.paths.get(kind, "") or self.paths.get("folder", "")
        flt = INFO_FILTER if kind == "info" else CAL_FILTER
        path, _ = QFileDialog.getOpenFileName(self, "ファイルを選択", start, flt)
        if not path:
            return
        ok = self._set_info(path) if kind == "info" else self._set_response(kind, path)
        if ok:
            self._refresh()

    def _choose_folder(self):
        d = QFileDialog.getExistingDirectory(self, "校正フォルダを選択", self.paths.get("folder", ""))
        if d:
            self.load_folder(d)

    def load_folder(self, folder: str) -> CalibrationSet:
        cs = find_calibration_set(folder)
        self.paths["folder"] = folder
        msgs = []
        if cs.response_path and self._set_response("mic", str(cs.response_path)):
            msg = f"マイク校正: {cs.response_path.name} ({cs.response_points} 点)"
            if cs.alternatives:
                msg += "  ※ " + ", ".join(p.name for p in cs.alternatives) + " より詳細なため選択"
            msgs.append(msg)
        if cs.info_path and cs.info:
            self.calib.coupler_info = cs.info.to_dict()
            self.paths["info"] = str(cs.info_path)
            if cs.info.sensitivity_mv_pa:
                self.sens.setValue(cs.info.sensitivity_mv_pa)
            msgs.append(f"カップラー情報: {cs.info_path.name}")
        msgs += cs.messages
        self.cal_status.setText("\n".join(msgs))
        self._refresh()
        return cs

    def _clear(self, kind: str):
        if kind == "mic":
            self.calib.mic_cal, self.calib.mic_cal_name = None, ""
        elif kind == "coupler":
            self.calib.coupler_cal, self.calib.coupler_cal_name = None, ""
        else:
            self.calib.coupler_info = None
        self.paths[kind] = ""
        self._refresh()

    def _from_sensitivity(self):
        off = spl_offset_from_sensitivity(self.sens.value(), self.fs_dbu.value())
        self.offset.setValue(off)
        self.use_spl.setChecked(True)
        self.cal_status.setText(f"感度 {self.sens.value():g} mV/Pa、フルスケール {self.fs_dbu.value():+.1f} dBu "
                                f"→ 94 dB SPL が {94 - off:.2f} dBFS、オフセット {off:.2f} dB")

    def _run_calibrator(self):
        self.cal_btn.setEnabled(False)
        self.cal_status.setText("測定中…")
        ref = self.ref_spl.currentData()
        if hasattr(self.backend, "clear_abort"):
            self.backend.clear_abort()
        self._task = Task(measure_calibrator, self._cal_done, self._cal_failed,
                          self.backend, self.cfg, ref, parent=self)

    def _cal_done(self, res):
        if isinstance(res, tuple):                  # (offset, level) only
            off, level = res
            detail = ""
        else:
            off, level = res.offset_db, res.level_dbfs
            detail = f" [{res.freq_hz:.0f} Hz, SNR {res.snr_db:.0f} dB, 変動 {res.spread_db:.2f} dB]"
            if abs(res.freq_hz - 1000.0) > 20:
                detail += "  ⚠ 1 kHz から外れています。校正器の周波数を確認してください"
        self.offset.setValue(off)
        self.use_spl.setChecked(True)
        msg = f"校正器の読み: {level:.2f} dBFS → オフセット {off:.2f} dB{detail}"
        # implied input full scale for the stated sensitivity (sanity check)
        sens = self.sens.value()
        if sens > 0:
            ref = self.ref_spl.currentData()
            v_rms = sens / 1000 * 10 ** ((ref - 94) / 20)
            fs_dbu = 20 * np.log10(v_rms / 0.7745967) - level
            msg += f"  (感度 {sens:g} mV/Pa なら入力フルスケール ≈ {fs_dbu:+.1f} dBu)"
        self.cal_status.setText(msg)
        self.cal_btn.setEnabled(True)

    def _cal_failed(self, msg):
        self.cal_status.setText(f"失敗: {msg}")
        self.cal_btn.setEnabled(True)

    def values(self) -> tuple[Calibration, dict]:
        self.calib.spl_offset_db = self.offset.value() if self.use_spl.isChecked() else 0.0
        self.calib.spl_calibrated = self.use_spl.isChecked()
        self.paths["fullscale_dbu"] = self.fs_dbu.value()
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
        self.snr = QDoubleSpinBox(decimals=1, minimum=0, maximum=40, suffix=" dB")
        self.snr.setValue(w.min_snr_db)
        self.snr.setToolTip("ノイズ床から推定した SNR がこの値未満の周波数は表示しません。0 で無効 (すべて表示)。")
        f.addRow("最小 SNR", self.snr)
        note = QLabel("ピーク後の窓が長いほど低域の分解能が上がり、ノイズの影響は増えます。\n"
                      "カップラー測定では 100〜500 ms が目安です。")
        note.setObjectName("muted")
        f.addRow(note)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def value(self) -> WindowConfig:
        return WindowConfig(self.pre.value(), self.post.value(), self.taper.value(), self.snr.value())
