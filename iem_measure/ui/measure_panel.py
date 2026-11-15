"""Left-hand measurement control panel."""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QProgressBar,
                               QPushButton, QRadioButton, QSpinBox, QVBoxLayout, QWidget)

from ..dsp.sweep import SweepConfig

LENGTHS = [("約 0.5 秒", 0.5), ("約 1 秒", 1.0), ("約 2 秒", 2.0), ("約 4 秒", 4.0), ("約 8 秒", 8.0)]


@dataclass
class Job:
    name: str
    channels: list[str]      # e.g. ["L", "R"]
    seatings: int            # number of (re)seatings
    auto_average: bool


class MeasurePanel(QWidget):
    measureRequested = Signal()
    cancelRequested = Signal()
    audioSettingsRequested = Signal()
    levelCheckRequested = Signal()
    calibrationRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(8)

        # --- device ------------------------------------------------------
        g = QGroupBox("オーディオ")
        v = QVBoxLayout(g)
        self.dev_label = QLabel("-")
        self.dev_label.setWordWrap(True)
        self.dev_label.setObjectName("muted")
        v.addWidget(self.dev_label)
        row = QHBoxLayout()
        b = QPushButton("デバイス設定…")
        b.clicked.connect(self.audioSettingsRequested)
        row.addWidget(b)
        b = QPushButton("レベル確認…")
        b.setToolTip("テスト信号を出しながら入力レベルを確認します")
        b.clicked.connect(self.levelCheckRequested)
        row.addWidget(b)
        v.addLayout(row)
        row = QHBoxLayout()
        self.cal_label = QLabel("-")
        self.cal_label.setWordWrap(True)
        self.cal_label.setObjectName("muted")
        row.addWidget(self.cal_label, 1)
        b = QPushButton("校正…")
        b.setToolTip("マイク校正ファイル / カップラー補正 / SPL 校正")
        b.clicked.connect(self.calibrationRequested)
        row.addWidget(b)
        v.addLayout(row)
        lay.addWidget(g)

        # --- sweep -------------------------------------------------------
        g = QGroupBox("スイープ")
        f = QFormLayout(g)
        f.setLabelAlignment(Qt.AlignRight)
        self.length = QComboBox()
        for text, val in LENGTHS:
            self.length.addItem(text, val)
        f.addRow("長さ", self.length)
        self.f1 = QDoubleSpinBox(decimals=1, minimum=1, maximum=1000, suffix=" Hz")
        self.f2 = QDoubleSpinBox(decimals=0, minimum=1000, maximum=96000, suffix=" Hz", singleStep=1000)
        rowf = QHBoxLayout()
        rowf.addWidget(self.f1)
        rowf.addWidget(QLabel("→"))
        rowf.addWidget(self.f2)
        f.addRow("範囲", rowf)
        self.level = QDoubleSpinBox(decimals=1, minimum=-80, maximum=0, suffix=" dBFS", singleStep=1)
        self.level.setToolTip("サイン波ピークの出力レベル (0 dBFS = フルスケール)")
        f.addRow("出力レベル", self.level)
        self.repeats = QSpinBox(minimum=1, maximum=32)
        self.repeats.setToolTip("同じ装着状態で繰り返して同期加算します (S/N 改善)")
        f.addRow("同期加算", self.repeats)
        self.gap = QDoubleSpinBox(decimals=2, minimum=0.2, maximum=5, singleStep=0.1, suffix=" s")
        self.gap.setToolTip("各スイープ後の無音。デバイス遅延 + 残響より長くしてください")
        f.addRow("後無音", self.gap)
        lay.addWidget(g)

        # --- measurement ----------------------------------------------------
        g = QGroupBox("測定")
        v = QVBoxLayout(g)
        f = QFormLayout()
        f.setLabelAlignment(Qt.AlignRight)
        self.name = QLineEdit("IEM")
        self.name.setPlaceholderText("例: 自作IEM v2")
        f.addRow("名前", self.name)
        rowc = QHBoxLayout()
        self.ch_group = QButtonGroup(self)
        for i, (text, val) in enumerate((("L", "L"), ("R", "R"), ("L → R", "LR"))):
            rb = QRadioButton(text)
            rb.setProperty("val", val)
            self.ch_group.addButton(rb, i)
            rowc.addWidget(rb)
        self.ch_group.button(2).setChecked(True)
        f.addRow("チャンネル", rowc)
        self.seatings = QSpinBox(minimum=1, maximum=20)
        self.seatings.setToolTip("装着し直して繰り返し測定します。各回の間に確認ダイアログが出ます")
        f.addRow("装着回数", self.seatings)
        self.auto_avg = QCheckBox("完了後に平均を作成")
        self.auto_avg.setChecked(True)
        f.addRow("", self.auto_avg)
        v.addLayout(f)
        self.start_btn = QPushButton("▶  測定開始  (F5)")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self.measureRequested)
        v.addWidget(self.start_btn)
        self.cancel_btn = QPushButton("中止")
        self.cancel_btn.clicked.connect(self.cancelRequested)
        self.cancel_btn.setEnabled(False)
        v.addWidget(self.cancel_btn)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setMaximumHeight(6)
        self.progress.setRange(0, 1)
        v.addWidget(self.progress)
        self.status = QLabel("準備完了")
        self.status.setWordWrap(True)
        v.addWidget(self.status)
        self.warn = QLabel("")
        self.warn.setObjectName("warn")
        self.warn.setWordWrap(True)
        v.addWidget(self.warn)
        lay.addWidget(g)
        lay.addStretch(1)

    # ------------------------------------------------------------------
    def sweep_config(self) -> SweepConfig:
        return SweepConfig(f1=self.f1.value(), f2=self.f2.value(), duration=self.length.currentData(),
                           level_dbfs=self.level.value(), repeats=self.repeats.value(),
                           gap=self.gap.value())

    def set_sweep_config(self, c: SweepConfig) -> None:
        idx = min(range(len(LENGTHS)), key=lambda i: abs(LENGTHS[i][1] - c.duration))
        self.length.setCurrentIndex(idx)
        self.f1.setValue(c.f1)
        self.f2.setValue(c.f2)
        self.level.setValue(c.level_dbfs)
        self.repeats.setValue(c.repeats)
        self.gap.setValue(c.gap)

    def job(self) -> Job:
        val = self.ch_group.checkedButton().property("val")
        chans = ["L", "R"] if val == "LR" else [val]
        return Job(name=self.name.text().strip() or "IEM", channels=chans,
                   seatings=self.seatings.value(), auto_average=self.auto_avg.isChecked())

    def set_busy(self, busy: bool, text: str = "") -> None:
        self.start_btn.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)
        self.progress.setRange(0, 0 if busy else 1)
        if text:
            self.status.setText(text)
