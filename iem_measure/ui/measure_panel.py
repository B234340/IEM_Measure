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
    mode: str = "fr"         # "fr" = frequency response, "z" = impedance, "room" = sound field
    series_ohm: float = 100.0
    room_post_ms: float = 1000.0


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
        self.mode = QComboBox()
        self.mode.addItem("周波数特性 (SPL)", "fr")
        self.mode.addItem("音場 (スピーカー / 部屋)", "room")
        self.mode.addItem("空間特性 (2 マイク)", "spatial")
        self.mode.addItem("インピーダンス", "z")
        self.mode.setToolTip("音場: スピーカー/部屋をマイクで測定し、残響 (RT60)・明瞭度・\n"
                             "スペクトログラムを解析します。\n"
                             "空間特性: 左右のマイクでクロストーク・L/R マッチング・定位を測定します。\n"
                             "インピーダンス: 直列抵抗を介して IEM を駆動し、\n"
                             "負荷側とドライバ側の電圧から Z = R·H/(1−H) を求めます")
        f.addRow("種類", self.mode)
        self.z_r = QDoubleSpinBox(decimals=1, minimum=1, maximum=10000, suffix=" Ω")
        self.z_r.setValue(100.0)
        self.z_r.setToolTip("出力と IEM の間に直列に入れる抵抗の値")
        f.addRow("直列抵抗", self.z_r)
        self.z_hint = QLabel("接続: 出力 ─ [R] ─ IEM 両端 → 入力 ch1 (負荷側)、\n"
                             "ドライバ側 → 入力 ch2 (基準)。\n"
                             "デバイス設定で「ループバック基準を使う」を有効にしてください。")
        self.z_hint.setObjectName("muted")
        self.z_hint.setWordWrap(True)
        f.addRow(self.z_hint)
        self.room_post = QDoubleSpinBox(decimals=0, minimum=100, maximum=5000, singleStep=100,
                                        suffix=" ms")
        self.room_post.setValue(1000.0)
        self.room_post.setToolTip("周波数特性の解析窓 (ピーク後)。残響解析は記録された IR 全体を使います")
        f.addRow("解析窓 (残響用)", self.room_post)
        self.room_hint = QLabel("スピーカー/部屋をマイクで測定します。後無音 (gap) は\n"
                                "解析窓 + 0.3 秒以上に自動で延長されます。\n"
                                "残響時間・明瞭度・スペクトログラムは「音場 (残響)」タブに表示されます。")
        self.room_hint.setObjectName("muted")
        self.room_hint.setWordWrap(True)
        f.addRow(self.room_hint)
        self.spatial_hint = QLabel("L/R 出力を IEM/ヘッドホンへ、左耳マイク → 入力 ch1、\n"
                                   "右耳マイク → 入力 ch2 (基準入力) に接続します。\n"
                                   "デバイス設定で「ループバック基準を使う」を有効にしてください。\n"
                                   "チャンネルで L / R / L→R を選択できます。\n"
                                   "L / R 単独は片方向のクロストークのみ、L→R では L/R マッチングと\n"
                                   "中央定位 (ILD/ITD) も測定します (マイク感度はそろえてください)。")
        self.spatial_hint.setObjectName("muted")
        self.spatial_hint.setWordWrap(True)
        f.addRow(self.spatial_hint)
        self._form = f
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
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self._mode_changed()

    # ------------------------------------------------------------------
    def _mode_changed(self, *_):
        mode = self.mode.currentData()
        z, room, spatial = mode == "z", mode == "room", mode == "spatial"
        for w, visible in ((self.z_r, z), (self.z_hint, z),
                           (self.room_post, room), (self.room_hint, room),
                           (self.spatial_hint, spatial)):
            w.setVisible(visible)
            label = self._form.labelForField(w)
            if label is not None:
                label.setVisible(visible)
        if spatial:
            text = "空間特性測定"
        elif z:
            text = "インピーダンス測定"
        elif room:
            text = "音場測定"
        else:
            text = "測定開始"
        self.start_btn.setText(f"▶  {text}  (F5)")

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
        mode = self.mode.currentData()
        val = self.ch_group.checkedButton().property("val")
        if mode == "spatial":
            chans = ["LR"] if val == "LR" else [val]
        else:
            chans = ["L", "R"] if val == "LR" else [val]
        return Job(name=self.name.text().strip() or "IEM", channels=chans,
                   seatings=self.seatings.value(), auto_average=self.auto_avg.isChecked(),
                   mode=mode, series_ohm=self.z_r.value(),
                   room_post_ms=self.room_post.value())

    def set_busy(self, busy: bool, text: str = "") -> None:
        self.start_btn.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)
        self.progress.setRange(0, 0 if busy else 1)
        if text:
            self.status.setText(text)
