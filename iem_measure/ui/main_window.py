"""Main window."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (QApplication, QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox,
                               QFileDialog, QHBoxLayout, QInputDialog, QLabel, QMainWindow,
                               QMessageBox, QPushButton, QScrollArea, QSplitter, QTabWidget,
                               QToolBar, QVBoxLayout, QWidget)

from .. import APP_NAME, __version__
from ..audio.backend import SIM_HOSTAPI, AudioConfig, create_backend
from ..audio.winfx import enhancement_warnings
from ..audio.simulated import SIM_IN, SIM_OUT, SimulatedBackend
from ..dsp.analysis import WindowConfig, find_peak, group_delay_ms, thd_ratio
from ..dsp.curves import average_db, normalization_offset, smooth_db, smooth_linear
from ..dsp.grid import GRID, value_at
from ..dsp.room import OCTAVE_CENTERS, analyze_room
from ..dsp.sweep import SweepConfig
from ..dsp.transient import analyze_transient
from ..fileio import (export_csv, export_distortion_csv, export_impedance_csv, export_ir_wav,
                      export_rew_text, export_spatial_csv, load_calibration, load_curve_on_grid)
from ..measure import (Calibration, ImpedanceRequest, MeasureRequest, SpatialRequest, reanalyze,
                       run_impedance_measurement, run_measurement, run_spatial_measurement)
from ..model import (KIND_DERIVED, KIND_IMPORT, KIND_MEAS, KIND_TARGET, PALETTE, Trace,
                     load_project, save_project)
from .devicewatch import DeviceWatcher
from .dialogs import AudioSettingsDialog, CalibrationDialog, LevelCheckDialog, WindowDialog
from .measure_panel import MeasurePanel
from .paths import data_dir, settings as app_settings
from .plots import CurveSpec, DecayPlot, FreqPlot, IRPlot, SpectrogramPlot, TransientPlot
from .theme import THEMES, apply_theme
from .trace_list import TraceList
from .worker import Task

PROJECT_EXT = ".iemproj"
SMOOTHING = [("なし", 0), ("1/48 oct", 48), ("1/24 oct", 24), ("1/12 oct", 12),
             ("1/6 oct", 6), ("1/3 oct", 3), ("1/1 oct", 1)]
NORMS = [("正規化なし", "none", None), ("1 kHz = 0 dB", "freq", 1000.0), ("500 Hz = 0 dB", "freq", 500.0),
         ("指定周波数", "freq", None), ("300–3k 平均 = 0 dB", "band", None)]
DIST_MODES = [("THD [%]", "thd_pct"), ("THD [dB]", "thd_db"),
              ("各次高調波 [%] (選択中)", "harm_pct"), ("基本波と高調波 [dB] (選択中)", "harm_lvl")]


def _safe_filename(s: str) -> str:
    return re.sub(r'[\\/:*?"<>|]+', "_", s).strip() or "trace"


class MainWindow(QMainWindow):
    def __init__(self, asio_enabled: bool = False, open_path: str | None = None):
        super().__init__()
        self._open_path = open_path
        self.settings = app_settings()
        self.asio_enabled = asio_enabled
        self.theme = THEMES.get(self.settings.value("theme", "dark"), THEMES["dark"])
        self.traces: list[Trace] = []
        self.target_id: str | None = None
        self.project_path: str | None = None
        self.dirty = False
        self._task: Task | None = None
        self._queue: list[dict] = []
        self._job_traces: list[Trace] = []
        self._job = None
        self._cancel = False
        self._room_cache = None
        self._transient_cache = None

        self.sim = SimulatedBackend()
        self.real, self.real_err = create_backend()
        self.audio = self._load_json("audio", AudioConfig)
        if self.audio.hostapi != SIM_HOSTAPI and self.real is None:
            self.audio.hostapi = SIM_HOSTAPI
        if self.audio.hostapi == SIM_HOSTAPI:
            self.audio.in_device, self.audio.out_device = SIM_IN, SIM_OUT
        self.window_cfg = self._load_json("window", WindowConfig)
        self.calib, self.cal_paths = self._load_calibration()

        self.setWindowTitle(APP_NAME)
        self.resize(1400, 860)
        self.setAcceptDrops(True)
        self._build_ui()
        self._build_menus()
        self.panel.set_sweep_config(self._load_json("sweep", SweepConfig))
        self._restore_view()
        self._update_info()
        geo = self.settings.value("geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        QTimer.singleShot(0, self._restore_autosave)
        self._settings_dlg = None
        self._fx_asked: set = set()
        self._watcher = None
        if self.real is not None:
            self._watcher = DeviceWatcher(self.real, parent=self)
            self._watcher.changed.connect(self._devices_changed)
            self._watcher.start()

    # ------------------------------------------------------------------ settings
    def _load_json(self, key, cls):
        raw = self.settings.value(key, "")
        try:
            return cls.from_dict(json.loads(raw)) if raw else cls()
        except Exception:
            return cls()

    def _load_calibration(self):
        raw = self.settings.value("calib", "")
        d = json.loads(raw) if raw else {}
        c = Calibration(spl_offset_db=float(d.get("spl_offset_db", 0.0)),
                        spl_calibrated=bool(d.get("spl_calibrated", False)),
                        coupler_info=d.get("coupler_info") or None)
        paths = {"mic": d.get("mic", ""), "coupler": d.get("coupler", ""), "info": d.get("info", ""),
                 "folder": d.get("folder", ""), "fullscale_dbu": float(d.get("fullscale_dbu", 10.0))}
        for kind in ("mic", "coupler"):
            p = paths[kind]
            if p and Path(p).exists():
                try:
                    cal = load_calibration(p)
                    if kind == "mic":
                        c.mic_cal, c.mic_cal_name = cal, Path(p).name
                    else:
                        c.coupler_cal, c.coupler_cal_name = cal, Path(p).name
                except Exception:
                    paths[kind] = ""
        return c, paths

    def _save_settings(self):
        s = self.settings
        s.setValue("audio", json.dumps(self.audio.to_dict()))
        s.setValue("sweep", json.dumps(self.panel.sweep_config().to_dict()))
        s.setValue("window", json.dumps(self.window_cfg.to_dict()))
        s.setValue("calib", json.dumps({"spl_offset_db": self.calib.spl_offset_db,
                                        "spl_calibrated": self.calib.spl_calibrated,
                                        "mic": self.cal_paths.get("mic", ""),
                                        "coupler": self.cal_paths.get("coupler", ""),
                                        "info": self.cal_paths.get("info", ""),
                                        "folder": self.cal_paths.get("folder", ""),
                                        "fullscale_dbu": self.cal_paths.get("fullscale_dbu", 10.0),
                                        "coupler_info": self.calib.coupler_info}, ensure_ascii=False))
        s.setValue("view", json.dumps(self._view_state()))
        s.setValue("theme", self.theme.name)
        s.setValue("asio", self.asio_enabled)
        s.setValue("geometry", self.saveGeometry())
        s.setValue("splitter", self.splitter.saveState())

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        tb = QToolBar("表示")
        tb.setMovable(False)
        self.addToolBar(tb)
        tb.addWidget(QLabel(" スムージング "))
        self.smooth = QComboBox()
        for t, v in SMOOTHING:
            self.smooth.addItem(t, v)
        tb.addWidget(self.smooth)
        tb.addSeparator()
        self.norm = QComboBox()
        for t, mode, f in NORMS:
            self.norm.addItem(t, (mode, f))
        tb.addWidget(self.norm)
        self.norm_freq = QDoubleSpinBox(decimals=0, minimum=10, maximum=40000, suffix=" Hz")
        self.norm_freq.setValue(1000)
        self.norm_freq.setVisible(False)
        tb.addWidget(self.norm_freq)
        tb.addSeparator()
        tb.addWidget(QLabel(" ターゲット "))
        self.target_combo = QComboBox()
        self.target_combo.setMinimumWidth(150)
        tb.addWidget(self.target_combo)
        self.deviation = QCheckBox("差分表示")
        self.deviation.setToolTip("ターゲットとの差 (測定 − ターゲット) を表示")
        tb.addWidget(self.deviation)
        tb.addSeparator()
        b = QPushButton("Y 自動")
        b.setToolTip("表示中のトレースに合わせて縦軸を調整 (Ctrl+F)")
        b.clicked.connect(self.fit_view)
        tb.addWidget(b)
        b = QPushButton("全体")
        b.setToolTip("横軸を 20 Hz – 20 kHz に戻す")
        b.clicked.connect(self.reset_x)
        tb.addWidget(b)

        self.panel = MeasurePanel()
        scroll = QScrollArea()
        scroll.setWidget(self.panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(300)
        scroll.setFrameShape(QScrollArea.NoFrame)

        self.tabs = QTabWidget()
        self.fr_plot = FreqPlot(self.theme, "レベル [dB]")
        self.tabs.addTab(self.fr_plot, "周波数特性")

        # phase tab
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(4, 4, 4, 4)
        row = QHBoxLayout()
        self.phase_mode = QComboBox()
        self.phase_mode.addItem("位相 [deg]", "phase")
        self.phase_mode.addItem("群遅延 [ms]", "gd")
        row.addWidget(self.phase_mode)
        row.addStretch(1)
        v.addLayout(row)
        self.phase_plot = FreqPlot(self.theme, "位相 [deg]")
        v.addWidget(self.phase_plot, 1)
        self.tabs.addTab(w, "位相 / 群遅延")

        # IR tab
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(4, 4, 4, 4)
        row = QHBoxLayout()
        self.ir_etc = QCheckBox("ETC (dB)")
        row.addWidget(self.ir_etc)
        row.addWidget(QLabel("表示範囲"))
        self.ir_span = QComboBox()
        for t, val in (("-2〜10 ms", (-2, 10)), ("-5〜50 ms", (-5, 50)), ("-10〜300 ms", (-10, 300)),
                       ("-20〜1000 ms", (-20, 1000))):
            self.ir_span.addItem(t, val)
        self.ir_span.setCurrentIndex(1)
        row.addWidget(self.ir_span)
        self.ir_info = QLabel("")
        self.ir_info.setObjectName("muted")
        row.addWidget(self.ir_info, 1)
        b = QPushButton("窓を変えて再解析…")
        b.clicked.connect(lambda: self._reanalyze(self.trace_list.selected_ids()))
        row.addWidget(b)
        v.addLayout(row)
        self.ir_plot = IRPlot(self.theme)
        v.addWidget(self.ir_plot, 1)
        self.tabs.addTab(w, "インパルス応答")

        # distortion tab
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(4, 4, 4, 4)
        row = QHBoxLayout()
        self.dist_mode = QComboBox()
        for t, m in DIST_MODES:
            self.dist_mode.addItem(t, m)
        row.addWidget(self.dist_mode)
        note = QLabel("横軸は基本波の周波数。ノイズフロア付近の値は信頼できません (出力レベルを上げて確認)。")
        note.setObjectName("muted")
        row.addWidget(note, 1)
        v.addLayout(row)
        self.dist_plot = FreqPlot(self.theme, "THD [%]", log_y=True)
        self.dist_plot_db = FreqPlot(self.theme, "[dB]")
        v.addWidget(self.dist_plot, 1)
        v.addWidget(self.dist_plot_db, 1)
        self.dist_plot_db.hide()
        self.tabs.addTab(w, "歪み (THD)")

        # impedance tab
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(4, 4, 4, 4)
        row = QHBoxLayout()
        note = QLabel("Z = R × H / (1 − H)、H = 負荷側電圧 / 基準電圧。横軸は周波数。")
        note.setObjectName("muted")
        row.addWidget(note, 1)
        v.addLayout(row)
        self.z_plot = FreqPlot(self.theme, "インピーダンス [Ω]", log_y=True)
        self.z_phase_plot = FreqPlot(self.theme, "インピーダンス位相 [deg]")
        v.addWidget(self.z_plot, 2)
        v.addWidget(self.z_phase_plot, 1)
        self.z_tab_index = self.tabs.addTab(w, "インピーダンス")

        # room / sound-field tab
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(4, 4, 4, 4)
        row = QHBoxLayout()
        self.room_info = QLabel("")
        self.room_info.setObjectName("muted")
        row.addWidget(self.room_info, 1)
        row.addWidget(QLabel("帯域"))
        self.room_band = QComboBox()
        self.room_band.addItem("広帯域", None)
        for c in OCTAVE_CENTERS:
            self.room_band.addItem(f"{c:g} Hz", c)
        row.addWidget(self.room_band)
        row.addWidget(QLabel("表示"))
        self.room_mode = QComboBox()
        self.room_mode.addItem("減衰カーブ (RT60)", "decay")
        self.room_mode.addItem("スペクトログラム", "spec")
        row.addWidget(self.room_mode)
        v.addLayout(row)
        self.room_metrics = QLabel("")
        self.room_metrics.setWordWrap(True)
        v.addWidget(self.room_metrics)
        self.room_bands_label = QLabel("")
        self.room_bands_label.setObjectName("muted")
        self.room_bands_label.setWordWrap(True)
        v.addWidget(self.room_bands_label)
        self.room_decay_plot = DecayPlot(self.theme)
        self.room_spec_plot = SpectrogramPlot(self.theme)
        self.room_rt60_plot = FreqPlot(self.theme, "RT60 [s]")
        self.room_rt60_plot.getPlotItem().getAxis("left").enableAutoSIPrefix(False)
        self.room_rt60_plot.set_x_range(80, 8000)
        self.room_spec_plot.hide()
        v.addWidget(self.room_decay_plot, 2)
        v.addWidget(self.room_spec_plot, 2)
        v.addWidget(self.room_rt60_plot, 1)
        self.room_tab_index = self.tabs.addTab(w, "音場 (残響)")

        # spatial characteristics tab
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(4, 4, 4, 4)
        row = QHBoxLayout()
        self.spatial_info = QLabel("")
        self.spatial_info.setObjectName("muted")
        row.addWidget(self.spatial_info, 1)
        row.addWidget(QLabel("表示"))
        self.spatial_mode = QComboBox()
        for text, key in (("クロストーク [dB]", "xt"),
                          ("L/R レベル差 [dB]", "match_db"),
                          ("L/R 位相差 [deg]", "match_phase"),
                          ("中心定位 ILD [dB]", "ild"),
                          ("中心定位 ITD [ms]", "itd")):
            self.spatial_mode.addItem(text, key)
        row.addWidget(self.spatial_mode)
        v.addLayout(row)
        self.spatial_metrics = QLabel("")
        self.spatial_metrics.setWordWrap(True)
        v.addWidget(self.spatial_metrics)
        self.spatial_plot = FreqPlot(self.theme, "クロストーク [dB]")
        v.addWidget(self.spatial_plot, 1)
        note = QLabel("左右 2 本のマイク (左耳 ch1 / 右耳 ch2) の特性差。"
                      "マイク感度をそろえてください。クロストークは低いほど分離が良好です。")
        note.setObjectName("muted")
        note.setWordWrap(True)
        v.addWidget(note)
        self.spatial_tab_index = self.tabs.addTab(w, "空間特性")

        # transient response tab
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(4, 4, 4, 4)
        row = QHBoxLayout()
        self.transient_info = QLabel("")
        self.transient_info.setObjectName("muted")
        row.addWidget(self.transient_info, 1)
        row.addWidget(QLabel("表示"))
        self.transient_mode = QComboBox()
        self.transient_mode.addItem("ステップ応答", "step")
        self.transient_mode.addItem("CSD (スペクトログラム)", "csd")
        row.addWidget(self.transient_mode)
        row.addWidget(QLabel("範囲"))
        self.transient_range = QComboBox()
        for text, ms in (("〜5 ms", 5.0), ("〜10 ms", 10.0), ("〜20 ms", 20.0), ("〜50 ms", 50.0)):
            self.transient_range.addItem(text, ms)
        self.transient_range.setCurrentIndex(2)
        row.addWidget(self.transient_range)
        v.addLayout(row)
        self.transient_metrics = QLabel("")
        self.transient_metrics.setWordWrap(True)
        v.addWidget(self.transient_metrics)
        self.transient_step_plot = TransientPlot(self.theme)
        self.transient_spec_plot = SpectrogramPlot(self.theme)
        self.transient_spec_plot.hide()
        v.addWidget(self.transient_step_plot, 1)
        v.addWidget(self.transient_spec_plot, 1)
        note = QLabel("IR から合成したステップ応答 (最大 = 100%)。低域の帯域制限により"
                      "数 ms 以降はゆっくりドループします。減衰時間は 200 Hz ハイパス後の"
                      "包絡線、CSD は最大 5 ms 窓の短時間 FFT です。")
        note.setObjectName("muted")
        note.setWordWrap(True)
        v.addWidget(note)
        self.transient_tab_index = self.tabs.addTab(w, "過渡応答")

        self.trace_list = TraceList()
        self.trace_list.setMinimumWidth(240)

        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.addWidget(scroll)
        self.splitter.addWidget(self.tabs)
        self.splitter.addWidget(self.trace_list)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([320, 840, 260])
        st = self.settings.value("splitter")
        if st is not None:
            self.splitter.restoreState(st)
        self.setCentralWidget(self.splitter)

        self.info_label = QLabel()
        self.info_label.setObjectName("muted")
        self.statusBar().addPermanentWidget(self.info_label)

        # signals
        self.panel.measureRequested.connect(self.start_measurement)
        self.panel.cancelRequested.connect(self.cancel_measurement)
        self.panel.audioSettingsRequested.connect(self.audio_settings)
        self.panel.levelCheckRequested.connect(self.level_check)
        self.panel.calibrationRequested.connect(self.calibration)
        self.trace_list.changed.connect(self._traces_edited)
        self.trace_list.currentChanged.connect(lambda _t: self.refresh_plots(fit=False))
        self.trace_list.actionRequested.connect(self._trace_action)
        for wdg in (self.smooth, self.norm, self.phase_mode, self.ir_span, self.dist_mode,
                    self.target_combo, self.spatial_mode):
            wdg.currentIndexChanged.connect(self._view_changed)
        self.room_band.currentIndexChanged.connect(self._room_view_changed)
        self.room_mode.currentIndexChanged.connect(self._room_view_changed)
        self.transient_mode.currentIndexChanged.connect(self._transient_view_changed)
        self.transient_range.currentIndexChanged.connect(self._transient_view_changed)
        self.norm_freq.valueChanged.connect(self._view_changed)
        self.deviation.toggled.connect(self._view_changed)
        self.ir_etc.toggled.connect(self._view_changed)

    def _build_menus(self):
        mb = self.menuBar()

        def act(menu, text, slot, shortcut=None, tip=None):
            a = QAction(text, self)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            if tip:
                a.setStatusTip(tip)
            a.triggered.connect(slot)
            menu.addAction(a)
            return a

        m = mb.addMenu("ファイル(&F)")
        act(m, "新規プロジェクト", self.new_project, "Ctrl+N")
        act(m, "開く…", self.open_project, "Ctrl+O")
        act(m, "保存", self.save_project, "Ctrl+S")
        act(m, "名前を付けて保存…", self.save_project_as, "Ctrl+Shift+S")
        m.addSeparator()
        act(m, "周波数特性をインポート…", self.import_curves, "Ctrl+I",
            "REW テキスト / CSV (AutoEQ, squig.link) などを読み込み")
        act(m, "ターゲットカーブを読み込む…", self.import_target)
        m.addSeparator()
        act(m, "選択トレースをエクスポート…", lambda: self._export_fr(self.trace_list.selected_ids()), "Ctrl+E")
        act(m, "グラフを画像で保存…", self.save_plot_image, "Ctrl+Shift+E")
        m.addSeparator()
        act(m, "終了", self.close, "Ctrl+Q")

        m = mb.addMenu("測定(&M)")
        self.act_measure = act(m, "測定開始", self.start_measurement, "F5")
        act(m, "中止", self.cancel_measurement, "Esc")
        m.addSeparator()
        act(m, "レベル確認…", self.level_check, "Ctrl+L")
        act(m, "校正…", self.calibration)
        act(m, "オーディオデバイス設定…", self.audio_settings, "Ctrl+,")
        act(m, "解析窓の既定値…", self.default_window)

        m = mb.addMenu("トレース(&T)")
        act(m, "名前を変更", self.trace_list.edit_current_name, "F2")
        act(m, "平均を作成", lambda: self._trace_action("average", self.trace_list.selected_ids()), "Ctrl+M")
        act(m, "差分を作成 (A − B)", lambda: self._trace_action("difference", self.trace_list.selected_ids()))
        act(m, "削除", lambda: self._trace_action("delete", self.trace_list.selected_ids()), "Delete")
        act(m, "すべて表示", lambda: self._trace_action("show_all", []))

        m = mb.addMenu("表示(&V)")
        act(m, "縦軸を自動調整", self.fit_view, "Ctrl+F")
        act(m, "横軸をリセット", self.reset_x, "Ctrl+0")
        m.addSeparator()
        g = QActionGroup(self)
        for name, label in (("dark", "ダークテーマ"), ("light", "ライトテーマ")):
            a = QAction(label, self, checkable=True)
            a.setChecked(self.theme.name == name)
            a.triggered.connect(lambda _=False, n=name: self.set_theme(n))
            g.addAction(a)
            m.addAction(a)

        m = mb.addMenu("ヘルプ(&H)")
        act(m, "使い方", self.show_help, "F1")
        act(m, "バージョン情報", self.show_about)

    # ------------------------------------------------------------------ view state
    def _view_state(self) -> dict:
        return {"smoothing": self.smooth.currentData(), "norm": self.norm.currentIndex(),
                "norm_freq": self.norm_freq.value(), "deviation": self.deviation.isChecked(),
                "phase_mode": self.phase_mode.currentIndex(), "dist_mode": self.dist_mode.currentIndex(),
                "ir_etc": self.ir_etc.isChecked(), "ir_span": self.ir_span.currentIndex(),
                "room_band": self.room_band.currentIndex(), "room_mode": self.room_mode.currentIndex(),
                "spatial_mode": self.spatial_mode.currentIndex(),
                "transient_mode": self.transient_mode.currentIndex(),
                "transient_range": self.transient_range.currentIndex(),
                "target": self.target_id, "tab": self.tabs.currentIndex()}

    def _restore_view(self, d: dict | None = None):
        if d is None:
            raw = self.settings.value("view", "")
            d = json.loads(raw) if raw else {"smoothing": 12}
        widgets = (self.smooth, self.norm, self.norm_freq, self.deviation, self.phase_mode,
                   self.dist_mode, self.ir_etc, self.ir_span, self.room_band, self.room_mode,
                   self.spatial_mode, self.transient_mode, self.transient_range)
        for w in widgets:
            w.blockSignals(True)
        i = self.smooth.findData(d.get("smoothing", 12))
        self.smooth.setCurrentIndex(max(i, 0))
        self.norm.setCurrentIndex(int(d.get("norm", 0)))
        self.norm_freq.setValue(float(d.get("norm_freq", 1000)))
        self.deviation.setChecked(bool(d.get("deviation", False)))
        self.phase_mode.setCurrentIndex(int(d.get("phase_mode", 0)))
        self.dist_mode.setCurrentIndex(int(d.get("dist_mode", 0)))
        self.ir_etc.setChecked(bool(d.get("ir_etc", False)))
        self.ir_span.setCurrentIndex(int(d.get("ir_span", 1)))
        self.room_band.setCurrentIndex(int(d.get("room_band", 0)))
        self.room_mode.setCurrentIndex(int(d.get("room_mode", 0)))
        self.spatial_mode.setCurrentIndex(int(d.get("spatial_mode", 0)))
        self.transient_mode.setCurrentIndex(int(d.get("transient_mode", 0)))
        self.transient_range.setCurrentIndex(int(d.get("transient_range", 2)))
        if "tab" in d:
            self.tabs.setCurrentIndex(int(d["tab"]))
        for w in widgets:
            w.blockSignals(False)
        self.norm_freq.setVisible(self.norm.currentData()[0] == "freq" and self.norm.currentData()[1] is None)
        self.target_id = d.get("target")
        self._room_view_changed()
        self._transient_view_changed()

    def _view_changed(self, *_):
        sender = self.sender()
        if sender is self.target_combo:
            self.target_id = self.target_combo.currentData()
        mode, f = self.norm.currentData()
        self.norm_freq.setVisible(mode == "freq" and f is None)
        fit = sender in (self.norm, self.deviation, self.target_combo, self.dist_mode,
                         self.phase_mode, self.spatial_mode)
        self.refresh_plots(fit=fit)

    def _traces_edited(self):
        self.dirty = True
        self._update_target_combo()
        self.refresh_plots(fit=False)
        self._update_title()

    # ------------------------------------------------------------------ plotting
    def _norm_params(self):
        mode, f = self.norm.currentData()
        if mode == "freq" and f is None:
            f = self.norm_freq.value()
        return mode, f or 1000.0

    def _display_curve(self, t: Trace, sm: int) -> np.ndarray:
        y = smooth_db(t.display_mag(), sm)
        mode, f = self._norm_params()
        return y + normalization_offset(y, mode, f, (300.0, 3000.0), 0.0)

    def _target(self) -> Trace | None:
        return next((t for t in self.traces if t.id == self.target_id), None)

    def refresh_plots(self, fit: bool = False):
        th = self.theme
        sm = self.smooth.currentData()
        target = self._target()
        tgt_curve = self._display_curve(target, sm) if target else None
        dev = self.deviation.isChecked() and tgt_curve is not None

        specs = []
        for t in self.traces:
            if not t.visible or t.impedance is not None or t.is_spatial:
                continue
            y = self._display_curve(t, sm)
            if dev:
                y = y - tgt_curve
            is_t = t.id == self.target_id or t.kind == KIND_TARGET
            specs.append(CurveSpec(t.name, GRID, y, th.target if (is_t and t.id == self.target_id) else t.color,
                                   width=2.0 if is_t else 1.6, dashed=is_t))
        self.fr_plot.set_curves(specs)
        unit = self.calib.unit
        if dev:
            self.fr_plot.set_y_label("ターゲットとの差 [dB]")
        elif self._norm_params()[0] != "none":
            self.fr_plot.set_y_label("相対レベル [dB]")
        else:
            self.fr_plot.set_y_label(f"レベル [{unit}]")

        # phase / group delay
        pspecs = []
        gd = self.phase_mode.currentData() == "gd"
        for t in self.traces:
            if not t.visible or t.phase_deg is None or t.impedance is not None or t.is_spatial:
                continue
            y = smooth_linear(group_delay_ms(t.phase_deg), max(sm, 0) or 24) if gd else t.phase_deg
            pspecs.append(CurveSpec(t.name, GRID, y, t.color, unit="ms" if gd else "°"))
        self.phase_plot.set_curves(pspecs)
        self.phase_plot.set_y_label("群遅延 [ms]" if gd else "位相 [deg]")
        if not gd:
            self.phase_plot.setYRange(-185, 185, padding=0)

        # impedance
        zspecs, zpspecs = [], []
        for t in self.traces:
            if not t.visible or t.impedance is None:
                continue
            z = t.impedance
            if sm:
                with np.errstate(divide="ignore", invalid="ignore"):
                    z = 10 ** (smooth_db(20 * np.log10(z), sm) / 20)
            zspecs.append(CurveSpec(t.name, GRID, z, t.color, unit="Ω"))
            if t.z_phase_deg is not None:
                ph = smooth_linear(t.z_phase_deg, sm) if sm else t.z_phase_deg
                zpspecs.append(CurveSpec(t.name, GRID, ph, t.color, unit="°"))
        self.z_plot.set_curves(zspecs)
        self.z_phase_plot.set_curves(zpspecs)

        self._refresh_ir()
        self._refresh_distortion(sm)
        self._refresh_room()
        self._refresh_spatial()
        self._refresh_transient()
        if fit:
            self.fit_view()

    def _current_trace(self) -> Trace | None:
        cid = self.trace_list.current_id()
        return next((t for t in self.traces if t.id == cid), None)

    def _refresh_ir(self):
        t = self._current_trace()
        if t is None or t.ir is None or not t.fs:
            self.ir_plot.clear_ir()
            self.ir_info.setText("インパルス応答のあるトレースを選択してください")
            return
        h = t.ir.astype(np.float64)
        N = len(h)
        peak = int(t.meta.get("peak_index", find_peak(h)[0]))
        a, b = self.ir_span.currentData()
        i0 = int(a * 1e-3 * t.fs)
        i1 = int(b * 1e-3 * t.fs)
        idx = (peak + np.arange(i0, i1)) % N
        tm = np.arange(i0, i1) / t.fs * 1e3
        w = t.meta.get("window", self.window_cfg.to_dict())
        self.ir_plot.set_ir(tm, h[idx], t.color, t.name, (-w["pre_ms"], w["post_ms"]), self.ir_etc.isChecked())
        self.ir_info.setText(f"{t.name}  |  遅延 {t.meta.get('delay_ms', 0):.2f} ms  |  "
                             f"窓 -{w['pre_ms']:g} / +{w['post_ms']:g} ms  |  {t.fs} Hz")

    def _refresh_distortion(self, sm: int):
        mode = self.dist_mode.currentData()
        th = self.theme
        use_db_plot = mode in ("thd_db", "harm_lvl")
        self.dist_plot.setVisible(not use_db_plot)
        self.dist_plot_db.setVisible(use_db_plot)

        def sm_ratio(r):
            with np.errstate(divide="ignore"):
                return 10 ** (smooth_db(20 * np.log10(r), sm) / 20)

        specs = []
        if mode in ("thd_pct", "thd_db"):
            for t in self.traces:
                if not t.visible or not t.distortion:
                    continue
                thd = sm_ratio(thd_ratio(t.distortion))
                if mode == "thd_pct":
                    specs.append(CurveSpec(t.name, GRID, 100 * thd, t.color, unit="%"))
                else:
                    with np.errstate(divide="ignore"):
                        specs.append(CurveSpec(t.name, GRID, 20 * np.log10(thd), t.color, unit="dB"))
        else:
            t = self._current_trace()
            if t is not None and t.distortion:
                cols = ["#f2615a", "#f5b13d", "#3ec27a", "#38c6d3", "#b07cf0", "#f07cc2", "#a3c43a", "#8c9cff"]
                thd = sm_ratio(thd_ratio(t.distortion))
                if mode == "harm_pct":
                    specs.append(CurveSpec(f"THD", GRID, 100 * thd, th.target, width=2.0, unit="%"))
                    for i, k in enumerate(sorted(t.distortion)):
                        specs.append(CurveSpec(f"H{k}", GRID, 100 * sm_ratio(t.distortion[k]),
                                               cols[i % len(cols)], width=1.3, unit="%"))
                else:
                    fund = smooth_db(t.display_mag(), sm)
                    specs.append(CurveSpec("基本波", GRID, fund, t.color, width=2.0))
                    with np.errstate(divide="ignore"):
                        specs.append(CurveSpec("THD", GRID, fund + 20 * np.log10(thd), th.target, width=1.6,
                                               dashed=True))
                        for i, k in enumerate(sorted(t.distortion)):
                            specs.append(CurveSpec(f"H{k}", GRID, fund + 20 * np.log10(sm_ratio(t.distortion[k])),
                                                   cols[i % len(cols)], width=1.3))
        if use_db_plot:
            self.dist_plot_db.set_curves(specs)
            self.dist_plot_db.set_y_label("THD [dB re 基本波]" if mode == "thd_db" else f"レベル [{self.calib.unit}]")
        else:
            self.dist_plot.set_curves(specs)
            self.dist_plot.set_y_label("THD [%]" if mode == "thd_pct" else "高調波 [%]")

    # ------------------------------------------------------------------ room analysis
    def _room_view_changed(self, *_):
        spec = self.room_mode.currentData() == "spec"
        self.room_spec_plot.setVisible(spec)
        self.room_decay_plot.setVisible(not spec)
        self.room_rt60_plot.setVisible(not spec)
        self._refresh_room()

    def _room_analysis(self, t: Trace):
        key = (t.id, t.fs, len(t.ir))
        if self._room_cache is not None and self._room_cache[0] == key:
            return self._room_cache[1]
        ra = analyze_room(t.ir.astype(np.float64), int(t.fs))
        self._room_cache = (key, ra)
        return ra

    def _refresh_room(self):
        t = self._current_trace()
        if t is None or t.ir is None or not t.fs:
            self.room_info.setText("インパルス応答のあるトレースを選択してください")
            self.room_metrics.setText("")
            self.room_bands_label.setText("")
            self.room_decay_plot.clear_curves()
            self.room_spec_plot.clear()
            self.room_rt60_plot.set_curves([])
            return
        try:
            ra = self._room_analysis(t)
        except Exception as e:
            self.room_info.setText(f"{t.name}: 音場解析に失敗しました ({type(e).__name__}: {e})")
            self.room_decay_plot.clear_curves()
            self.room_spec_plot.clear()
            self.room_rt60_plot.set_curves([])
            return

        center = self.room_band.currentData()
        curve = ra.broadband if center is None else ra.bands.get(center)
        if curve is None:
            curve = ra.broadband
            center = None
        band_name = "広帯域" if center is None else f"{center:g} Hz"
        self.room_info.setText(f"{t.name}  |  {t.fs} Hz  |  {band_name}")

        if self.room_mode.currentData() == "spec":
            self.room_spec_plot.set_image(ra.spec_time_ms, ra.spec_freq, ra.spec_db)
        else:
            self.room_decay_plot.set_curves(
                [CurveSpec("EDC", curve.time_ms, curve.level_db, t.color, width=1.8, unit="dB")])
            centers = np.array(sorted(ra.bands), dtype=float)
            self.room_rt60_plot.set_curves([
                CurveSpec("RT60 (T30)", centers,
                          np.array([ra.bands[b].rt60 for b in centers]), t.color,
                          width=2.0, unit="s"),
                CurveSpec("T20", centers,
                          np.array([ra.bands[b].t20 for b in centers]), self.theme.muted,
                          width=1.2, dashed=True, unit="s"),
            ])
            self.room_rt60_plot.fit_y(80, 8000, pad_db=0.1)
            self._clamp_rt60_y()

        def num(v, spec, scale=1.0):
            return format(v * scale, spec) if np.isfinite(v) else "—"

        self.room_metrics.setText(
            f"RT60 {num(curve.rt60, '.2f')} s   "
            f"(T20 {num(curve.t20, '.2f')} / T30 {num(curve.t30, '.2f')} / "
            f"EDT {num(curve.edt, '.2f')})      "
            f"C50 {num(curve.c50, '+.1f')} dB   C80 {num(curve.c80, '+.1f')} dB   "
            f"D50 {num(curve.d50, '.0f', 100)} %")
        parts = []
        for b in sorted(ra.bands):
            c = ra.bands[b]
            parts.append(f"{b:g}Hz " + (f"{c.rt60:.2f}" if np.isfinite(c.rt60) else "—"))
        self.room_bands_label.setText("RT60 [s]  " + "   ".join(parts))

    # ------------------------------------------------------------------ spatial analysis
    def _refresh_spatial(self):
        t = self._current_trace()
        if t is None or not t.is_spatial:
            self.spatial_info.setText("空間特性トレースを選択してください")
            self.spatial_metrics.setText("")
            self.spatial_plot.set_curves([])
            return
        sm = self.smooth.currentData()

        def sdb(v):
            return smooth_db(v, sm)

        def slin(v):
            return smooth_linear(v, sm) if sm else v

        mode = self.spatial_mode.currentData()
        specs = []
        unavailable = ""
        if mode == "xt":
            if t.crosstalk_l is not None:
                specs.append(CurveSpec("R→L (L 駆動)", GRID, sdb(t.crosstalk_l),
                                       "#f2615a", unit="dB"))
            if t.crosstalk_r is not None:
                specs.append(CurveSpec("L→R (R 駆動)", GRID, sdb(t.crosstalk_r),
                                       "#4e9cf5", unit="dB"))
            label = "クロストーク [dB] (低いほど分離が良い)"
            if not specs:
                unavailable = "この測定範囲ではクロストークデータがありません"
        elif mode == "match_db":
            label = "L/R レベル差 [dB]"
            if t.match_db is not None:
                specs = [CurveSpec("L − R", GRID, sdb(t.match_db), t.color, unit="dB")]
            else:
                unavailable = "L/R マッチングは L→R 測定で取得します"
        elif mode == "match_phase":
            label = "L/R 位相差 [deg] (ピーク整列後)"
            if t.match_phase_deg is not None:
                specs = [CurveSpec("L − R", GRID, slin(t.match_phase_deg), t.color, unit="°")]
            else:
                unavailable = "L/R マッチングは L→R 測定で取得します"
        elif mode == "ild":
            label = "中心定位 ILD [dB]"
            if t.ild_db is not None:
                specs = [CurveSpec("ILD (L − R)", GRID, sdb(t.ild_db), t.color, unit="dB")]
            else:
                unavailable = "中心定位 (ILD/ITD) は L→R 測定で取得します"
        else:
            label = "中心定位 ITD [ms]"
            if t.itd_ms is not None:
                specs = [CurveSpec("ITD (L − R)", GRID, slin(t.itd_ms), t.color, unit="ms")]
            else:
                unavailable = "中心定位 (ILD/ITD) は L→R 測定で取得します"
        self.spatial_plot.set_curves(specs)
        self.spatial_plot.set_y_label(label)

        def num(v, spec, scale=1.0):
            return format(v * scale, spec) if np.isfinite(v) else "—"

        def val(arr):
            return value_at(arr, 1000.0) if arr is not None else float("nan")

        xtl, xtr = val(t.crosstalk_l), val(t.crosstalk_r)
        md, mp = val(t.match_db), val(t.match_phase_deg)
        ild = val(t.ild_db)
        itd = float("nan")
        if t.itd_ms is not None:
            meta_itd = t.meta.get("itd_median_ms")
            itd = float(meta_itd) if meta_itd is not None else float("nan")
            if not np.isfinite(itd):
                m = (GRID >= 300) & (GRID <= 3000) & np.isfinite(t.itd_ms)
                itd = float(np.median(t.itd_ms[m])) if m.any() else float("nan")

        sides = t.meta.get("sides", "LR")
        scope = {"L": "L 単独", "R": "R 単独", "LR": "L→R"}.get(sides, sides)
        self.spatial_info.setText(
            f"{t.name}  |  {scope}  |  左耳 ch{t.meta.get('left_mic', '?')} / "
            f"右耳 ch{t.meta.get('right_mic', '?')}")
        lines = []
        cross = []
        if t.crosstalk_l is not None:
            cross.append(f"R→L {num(xtl, '.1f')} dB")
        if t.crosstalk_r is not None:
            cross.append(f"L→R {num(xtr, '.1f')} dB")
        if cross:
            lines.append("クロストーク @1 kHz: " + " / ".join(cross))
        if t.match_db is not None or t.match_phase_deg is not None:
            lines.append(f"L/R 差 @1 kHz: レベル {num(md, '+.1f')} dB / 位相 {num(mp, '+.1f')}°")
        if t.ild_db is not None or t.itd_ms is not None:
            lines.append(f"中心定位: ILD {num(ild, '+.1f')} dB @1 kHz / "
                         f"ITD {num(itd, '+.3f')} ms (300–3k 中央値)")
        if unavailable:
            lines.append(unavailable)
        self.spatial_metrics.setText("\n".join(lines))

    # ------------------------------------------------------------------ transient analysis
    def _transient_view_changed(self, *_):
        csd = self.transient_mode.currentData() == "csd"
        self.transient_spec_plot.setVisible(csd)
        self.transient_step_plot.setVisible(not csd)
        self._refresh_transient()

    def _refresh_transient(self):
        t = self._current_trace()
        if t is None or t.ir is None or not t.fs or t.impedance is not None or t.is_spatial:
            self.transient_info.setText("インパルス応答のあるトレースを選択してください")
            self.transient_metrics.setText("")
            self.transient_step_plot.clear_curves()
            self.transient_spec_plot.clear()
            return
        post = float(self.transient_range.currentData())
        key = (t.id, t.fs, len(t.ir), post)
        try:
            if self._transient_cache is not None and self._transient_cache[0] == key:
                ra = self._transient_cache[1]
            else:
                peak = t.meta.get("peak_index")
                ra = analyze_transient(t.ir.astype(np.float64), int(t.fs),
                                       peak=int(peak) if peak is not None else None,
                                       post_ms=post)
                self._transient_cache = (key, ra)
        except Exception as e:
            self.transient_info.setText(f"{t.name}: 過渡応答の解析に失敗しました "
                                        f"({type(e).__name__}: {e})")
            self.transient_step_plot.clear_curves()
            self.transient_spec_plot.clear()
            return

        if self.transient_mode.currentData() == "csd":
            self.transient_spec_plot.set_image(ra.spec_time_ms, ra.spec_freq, ra.spec_db)
        else:
            self.transient_step_plot.set_curves(
                [CurveSpec("ステップ応答", ra.time_ms, ra.step * 100.0, t.color, unit="%")])

        def num(v, spec):
            return format(v, spec) if np.isfinite(v) else "—"

        self.transient_info.setText(f"{t.name}  |  {t.fs} Hz  |  IR から解析")
        self.transient_metrics.setText(
            f"立ち上がり (10–90%) {num(ra.rise_ms, '.3f')} ms / "
            f"ピーク {num(ra.peak_ms, '.3f')} ms      "
            f"包絡線減衰 (HPF 200 Hz): −20 dB {num(ra.decay20_ms, '.3f')} ms / "
            f"−40 dB {num(ra.decay40_ms, '.3f')} ms")

    def _clamp_rt60_y(self):
        """Keep the RT60 axis from showing negative times after auto-fit."""
        lo, hi = self.room_rt60_plot.getPlotItem().vb.viewRange()[1]
        if np.isfinite(lo) and np.isfinite(hi) and lo < 0 < hi:
            self.room_rt60_plot.setYRange(0, hi, padding=0)

    def fit_view(self):
        self.fr_plot.fit_y(20, 20000)
        if self.phase_mode.currentData() == "gd":
            self.phase_plot.fit_y(20, 20000, pad_db=0.2)
        if self.dist_plot.isVisible():
            self.dist_plot.fit_y(20, 20000)
        if self.dist_plot_db.isVisible():
            self.dist_plot_db.fit_y(20, 20000)
        self.z_plot.fit_y(20, 20000)
        self.z_phase_plot.fit_y(20, 20000)
        self.room_rt60_plot.fit_y(20, 20000, pad_db=0.1)
        self._clamp_rt60_y()
        self.spatial_plot.fit_y(20, 20000)

    def reset_x(self):
        for p in (self.fr_plot, self.phase_plot, self.dist_plot, self.dist_plot_db,
                  self.z_plot, self.z_phase_plot, self.room_rt60_plot, self.spatial_plot):
            p.set_x_range(20, 20000)
        self.fit_view()

    def set_theme(self, name: str):
        self.theme = THEMES[name]
        apply_theme(QApplication.instance(), self.theme)
        for p in (self.fr_plot, self.phase_plot, self.ir_plot, self.dist_plot, self.dist_plot_db,
                  self.z_plot, self.z_phase_plot, self.room_decay_plot, self.room_spec_plot,
                  self.room_rt60_plot, self.spatial_plot, self.transient_step_plot,
                  self.transient_spec_plot):
            p.apply_theme(self.theme)
        self.refresh_plots()

    # ------------------------------------------------------------------ traces
    def _next_color(self) -> str:
        used = [t.color for t in self.traces]
        for c in PALETTE:
            if c not in used:
                return c
        return PALETTE[len(self.traces) % len(PALETTE)]

    def add_trace(self, t: Trace, refresh: bool = True):
        if not t.color or t.color in [x.color for x in self.traces]:
            t.color = self._next_color()
        self.traces.append(t)
        self.dirty = True
        if refresh:
            self._sync_list()

    def _sync_list(self, fit: bool = True):
        self.trace_list.set_traces(self.traces)
        self._update_target_combo()
        self.refresh_plots(fit=fit)
        self._update_title()

    def _update_target_combo(self):
        c = self.target_combo
        c.blockSignals(True)
        c.clear()
        c.addItem("なし", None)
        for t in self.traces:
            if t.impedance is None and not t.is_spatial:
                c.addItem(t.name, t.id)
        i = c.findData(self.target_id)
        if i < 0:
            self.target_id = None
            i = 0
        c.setCurrentIndex(i)
        c.blockSignals(False)
        self.deviation.setEnabled(self.target_id is not None)

    def _by_ids(self, ids) -> list[Trace]:
        s = set(ids)
        return [t for t in self.traces if t.id in s]

    def _trace_action(self, action: str, ids: list):
        sel = self._by_ids(ids)
        if action == "show_all":
            for t in self.traces:
                t.visible = True
            return self._sync_list(fit=False)
        if not sel:
            return
        if action == "rename":
            self.trace_list.edit_current_name()
        elif action == "color":
            c = QColorDialog.getColor(Qt.white if not sel else sel[0].color, self, "色を選択")
            if c.isValid():
                for t in sel:
                    t.color = c.name()
                self.dirty = True
                self._sync_list(fit=False)
        elif action == "offset":
            v, ok = QInputDialog.getDouble(self, "オフセット", "表示オフセット [dB] (エクスポートにも反映)",
                                           sel[0].offset_db, -100, 100, 2)
            if ok:
                for t in sel:
                    t.offset_db = v
                self.dirty = True
                self._sync_list(fit=False)
        elif action == "solo":
            for t in self.traces:
                t.visible = t.id in ids
            self._sync_list(fit=False)
        elif action == "average":
            if len(sel) < 2:
                return self.statusBar().showMessage("平均には 2 本以上選択してください", 4000)
            nz = sum(t.impedance is not None for t in sel)
            ns = sum(t.is_spatial for t in sel)
            if nz not in (0, len(sel)) or ns not in (0, len(sel)) or (nz and ns):
                return self.statusBar().showMessage(
                    "種類の異なるトレースは一緒に平均できません", 5000)
            if ns == len(sel) and len({t.meta.get("sides", "LR") for t in sel}) > 1:
                return self.statusBar().showMessage(
                    "測定範囲 (L / R / L→R) が異なる空間特性は一緒に平均できません", 5000)
            self.add_trace(self._make_average(sel))
        elif action == "difference":
            if len(sel) != 2:
                return self.statusBar().showMessage("差分は 2 本選択してください", 4000)
            a, b = sel
            if a.is_spatial or b.is_spatial:
                return self.statusBar().showMessage("空間特性トレースの差分は未対応です", 5000)
            if a.impedance is not None or b.impedance is not None:
                if a.impedance is None or b.impedance is None:
                    return self.statusBar().showMessage(
                        "周波数特性とインピーダンスのトレースは差分を作れません", 5000)
                za = a.impedance * np.exp(1j * np.deg2rad(a.z_phase_deg if a.z_phase_deg is not None else 0.0))
                zb = b.impedance * np.exp(1j * np.deg2rad(b.z_phase_deg if b.z_phase_deg is not None else 0.0))
                d = za - zb
                self.add_trace(Trace(name=f"{a.name} − {b.name}", mag_db=np.full(GRID.shape, np.nan),
                                     kind=KIND_DERIVED, color="", impedance=np.abs(d),
                                     z_phase_deg=np.angle(d, deg=True),
                                     meta={"source": f"{a.name} − {b.name}", "quantity": "impedance",
                                           "unit": "Ω"}))
                return
            self.add_trace(Trace(name=f"{a.name} − {b.name}", mag_db=a.display_mag() - b.display_mag(),
                                 kind=KIND_DERIVED, color="", meta={"source": f"{a.name} − {b.name}"}))
        elif action == "set_target":
            self.target_id = sel[0].id
            self._update_target_combo()
            self.refresh_plots(fit=True)
        elif action == "duplicate":
            for t in sel:
                self.add_trace(Trace(name=t.name + " (コピー)", mag_db=t.mag_db.copy(), kind=t.kind,
                                     phase_deg=None if t.phase_deg is None else t.phase_deg.copy(),
                                     distortion={k: v.copy() for k, v in t.distortion.items()},
                                     color="", offset_db=t.offset_db, ir=t.ir, fs=t.fs,
                                     cal_db=t.cal_db,
                                     impedance=None if t.impedance is None else t.impedance.copy(),
                                     z_phase_deg=None if t.z_phase_deg is None
                                     else t.z_phase_deg.copy(),
                                     crosstalk_l=None if t.crosstalk_l is None else t.crosstalk_l.copy(),
                                     crosstalk_r=None if t.crosstalk_r is None else t.crosstalk_r.copy(),
                                     match_db=None if t.match_db is None else t.match_db.copy(),
                                     match_phase_deg=None if t.match_phase_deg is None
                                     else t.match_phase_deg.copy(),
                                     ild_db=None if t.ild_db is None else t.ild_db.copy(),
                                     itd_ms=None if t.itd_ms is None else t.itd_ms.copy(),
                                     meta=dict(t.meta)), refresh=False)
            self._sync_list()
        elif action == "delete":
            meas = [t for t in sel if t.kind == KIND_MEAS]
            if meas:
                r = QMessageBox.question(self, "削除", f"{len(sel)} 本のトレースを削除しますか？\n"
                                         "(測定データは元に戻せません)")
                if r != QMessageBox.Yes:
                    return
            self.traces = [t for t in self.traces if t.id not in set(ids)]
            self.dirty = True
            self._sync_list(fit=False)
        elif action == "export_fr":
            self._export_fr(ids)
        elif action == "export_z":
            self._export_z(sel[0])
        elif action == "export_spatial":
            self._export_spatial(sel[0])
        elif action == "export_thd":
            self._export_thd(sel[0])
        elif action == "export_ir":
            self._export_ir(sel[0])
        elif action == "reanalyze":
            self._reanalyze(ids)

    def _make_average(self, sel: list[Trace], name: str | None = None) -> Trace:
        chans = {t.channel for t in sel}
        chan = chans.pop() if len(chans) == 1 else ""
        if all(t.is_spatial for t in sel):
            def avg(attr: str):
                arrs = [getattr(t, attr) for t in sel]
                arrs = [a for a in arrs if a is not None]
                if not arrs:
                    return None
                arr = np.array(arrs, dtype=float)
                finite = np.isfinite(arr)
                cnt = finite.sum(axis=0)
                total = np.nansum(arr, axis=0)
                out = np.full(total.shape, np.nan)
                out[cnt > 0] = total[cnt > 0] / cnt[cnt > 0]
                return out

            sides = sel[0].meta.get("sides", "LR")
            return Trace(name=name or f"平均 ({len(sel)}): {sel[0].name}…",
                         mag_db=np.full(GRID.shape, np.nan), kind=KIND_DERIVED, color="",
                         crosstalk_l=avg("crosstalk_l"), crosstalk_r=avg("crosstalk_r"),
                         match_db=avg("match_db"), match_phase_deg=avg("match_phase_deg"),
                         ild_db=avg("ild_db"), itd_ms=avg("itd_ms"),
                         meta={"source": ", ".join(t.name for t in sel), "channel": sides,
                               "sides": sides, "quantity": "spatial", "unit": "dB",
                               "left_mic": sel[0].meta.get("left_mic"),
                               "right_mic": sel[0].meta.get("right_mic")})
        if all(t.impedance is not None for t in sel):
            z = np.mean([t.impedance * np.exp(1j * np.deg2rad(t.z_phase_deg if t.z_phase_deg is not None
                                                            else 0.0)) for t in sel], axis=0)
            return Trace(name=name or f"平均 ({len(sel)}): {sel[0].name}…",
                         mag_db=np.full(GRID.shape, np.nan), kind=KIND_DERIVED, color="",
                         impedance=np.abs(z), z_phase_deg=np.angle(z, deg=True),
                         meta={"source": ", ".join(t.name for t in sel), "channel": chan,
                               "quantity": "impedance", "unit": "Ω"})
        mag = average_db([t.display_mag() for t in sel], "db")
        dist = {}
        ks = set.intersection(*[set(t.distortion) for t in sel]) if all(t.distortion for t in sel) else set()
        for k in ks:
            dist[k] = np.mean([t.distortion[k] for t in sel], axis=0)
        meta = {"source": ", ".join(t.name for t in sel), "channel": chan}
        if all(t.meta.get("purpose") == "room" for t in sel):
            meta["purpose"] = "room"
        return Trace(name=name or f"平均 ({len(sel)}): {sel[0].name}…", mag_db=mag, kind=KIND_DERIVED,
                     distortion=dist, color="", meta=meta)

    def _reanalyze(self, ids):
        sel = [t for t in self._by_ids(ids) if t.ir is not None]
        if not sel:
            return QMessageBox.information(self, "再解析", "インパルス応答を持つ測定トレースを選択してください。")
        w0 = WindowConfig.from_dict(sel[0].meta.get("window", self.window_cfg.to_dict()))
        dlg = WindowDialog(w0, self)
        if dlg.exec():
            w = dlg.value()
            for t in sel:
                reanalyze(t, w)
            self.dirty = True
            self._sync_list(fit=False)

    def default_window(self):
        dlg = WindowDialog(self.window_cfg, self)
        if dlg.exec():
            self.window_cfg = dlg.value()
            self._save_settings()

    # ------------------------------------------------------------------ measurement
    def _backend(self):
        return self.sim if self.audio.hostapi == SIM_HOSTAPI or self.real is None else self.real

    def start_measurement(self):
        if self._task is not None:
            return
        job = self.panel.job()
        sweep = self.panel.sweep_config()
        if sweep.f2 <= sweep.f1 * 2:
            return QMessageBox.warning(self, "測定", "スイープ範囲が狭すぎます。")
        if job.mode == "z":
            if not self.audio.ref_enabled or self.audio.ref_channel == self.audio.mic_channel:
                return QMessageBox.warning(
                    self, "インピーダンス測定",
                    "インピーダンス測定には 2 チャンネルの入力が必要です。\n\n"
                    "デバイス設定で「ループバック基準を使う」を有効にして基準入力チャンネルを選び、\n"
                    "負荷側 (IEM 両端) を測定マイク入力、ドライバ側を基準入力へ接続してください。")
            if job.series_ohm <= 0:
                return QMessageBox.warning(self, "インピーダンス測定", "直列抵抗は 0 Ω より大きくしてください。")
        if job.mode == "spatial":
            if not self.audio.ref_enabled or self.audio.ref_channel == self.audio.mic_channel:
                return QMessageBox.warning(
                    self, "空間特性測定",
                    "空間特性測定には 2 本のマイクが必要です。\n\n"
                    "デバイス設定で「ループバック基準を使う」を有効にし、基準入力を右耳マイクにしてください。\n"
                    "左耳マイクは「測定マイク入力 ch」です。")
            if job.channels == ["LR"] and self.audio.out_left == self.audio.out_right:
                return QMessageBox.warning(
                    self, "空間特性測定",
                    "左右の出力チャンネルが同じです。デバイス設定で L/R の出力 ch を分けてください。")
        missing = self._missing_devices()
        if missing:
            return QMessageBox.warning(
                self, "測定", "設定したオーディオデバイスが接続されていません:\n  " + "\n  ".join(missing)
                + "\n\n接続し直すか、デバイス設定で別のデバイスを選んでください。")
        fx = self._fx_warnings()
        key = (self.audio.hostapi, self.audio.in_device, self.audio.out_device, self.audio.exclusive)
        if fx and key not in self._fx_asked:
            r = QMessageBox.question(self, "Windows のオーディオ拡張", fx[0] + "\n\nこのまま測定しますか？",
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if r != QMessageBox.Yes:
                return
            self._fx_asked.add(key)
        self._backend().clear_abort()
        self._save_settings()
        self._job = job
        self._job_traces = []
        self._cancel = False
        self._queue = []
        for seat in range(1, job.seatings + 1):
            for ch in job.channels:
                if job.mode == "spatial":
                    base = job.name if ch == "LR" else f"{job.name} {ch}"
                elif job.mode == "z":
                    base = f"{job.name} Z {ch}"
                else:
                    base = f"{job.name} {ch}"
                nm = base + (f" #{seat}" if job.seatings > 1 else "")
                self._queue.append({"seat": seat, "channel": ch, "name": nm, "sweep": sweep,
                                    "mode": job.mode, "series_ohm": job.series_ohm,
                                    "room_post_ms": job.room_post_ms})
        self.panel.warn.setText("")
        self._run_next()

    def _run_next(self):
        if self._cancel or not self._queue:
            return self._finish_job()
        step = self._queue[0]
        prev_seat = self._job_traces[-1].meta.get("seat") if self._job_traces else 1
        if step["seat"] != prev_seat:
            r = QMessageBox.information(
                self, "装着し直し",
                f"IEM を装着し直してください。\n\n次: {step['seat']} / {self._job.seatings} 回目",
                QMessageBox.Ok | QMessageBox.Cancel)
            if r != QMessageBox.Ok:
                self._cancel = True
                return self._finish_job()
        self._queue.pop(0)
        sweep = step["sweep"]
        window = self.window_cfg
        if step.get("mode") == "room":
            # Keep enough post-silence to capture the reverberant tail.
            sweep = SweepConfig.from_dict(sweep.to_dict())
            sweep.gap = max(sweep.gap, step["room_post_ms"] / 1000.0 + 0.3)
            window = WindowConfig(pre_ms=self.window_cfg.pre_ms,
                                  post_ms=step["room_post_ms"], taper=self.window_cfg.taper,
                                  min_snr_db=self.window_cfg.min_snr_db)
        if step.get("mode") == "spatial":
            req = SpatialRequest(audio=self.audio, sweep=sweep, window=window, name=step["name"],
                                 sides=step["channel"])
            fn = run_spatial_measurement
        elif step.get("mode") == "z":
            req = ImpedanceRequest(audio=self.audio, sweep=step["sweep"], window=self.window_cfg,
                                   channel=step["channel"], name=step["name"],
                                   series_ohm=step["series_ohm"])
            fn = run_impedance_measurement
        else:
            req = MeasureRequest(audio=self.audio, sweep=sweep, window=window,
                                 calib=self.calib, channel=step["channel"], name=step["name"])
            fn = run_measurement
        total = self._job.seatings * len(self._job.channels)
        n = total - len(self._queue)
        self.panel.set_busy(True, f"測定中… {step['name']}  ({n}/{total})")
        self.act_measure.setEnabled(False)
        self._step = step
        self._task = Task(fn, self._measure_done, self._measure_failed,
                          self._backend(), req, parent=self)

    def _measure_done(self, res):
        self._task = None
        if self._cancel:
            return self._finish_job()
        t = res.trace
        t.meta["seat"] = self._step["seat"]
        if self._step.get("mode") == "room":
            t.meta["purpose"] = "room"
        elif self._step.get("mode") == "spatial":
            t.meta["purpose"] = "spatial"
        self.add_trace(t)
        self.trace_list.select_id(t.id)
        self._job_traces.append(t)
        self._autosave()
        if res.warnings:
            self.panel.warn.setText("\n".join(dict.fromkeys(res.warnings)))
        if self._step.get("mode") == "room" and self.tabs.currentIndex() != self.room_tab_index:
            self.tabs.setCurrentIndex(self.room_tab_index)
        elif self._step.get("mode") == "spatial" and self.tabs.currentIndex() != self.spatial_tab_index:
            self.tabs.setCurrentIndex(self.spatial_tab_index)
        if t.is_spatial:
            parts = []
            if t.crosstalk_l is not None:
                v = value_at(t.crosstalk_l, 1000.0)
                parts.append(f"クロストーク R→L {v:.1f} dB" if np.isfinite(v) else "クロストーク R→L —")
            if t.crosstalk_r is not None:
                v = value_at(t.crosstalk_r, 1000.0)
                parts.append(f"L→R {v:.1f} dB" if np.isfinite(v) else "L→R —")
            itd = t.meta.get("itd_median_ms")
            itd_txt = (f"ITD {itd:+.3f} ms" if itd is not None and np.isfinite(itd) else "ITD —")
            self.statusBar().showMessage(
                f"{t.name}: " + ", ".join(parts + [itd_txt]), 8000)
        elif t.impedance is not None:
            if self.tabs.currentIndex() != self.z_tab_index:
                self.tabs.setCurrentIndex(self.z_tab_index)
            z1k = value_at(t.impedance, 1000.0)
            zmin = np.nanmin(t.impedance) if np.isfinite(t.impedance).any() else np.nan
            self.statusBar().showMessage(
                f"{t.name}: |Z| 1 kHz {z1k:.2f} Ω, 最小 {zmin:.2f} Ω, "
                f"入力ピーク {res.peak_dbfs:.1f} dBFS", 8000)
        else:
            self.statusBar().showMessage(
                f"{t.name}: 入力ピーク {res.peak_dbfs:.1f} dBFS, 遅延 {t.meta['delay_ms']:.2f} ms", 8000)
        if any("クリップ" in w for w in res.warnings):
            self._cancel = True
            QMessageBox.warning(self, "測定", "\n".join(res.warnings))
        self._run_next()

    def _measure_failed(self, msg: str):
        self._task = None
        aborted = self._cancel and "AbortedError" in msg
        self._cancel = True
        self._finish_job()
        if aborted:
            return      # the user pressed 中止: not an error
        QMessageBox.critical(self, "測定エラー", f"測定に失敗しました。\n\n{msg}\n\n"
                             "デバイス設定 (ドライバ、チャンネル、サンプリング周波数) を確認してください。")

    def _finish_job(self):
        self.panel.set_busy(False, "中止しました" if self._cancel else "完了")
        self.act_measure.setEnabled(True)
        job, traces = self._job, self._job_traces
        if job and job.seatings > 1 and job.auto_average and not self._cancel:
            for ch in job.channels:
                sel = [t for t in traces if t.channel == ch]
                if len(sel) >= 2:
                    for t in sel:
                        t.visible = False
                    if job.mode == "spatial":
                        prefix = job.name if ch == "LR" else f"{job.name} {ch}"
                    elif job.mode == "z":
                        prefix = f"{job.name} Z {ch}"
                    else:
                        prefix = f"{job.name} {ch}"
                    self.add_trace(self._make_average(sel, f"{prefix} 平均 ({len(sel)})"), refresh=False)
            self._sync_list()
            self._autosave()
        self._queue = []
        self._job = None
        self._backend().clear_abort()

    def cancel_measurement(self):
        if self._task is None and not self._queue:
            return
        self._cancel = True
        self._queue = []
        self._backend().abort()
        self.panel.status.setText("中止しています…")

    # ------------------------------------------------------------------ dialogs
    def _backends_by_api(self) -> dict:
        d = {}
        if self.real is not None:
            for api in self.real.hostapis():
                d[api] = self.real
        d[SIM_HOSTAPI] = self.sim
        return d

    def audio_settings(self):
        dlg = AudioSettingsDialog(self._backends_by_api(), self.audio, self.asio_enabled, self.real_err, self)
        self._settings_dlg = dlg
        ok = dlg.exec()
        self._settings_dlg = None
        if ok:
            self.audio = dlg.result_config()
            if dlg.asio.isChecked() != self.asio_enabled:
                self.asio_enabled = dlg.asio.isChecked()
                QMessageBox.information(self, "ASIO", "ASIO の設定はアプリの再起動後に反映されます。")
            self._save_settings()
            self._update_info()

    def _missing_devices(self) -> list[str]:
        """Configured devices that are not connected right now (empty for the demo backend)."""
        a = self.audio
        if a.hostapi == SIM_HOSTAPI or self.real is None:
            return []
        try:
            devs = self.real.devices(a.hostapi)
        except Exception:
            return []
        out = []
        if a.in_device and not any(d.name == a.in_device and d.max_in > 0 for d in devs):
            out.append(f"入力: {a.in_device}")
        if a.out_device and not any(d.name == a.out_device and d.max_out > 0 for d in devs):
            out.append(f"出力: {a.out_device}")
        return out

    def _fx_warnings(self) -> list[str]:
        a = self.audio
        if a.hostapi == SIM_HOSTAPI:
            return []
        return enhancement_warnings(a.hostapi, a.in_device, a.out_device, a.exclusive)

    def _devices_changed(self):
        """The watcher found a different set of audio devices."""
        if self._settings_dlg is not None:
            self._settings_dlg.refresh_devices()
        self._update_info()
        missing = self._missing_devices()
        if missing:
            self.statusBar().showMessage("オーディオデバイスが取り外されました: " + " / ".join(missing), 10000)
        else:
            self.statusBar().showMessage("オーディオデバイスの変更を検出しました", 6000)

    def level_check(self):
        sc = self.panel.sweep_config()
        dlg = LevelCheckDialog(self._backend(), self.audio, self.panel.level.value(), self,
                               f1=sc.f1, f2=sc.f2, duration=sc.duration,
                               channel=self.panel.ch_group.checkedButton().property("val")[0])
        dlg.exec()
        if dlg.auto_applied:
            self.panel.level.setValue(dlg.level.value())

    def calibration(self):
        dlg = CalibrationDialog(self._backend(), self.audio, self.calib, self.cal_paths, self,
                                fullscale_dbu=float(self.cal_paths.get("fullscale_dbu", 10.0)))
        if dlg.exec():
            self.calib, self.cal_paths = dlg.values()
            self._save_settings()
            self._update_info()
            self.refresh_plots()

    def _update_info(self):
        a = self.audio
        sim = a.hostapi == SIM_HOSTAPI
        ref = f", 基準 ch{a.ref_channel}" if a.ref_enabled else ""
        self.panel.dev_label.setText(
            f"{a.hostapi}\n入力: {a.in_device or '(既定)'}  ch{a.mic_channel}{ref}\n"
            f"出力: {a.out_device or '(既定)'}  L=ch{a.out_left} R=ch{a.out_right}\n{a.samplerate} Hz"
            + ("  排他" if a.exclusive else ""))
        notes = [f"⚠ 未接続 — {m}" for m in self._missing_devices()] + self._fx_warnings()
        self.panel.dev_label.setText(self.panel.dev_label.text() + ("\n" + "\n".join(notes) if notes else ""))
        cal = [f"表示単位: {self.calib.unit}"]
        if self.calib.spl_calibrated:
            cal[0] += f" (オフセット {self.calib.spl_offset_db:+.2f} dB)"
        cal.append(f"マイク校正: {self.calib.mic_cal_name or 'なし'}")
        if self.calib.coupler_cal_name:
            cal.append(f"カップラー補正: {self.calib.coupler_cal_name}")
        ci = self.calib.coupler_info or {}
        if ci:
            txt = f"カップラー: S/N {ci.get('serial') or '?'}"
            if ci.get("sensitivity_mv_pa"):
                txt += f", {ci['sensitivity_mv_pa']:g} mV/Pa"
            if ci.get("cal_date"):
                txt += f", 校正 {ci['cal_date']}"
            cal.append(txt)
        self.panel.cal_label.setText("\n".join(cal))
        self.info_label.setText(("デモ (シミュレーション)  |  " if sim else "") +
                                f"{a.samplerate / 1000:g} kHz  |  {self.calib.unit}")

    # ------------------------------------------------------------------ files
    def _update_title(self):
        name = Path(self.project_path).name if self.project_path else "無題"
        self.setWindowTitle(f"{'*' if self.dirty else ''}{name} — {APP_NAME}")

    def _autosave_path(self) -> Path:
        return data_dir() / ("autosave" + PROJECT_EXT)

    def _autosave(self):
        try:
            save_project(self._autosave_path(), self.traces,
                         {**self._view_state(), "project_path": self.project_path, "dirty": self.dirty})
        except Exception as e:
            self.statusBar().showMessage(f"自動保存に失敗: {e}", 5000)

    def _restore_autosave(self):
        """Restore the last session, then open a project given on the command line.

        Restoring first means unsaved work from the last session triggers the
        normal "save changes?" prompt instead of being silently replaced.
        """
        p = self._autosave_path()
        if p.exists():
            try:
                traces, view = load_project(p)
                self.traces = traces
                self.project_path = view.get("project_path")
                self._restore_view(view)
                self.dirty = bool(view.get("dirty", False))
            except Exception:
                pass
        self._sync_list()
        self._update_title()
        if self._open_path:
            path, self._open_path = self._open_path, None
            self.open_project(path)

    def _confirm_discard(self) -> bool:
        if not self.dirty or not self.traces:
            return True
        r = QMessageBox.question(self, APP_NAME, "変更を保存しますか？",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if r == QMessageBox.Save:
            return self.save_project()
        return r == QMessageBox.Discard

    def new_project(self):
        if not self._confirm_discard():
            return
        self.traces, self.target_id, self.project_path, self.dirty = [], None, None, False
        self._sync_list()
        self._autosave()

    def open_project(self, path: str | None = None):
        if not self._confirm_discard():
            return
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "プロジェクトを開く", self._last_dir(),
                                                  f"IEM Measure プロジェクト (*{PROJECT_EXT})")
            if not path:
                return
        try:
            traces, view = load_project(path)
        except Exception as e:
            return QMessageBox.critical(self, "開く", f"開けませんでした:\n{e}")
        self.traces, self.project_path, self.dirty = traces, path, False
        self._restore_view(view)
        self._remember_dir(path)
        self._sync_list()
        self._autosave()

    def save_project(self) -> bool:
        if not self.project_path:
            return self.save_project_as()
        try:
            save_project(self.project_path, self.traces, self._view_state())
        except Exception as e:
            QMessageBox.critical(self, "保存", f"保存できませんでした:\n{e}")
            return False
        self.dirty = False
        self._update_title()
        self._autosave()
        self.statusBar().showMessage(f"保存しました: {self.project_path}", 4000)
        return True

    def save_project_as(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(self, "名前を付けて保存", self._last_dir(),
                                              f"IEM Measure プロジェクト (*{PROJECT_EXT})")
        if not path:
            return False
        if not path.endswith(PROJECT_EXT):
            path += PROJECT_EXT
        self.project_path = path
        self._remember_dir(path)
        return self.save_project()

    def _last_dir(self) -> str:
        return self.settings.value("last_dir", str(Path.home()))

    def _remember_dir(self, path: str):
        self.settings.setValue("last_dir", str(Path(path).parent))

    def import_curves(self, paths: list[str] | None = None, as_target: bool = False):
        if not paths:
            paths, _ = QFileDialog.getOpenFileNames(self, "周波数特性をインポート", self._last_dir(),
                                                    "周波数特性 (*.txt *.csv *.frd *.dat);;すべて (*)")
        errors = []
        last = None
        for p in paths:
            try:
                mag, phase = load_curve_on_grid(p)
            except Exception as e:
                errors.append(f"{Path(p).name}: {e}")
                continue
            last = Trace(name=Path(p).stem, mag_db=mag, phase_deg=phase,
                         kind=KIND_TARGET if as_target else KIND_IMPORT, color="",
                         meta={"source": str(p)})
            self.add_trace(last, refresh=False)
            self._remember_dir(p)
        if as_target and last is not None:
            self.target_id = last.id
        self._sync_list()
        if errors:
            QMessageBox.warning(self, "インポート", "\n".join(errors))

    def import_target(self):
        path, _ = QFileDialog.getOpenFileName(self, "ターゲットカーブを読み込む", self._last_dir(),
                                              "周波数特性 (*.txt *.csv *.frd *.dat);;すべて (*)")
        if path:
            self.import_curves([path], as_target=True)

    def _export_fr(self, ids):
        sel = [t for t in self._by_ids(ids) if t.impedance is None and not t.is_spatial]
        if not sel:
            return QMessageBox.information(
                self, "エクスポート",
                "周波数特性のトレースを選択してください。\n"
                "(インピーダンス / 空間特性は専用のエクスポートを使ってください)")
        sm = self.smooth.currentData()
        filters = "REW テキスト (*.txt);;CSV - AutoEQ / squig.link (*.csv)"
        if len(sel) == 1:
            path, flt = QFileDialog.getSaveFileName(
                self, "周波数特性をエクスポート", str(Path(self._last_dir()) / _safe_filename(sel[0].name)),
                filters)
            if not path:
                return
            targets = [(sel[0], path)]
        else:
            d = QFileDialog.getExistingDirectory(self, "保存先フォルダ", self._last_dir())
            if not d:
                return
            fmt, ok = QInputDialog.getItem(self, "形式", "ファイル形式", ["REW テキスト (.txt)", "CSV (.csv)"], 0, False)
            if not ok:
                return
            ext = ".csv" if fmt.startswith("CSV") else ".txt"
            targets = [(t, str(Path(d) / (_safe_filename(t.name) + ext))) for t in sel]
        for t, path in targets:
            if not Path(path).suffix:
                path += ".csv" if "csv" in (flt if len(sel) == 1 else "").lower() else ".txt"
            if path.lower().endswith(".csv"):
                export_csv(path, t.display_mag(), sm)
            else:
                export_rew_text(path, t.name, t.display_mag(), t.phase_deg, sm,
                                note=f"{t.meta.get('unit', '')} {t.meta.get('date', '')}".strip())
            self._remember_dir(path)
        self.statusBar().showMessage(f"{len(targets)} 件エクスポートしました (スムージング: {self.smooth.currentText()})", 5000)

    def _export_thd(self, t: Trace):
        if not t.distortion:
            return QMessageBox.information(self, "エクスポート", "このトレースには歪みデータがありません。")
        path, _ = QFileDialog.getSaveFileName(self, "歪みをエクスポート",
                                              str(Path(self._last_dir()) / (_safe_filename(t.name) + "_THD.csv")),
                                              "CSV (*.csv)")
        if path:
            export_distortion_csv(path, t.distortion, thd_ratio(t.distortion))

    def _export_z(self, t: Trace):
        if t.impedance is None:
            return QMessageBox.information(self, "エクスポート", "このトレースにはインピーダンスデータがありません。")
        path, _ = QFileDialog.getSaveFileName(self, "インピーダンスをエクスポート",
                                              str(Path(self._last_dir()) / (_safe_filename(t.name) + "_Z.csv")),
                                              "CSV (*.csv)")
        if path:
            export_impedance_csv(path, t.impedance, t.z_phase_deg, self.smooth.currentData())
            self.statusBar().showMessage(f"エクスポートしました: {path}", 5000)

    def _export_spatial(self, t: Trace):
        if not t.is_spatial:
            return QMessageBox.information(self, "エクスポート", "このトレースには空間特性データがありません。")
        path, _ = QFileDialog.getSaveFileName(self, "空間特性をエクスポート",
                                              str(Path(self._last_dir()) / (_safe_filename(t.name) + "_spatial.csv")),
                                              "CSV (*.csv)")
        if path:
            export_spatial_csv(path, t.crosstalk_l, t.crosstalk_r, t.match_db,
                               t.match_phase_deg, t.ild_db, t.itd_ms, self.smooth.currentData())
            self.statusBar().showMessage(f"エクスポートしました: {path}", 5000)

    def _export_ir(self, t: Trace):
        if t.ir is None:
            return QMessageBox.information(self, "エクスポート", "このトレースにはインパルス応答がありません。")
        path, _ = QFileDialog.getSaveFileName(self, "インパルス応答を保存",
                                              str(Path(self._last_dir()) / (_safe_filename(t.name) + "_IR.wav")),
                                              "WAV (*.wav)")
        if path:
            export_ir_wav(path, t.ir.astype(np.float64), t.fs, int(t.meta.get("peak_index", 0)))

    def save_plot_image(self):
        w = self.tabs.currentWidget()
        path, _ = QFileDialog.getSaveFileName(self, "グラフを画像で保存", str(Path(self._last_dir()) / "graph.png"),
                                              "PNG (*.png)")
        if path:
            w.grab().save(path)

    # ------------------------------------------------------------------ drag & drop
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        projects = [p for p in paths if p.endswith(PROJECT_EXT)]
        curves = [p for p in paths if not p.endswith(PROJECT_EXT)]
        if projects:
            self.open_project(projects[0])
        if curves:
            self.import_curves(curves)

    # ------------------------------------------------------------------ help
    def show_help(self):
        QMessageBox.information(self, "使い方", HELP_TEXT)

    def show_about(self):
        QMessageBox.about(self, "バージョン情報",
                          f"<b>{APP_NAME}</b> {__version__}<br>IEM 周波数特性・歪み測定ソフト<br><br>"
                          "同期スイープ (Novak) によるインパルス応答測定。")

    def closeEvent(self, e):
        if self._task is not None:
            self.cancel_measurement()
        if not self._confirm_discard():
            e.ignore()
            return
        if self._task is not None and self._task.is_running():
            self._backend().abort()
            self._task.thread.quit()
            self._task.thread.wait(10000)   # a QThread destroyed while running aborts the process
        if self._watcher is not None:
            self._watcher.stop()
        self._save_settings()
        self._autosave()
        e.accept()


HELP_TEXT = """基本の流れ

1. デバイス設定: ドライバ (Windows は WASAPI / ASIO 推奨)、マイク入力 ch、L/R の出力 ch を選びます。
2. レベル確認: ピンクノイズを出しながら入力ゲインを調整します (ピーク -12〜-6 dBFS 目安)。
3. 校正 (任意): マイク校正ファイル、カップラー補正、94 dB 校正器による SPL 校正。
4. 測定開始 (F5): L → R を続けて測定できます。装着回数を 2 以上にすると、
   装着し直しながら測定し、最後に平均を自動作成します。

インピーダンス測定
・測定パネルの「種類」で「インピーダンス」を選びます。出力 → 直列抵抗 R (既定 100 Ω) → IEM、
  IEM 両端を入力 ch1 (負荷側)、ドライバ側を入力 ch2 (基準) へ接続し、
  デバイス設定で「ループバック基準を使う」を有効にしてください。
・Z = R × H / (1 − H) (H = 負荷側電圧 / 基準電圧)。結果は「インピーダンス」タブに Ω と位相で表示されます。

空間特性測定 (IEM / ヘッドホン)
・L/R 出力を IEM/ヘッドホンへ、左耳マイク → 入力 ch1、右耳マイク → 入力 ch2 (基準入力) に接続します。
  デバイス設定で「ループバック基準を使う」を有効にし、基準入力を右耳マイクにしてください。
・測定パネルの「種類」で「空間特性 (2 マイク)」を選び、チャンネルで L / R / L→R を選びます。
  L→R は L / R / 中央 (L+R) の 3 回、L / R 単独はその側のみ測定します。
・「空間特性」タブでクロストーク、L/R レベル差・位相差、中心定位 ILD / ITD を表示します。
  左右のマイクは感度をそろえてください。

過渡応答分析
・インパルス応答のあるトレースを選び、「過渡応答」タブでステップ応答、包絡線減衰 (-20/-40 dB)、
  CSD (スペクトログラム) を表示します。表示範囲は 〜5〜50 ms から選べます。

音場測定 (スピーカー / 部屋)
・測定パネルの「種類」で「音場 (スピーカー / 部屋)」を選び、スピーカーをマイクで測定します。
・「解析窓 (残響用)」を残響が収まる長さにすると、後無音が自動で延長されます。
・「音場 (残響)」タブで RT60 / T20 / T30 / EDT、C50 / C80 / D50、帯域別の減衰カーブ、
  スペクトログラムを表示します。

表示
・スムージング / 正規化 / ターゲット差分はツールバーで切替。
・マウスホイールで拡大、ドラッグで移動、右上の「Y 自動」で縦軸を合わせます。
・グラフ上にカーソルを置くと各トレースの値が表示されます。

トレース
・ダブルクリックで名前変更、チェックで表示切替、ドラッグで並べ替え。
・右クリック: 平均 / 差分 (L−R のマッチング確認など) / ターゲット設定 / エクスポート。
・ファイルをウィンドウへドロップするとインポートできます (REW の txt, CSV など)。

ファイル
・プロジェクト (.iemproj) にインパルス応答を含む全データを保存します。
・エクスポート: REW テキスト (.txt)、AutoEQ / squig.link 形式 CSV、IR (WAV)。
"""
