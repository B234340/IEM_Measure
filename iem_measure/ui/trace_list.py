"""Trace list: visibility, colour, name, context actions."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QListWidget, QListWidgetItem,
                               QMenu, QToolButton, QVBoxLayout, QWidget, QLabel)

from ..dsp.grid import value_at
from ..model import KIND_DERIVED, KIND_IMPORT, KIND_MEAS, KIND_TARGET, Trace

_KIND_LABEL = {KIND_MEAS: "", KIND_IMPORT: "インポート", KIND_DERIVED: "演算", KIND_TARGET: "ターゲット"}


def color_icon(color: str, dashed: bool = False) -> QIcon:
    pm = QPixmap(14, 14)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor(color))
    p.setPen(Qt.NoPen)
    if dashed:
        p.drawRect(0, 5, 5, 4)
        p.drawRect(9, 5, 5, 4)
    else:
        p.drawRoundedRect(1, 1, 12, 12, 3, 3)
    p.end()
    return QIcon(pm)


class TraceList(QWidget):
    changed = Signal()                 # visibility / name changed
    currentChanged = Signal(object)    # Trace | None
    actionRequested = Signal(str, list)  # action, [trace ids]

    def __init__(self, parent=None):
        super().__init__(parent)
        self._traces: list[Trace] = []
        self._updating = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        head = QLabel("トレース")
        head.setStyleSheet("font-weight: 600;")
        lay.addWidget(head)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._menu)
        self.list.itemChanged.connect(self._item_changed)
        self.list.currentItemChanged.connect(self._current_changed)
        self.list.setDragDropMode(QAbstractItemView.InternalMove)
        self.list.model().rowsMoved.connect(self._rows_moved)
        lay.addWidget(self.list, 1)

        bar = QHBoxLayout()
        bar.setSpacing(4)
        for text, act, tip in (("平均", "average", "選択したトレースの平均を作成 (装着し直し測定のばらつき低減)"),
                               ("差分", "difference", "選択した2本の差 (A − B) を作成"),
                               ("色", "color", "色を変更"),
                               ("削除", "delete", "選択したトレースを削除")):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, a=act: self.actionRequested.emit(a, self.selected_ids()))
            bar.addWidget(b)
        bar.addStretch(1)
        lay.addLayout(bar)
        hint = QLabel("ダブルクリックで名前変更 / 右クリックでメニュー")
        hint.setObjectName("muted")
        lay.addWidget(hint)

    # ------------------------------------------------------------------
    def set_traces(self, traces: list[Trace], keep_current: bool = True) -> None:
        cur = self.current_id() if keep_current else None
        self._traces = traces
        self._updating = True
        self.list.clear()
        for t in traces:
            it = QListWidgetItem(color_icon(t.color, t.kind == KIND_TARGET), t.name)
            it.setData(Qt.UserRole, t.id)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsEditable | Qt.ItemIsDragEnabled)
            it.setCheckState(Qt.Checked if t.visible else Qt.Unchecked)
            it.setToolTip(self._tooltip(t))
            self.list.addItem(it)
            if t.id == cur:
                self.list.setCurrentItem(it)
        self._updating = False
        if self.list.currentItem() is None and self.list.count():
            self.list.setCurrentRow(self.list.count() - 1)

    def _tooltip(self, t: Trace) -> str:
        m = t.meta
        lines = [t.name]
        if t.impedance is not None:
            lines.append("種類: インピーダンス")
            z1k = value_at(t.impedance, 1000.0)
            if np.isfinite(z1k):
                lines.append(f"|Z| @ 1 kHz: {z1k:.2f} Ω")
            if m.get("series_ohm"):
                lines.append(f"直列抵抗: {m['series_ohm']:g} Ω")
        elif t.is_spatial:
            lines.append("種類: 空間特性 (2 マイク)")
            sides = m.get("sides", "LR")
            lines.append("測定範囲: " + {"L": "L 単独", "R": "R 単独", "LR": "L→R"}.get(sides, sides))
            cross = []
            if t.crosstalk_l is not None:
                v = value_at(t.crosstalk_l, 1000.0)
                cross.append(f"R→L {v:.1f} dB" if np.isfinite(v) else "R→L —")
            if t.crosstalk_r is not None:
                v = value_at(t.crosstalk_r, 1000.0)
                cross.append(f"L→R {v:.1f} dB" if np.isfinite(v) else "L→R —")
            if cross:
                lines.append("クロストーク @ 1 kHz: " + " / ".join(cross))
            itd = m.get("itd_median_ms")
            if itd is not None and np.isfinite(itd):
                lines.append(f"ITD (300–3k): {itd:+.3f} ms")
        elif m.get("purpose") == "room":
            lines.append("種類: 音場 (スピーカー / 部屋)")
        elif _KIND_LABEL.get(t.kind):
            lines.append(f"種類: {_KIND_LABEL[t.kind]}")
        if m.get("date"):
            lines.append(f"日時: {m['date']}")
        if m.get("channel"):
            lines.append(f"チャンネル: {m['channel']}")
        if "delay_ms" in m:
            lines.append(f"遅延: {m['delay_ms']:.2f} ms")
        if "input_peak_dbfs" in m:
            lines.append(f"入力ピーク: {m['input_peak_dbfs']:.1f} dBFS")
        if m.get("mic_cal"):
            lines.append(f"マイク校正: {m['mic_cal']}")
        if m.get("source"):
            lines.append(f"元: {m['source']}")
        if t.offset_db:
            lines.append(f"オフセット: {t.offset_db:+.2f} dB")
        return "\n".join(lines)

    def current_id(self) -> str | None:
        it = self.list.currentItem()
        return it.data(Qt.UserRole) if it else None

    def select_id(self, tid: str) -> None:
        """Select the trace with ``tid`` (e.g. the one just measured)."""
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.UserRole) == tid:
                self.list.setCurrentRow(i)
                return

    def selected_ids(self) -> list[str]:
        ids = [it.data(Qt.UserRole) for it in self.list.selectedItems()]
        if not ids and self.current_id():
            ids = [self.current_id()]
        # keep list order
        order = {t.id: i for i, t in enumerate(self._traces)}
        return sorted(ids, key=lambda i: order.get(i, 0))

    def _by_id(self, tid) -> Trace | None:
        return next((t for t in self._traces if t.id == tid), None)

    def _item_changed(self, it: QListWidgetItem):
        if self._updating:
            return
        t = self._by_id(it.data(Qt.UserRole))
        if not t:
            return
        t.visible = it.checkState() == Qt.Checked
        name = it.text().strip()
        if name:
            t.name = name
        self.changed.emit()

    def _current_changed(self, cur, _prev):
        if self._updating:
            return
        self.currentChanged.emit(self._by_id(cur.data(Qt.UserRole)) if cur else None)

    def _rows_moved(self, *args):
        ids = [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())]
        self._traces.sort(key=lambda t: ids.index(t.id) if t.id in ids else 0)
        self.changed.emit()

    def _menu(self, pos):
        ids = self.selected_ids()
        sel = [t for t in (self._by_id(i) for i in ids) if t is not None]
        has_fr = any(t.impedance is None and not t.is_spatial for t in sel)
        has_z = any(t.impedance is not None for t in sel)
        has_spatial = any(t.is_spatial for t in sel)
        m = QMenu(self)
        def add(text, act, enabled=True):
            a = QAction(text, m)
            a.setEnabled(enabled)
            a.triggered.connect(lambda: self.actionRequested.emit(act, ids))
            m.addAction(a)
        n = len(ids)
        kinds = {("z" if t.impedance is not None else "spatial" if t.is_spatial
                  else "fr") for t in sel}
        mixed = len(kinds) > 1
        add("名前を変更", "rename", n == 1)
        add("色を変更…", "color", n >= 1)
        add("オフセット (dB)…", "offset", n >= 1)
        m.addSeparator()
        add("選択のみ表示", "solo", n >= 1)
        add("すべて表示", "show_all")
        m.addSeparator()
        add("平均を作成", "average", n >= 2)
        add("差分を作成 (A − B)", "difference", n == 2 and not mixed and not has_spatial)
        add("ターゲットに設定", "set_target", n == 1 and has_fr)
        add("複製", "duplicate", n >= 1)
        m.addSeparator()
        add("周波数特性をエクスポート…", "export_fr", n >= 1 and has_fr)
        add("インピーダンスを CSV でエクスポート…", "export_z", n == 1 and has_z)
        add("空間特性を CSV でエクスポート…", "export_spatial", n == 1 and has_spatial)
        add("歪み (THD) をエクスポート…", "export_thd", n == 1)
        add("インパルス応答を WAV で保存…", "export_ir", n == 1)
        add("窓を変えて再解析…", "reanalyze", n >= 1)
        m.addSeparator()
        add("削除", "delete", n >= 1)
        m.exec(self.list.mapToGlobal(pos))

    def edit_current_name(self):
        it = self.list.currentItem()
        if it:
            self.list.editItem(it)
