"""Plot widgets (pyqtgraph) with log-frequency axis and cursor readout."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QLabel

from .theme import Theme

pg.setConfigOptions(antialias=True)

_MAJOR = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000]
_MINOR = [m * d for d in (10, 100, 1000, 10000) for m in (1, 2, 3, 4, 5, 6, 7, 8, 9)]


def fmt_freq(f: float) -> str:
    if f >= 1000:
        v = f / 1000
        return f"{v:.0f}k" if v >= 10 or abs(v - round(v)) < 1e-6 else f"{v:.1f}k"
    return f"{f:.0f}"


def fmt_freq_long(f: float) -> str:
    return f"{f / 1000:.2f} kHz" if f >= 1000 else f"{f:.1f} Hz"


@dataclass
class CurveSpec:
    name: str
    freqs: np.ndarray
    values: np.ndarray
    color: str
    width: float = 1.6
    dashed: bool = False
    unit: str = "dB"


class _Plot(pg.PlotWidget):
    def __init__(self, theme: Theme, parent=None):
        super().__init__(parent=parent)
        self._theme = theme
        self._items: list[pg.PlotDataItem] = []
        self._specs: list[CurveSpec] = []
        self.setMenuEnabled(False)
        self.getPlotItem().hideButtons()
        self._readout = QLabel(self)
        self._readout.setAttribute(Qt.WA_TransparentForMouseEvents)
        self._readout.move(70, 8)
        self._vline = pg.InfiniteLine(angle=90, movable=False)
        self._vline.setZValue(50)
        self.addItem(self._vline, ignoreBounds=True)
        self._vline.hide()
        self.scene().sigMouseMoved.connect(self._on_mouse)
        self.apply_theme(theme)

    def apply_theme(self, theme: Theme) -> None:
        self._theme = theme
        self.setBackground(theme.plot_bg)
        pi = self.getPlotItem()
        for ax in ("left", "bottom", "right", "top"):
            a = pi.getAxis(ax)
            a.setPen(pg.mkPen(theme.plot_fg))
            a.setTextPen(pg.mkPen(theme.plot_fg))
        pi.showGrid(x=True, y=True, alpha=theme.grid_alpha)
        self._vline.setPen(pg.mkPen(QColor(theme.muted), width=1, style=Qt.DashLine))
        bg = QColor(theme.plot_bg)
        bg.setAlpha(215)
        self._readout.setStyleSheet(
            f"background: rgba({bg.red()},{bg.green()},{bg.blue()},{bg.alpha()});"
            f"color: {theme.plot_fg}; border: 1px solid {theme.border}; border-radius: 4px; padding: 3px 6px;")
        self._readout.hide()
        if self._specs:
            self.set_curves(self._specs)

    def leaveEvent(self, ev):
        self._readout.hide()
        self._vline.hide()
        super().leaveEvent(ev)

    def _clear_curves(self):
        for it in self._items:
            self.removeItem(it)
        self._items = []

    # implemented by subclasses
    def _on_mouse(self, pos: QPointF):
        pass

    def save_png(self, path: str) -> None:
        self.grab().save(path)


class FreqPlot(_Plot):
    """Plot with x = log10(frequency)."""

    def __init__(self, theme: Theme, y_label: str = "", log_y: bool = False, parent=None):
        self.log_y = log_y
        super().__init__(theme, parent)
        pi = self.getPlotItem()
        ticks = [[(np.log10(f), fmt_freq(f)) for f in _MAJOR],
                 [(np.log10(f), "") for f in _MINOR]]
        pi.getAxis("bottom").setTicks(ticks)
        pi.setLabel("bottom", "周波数 [Hz]")
        pi.setLabel("left", y_label)
        self.set_x_range(20, 20000)
        if log_y:
            self._set_log_y_ticks()

    def _set_log_y_ticks(self):
        decades = [0.001, 0.01, 0.1, 1, 10, 100]
        major = [(np.log10(m * d), f"{m * d:g}") for d in decades for m in (1, 2, 5)]
        minor = [(np.log10(m * d), "") for d in decades for m in (3, 4, 6, 7, 8, 9)]
        self.getPlotItem().getAxis("left").setTicks([major, minor])

    def set_y_label(self, text: str) -> None:
        self.getPlotItem().setLabel("left", text)

    def set_x_range(self, f_lo: float, f_hi: float) -> None:
        self.setXRange(np.log10(f_lo), np.log10(f_hi), padding=0)

    def set_curves(self, specs: list[CurveSpec]) -> None:
        self._clear_curves()
        self._specs = specs
        for s in specs:
            y = np.log10(np.maximum(s.values, 1e-6)) if self.log_y else s.values
            pen = pg.mkPen(QColor(s.color), width=s.width,
                           style=Qt.DashLine if s.dashed else Qt.SolidLine)
            it = self.plot(np.log10(s.freqs), y, pen=pen, connect="finite", name=s.name)
            self._items.append(it)

    def fit_y(self, f_lo: float, f_hi: float, pad_db: float = 3.0) -> None:
        lo, hi = np.inf, -np.inf
        for s in self._specs:
            m = (s.freqs >= f_lo) & (s.freqs <= f_hi) & np.isfinite(s.values)
            if m.any():
                v = s.values[m]
                if self.log_y:
                    v = np.log10(np.maximum(v, 1e-6))
                lo, hi = min(lo, v.min()), max(hi, v.max())
        if np.isfinite(lo):
            pad = 0.15 if self.log_y else pad_db
            self.setYRange(lo - pad, hi + pad, padding=0)

    def _on_mouse(self, pos: QPointF):
        vb = self.getPlotItem().vb
        if not self.sceneBoundingRect().contains(pos) or not self._specs:
            return
        p = vb.mapSceneToView(pos)
        f = 10 ** p.x()
        if not (1 <= f <= 100000):
            return
        self._vline.setPos(p.x())
        self._vline.show()
        rows = [f"<b>{fmt_freq_long(f)}</b>"]
        for s in self._specs[:12]:
            ok = np.isfinite(s.values)
            if not ok.any():
                continue
            lf = np.log10(s.freqs[ok])
            if p.x() < lf[0] or p.x() > lf[-1]:
                continue
            v = float(np.interp(p.x(), lf, s.values[ok]))
            val = f"{v:.3g} {s.unit}" if self.log_y else f"{v:+.2f} {s.unit}" if s.unit == "dB" else f"{v:.2f} {s.unit}"
            rows.append(f"<span style='color:{s.color}'>■</span> {s.name}: {val}")
        self._readout.setText("<br>".join(rows))
        self._readout.adjustSize()
        self._readout.show()


class IRPlot(_Plot):
    """Impulse response view (time in ms)."""

    def __init__(self, theme: Theme, parent=None):
        super().__init__(theme, parent)
        self.getPlotItem().setLabel("bottom", "時間 [ms]")
        self.getPlotItem().setLabel("left", "振幅")
        self._marks: list[pg.InfiniteLine] = []
        self.etc = False

    def set_ir(self, t_ms: np.ndarray, y: np.ndarray, color: str, name: str,
               window: tuple[float, float] | None, etc: bool) -> None:
        self._clear_curves()
        for m in self._marks:
            self.removeItem(m)
        self._marks = []
        self.etc = etc
        if etc:
            yy = 20 * np.log10(np.maximum(np.abs(y), 1e-12) / max(np.max(np.abs(y)), 1e-12))
            self.getPlotItem().setLabel("left", "ETC [dB]")
        else:
            yy = y
            self.getPlotItem().setLabel("left", "振幅")
        self._specs = [CurveSpec(name, t_ms, yy, color, unit="dB" if etc else "")]
        self._items.append(self.plot(t_ms, yy, pen=pg.mkPen(QColor(color), width=1.3)))
        if window:
            for x in window:
                ln = pg.InfiniteLine(pos=x, angle=90, movable=False,
                                     pen=pg.mkPen(QColor("#e5a33a"), width=1, style=Qt.DashLine))
                self.addItem(ln, ignoreBounds=True)
                self._marks.append(ln)
        self.setXRange(float(t_ms[0]), float(t_ms[-1]), padding=0)
        if etc:
            self.setYRange(-100, 3, padding=0)
        else:
            a = float(np.max(np.abs(y))) or 1.0
            self.setYRange(-1.1 * a, 1.1 * a, padding=0)

    def clear_ir(self):
        self._clear_curves()
        for m in self._marks:
            self.removeItem(m)
        self._marks = []
        self._specs = []

    def _on_mouse(self, pos: QPointF):
        if not self._specs or not self.sceneBoundingRect().contains(pos):
            return
        p = self.getPlotItem().vb.mapSceneToView(pos)
        s = self._specs[0]
        if p.x() < s.freqs[0] or p.x() > s.freqs[-1]:
            return
        v = float(np.interp(p.x(), s.freqs, s.values))
        self._vline.setPos(p.x())
        self._vline.show()
        unit = " dB" if self.etc else ""
        self._readout.setText(f"<b>{p.x():.3f} ms</b><br>{v:.4g}{unit}")
        self._readout.adjustSize()
        self._readout.show()


class DecayPlot(_Plot):
    """Energy decay curve (Schroeder) with level in dB vs time in ms."""

    def __init__(self, theme: Theme, parent=None):
        super().__init__(theme, parent)
        pi = self.getPlotItem()
        pi.setLabel("bottom", "時間 [ms]")
        pi.setLabel("left", "レベル [dB]")
        self.setYRange(-65, 5, padding=0)
        self._guides = []
        for level in (-5.0, -25.0, -35.0):
            ln = pg.InfiniteLine(angle=0, pos=level, movable=False,
                                 pen=pg.mkPen(QColor(theme.muted), width=1, style=Qt.DotLine))
            self.addItem(ln, ignoreBounds=True)
            self._guides.append(ln)

    def apply_theme(self, theme: Theme) -> None:
        super().apply_theme(theme)
        for ln in getattr(self, "_guides", []):
            ln.setPen(pg.mkPen(QColor(theme.muted), width=1, style=Qt.DotLine))

    def set_curves(self, specs: list[CurveSpec]) -> None:
        self._clear_curves()
        self._specs = specs
        xmax = 100.0
        for s in specs:
            pen = pg.mkPen(QColor(s.color), width=s.width,
                           style=Qt.DashLine if s.dashed else Qt.SolidLine)
            self._items.append(self.plot(s.freqs, s.values, pen=pen, connect="finite", name=s.name))
            if len(s.freqs):
                xmax = max(xmax, float(np.nanmax(s.freqs)))
        self.setXRange(0, xmax, padding=0)

    def clear_curves(self) -> None:
        self._clear_curves()
        self._specs = []

    def _on_mouse(self, pos: QPointF):
        if not self._specs or not self.sceneBoundingRect().contains(pos):
            return
        p = self.getPlotItem().vb.mapSceneToView(pos)
        if p.x() < 0:
            return
        self._vline.setPos(p.x())
        self._vline.show()
        rows = [f"<b>{p.x():.1f} ms</b>  ({p.y():.1f} dB)"]
        for s in self._specs[:4]:
            ok = np.isfinite(s.values)
            if not ok.any() or p.x() < s.freqs[ok][0] or p.x() > s.freqs[ok][-1]:
                continue
            v = float(np.interp(p.x(), s.freqs[ok], s.values[ok]))
            rows.append(f"<span style='color:{s.color}'>■</span> {s.name}: {v:.1f} {s.unit}")
        self._readout.setText("<br>".join(rows))
        self._readout.adjustSize()
        self._readout.show()


class TransientPlot(_Plot):
    """Normalized step response [%] versus time [ms]."""

    def __init__(self, theme: Theme, parent=None):
        super().__init__(theme, parent)
        pi = self.getPlotItem()
        pi.setLabel("bottom", "時間 [ms]")
        pi.setLabel("left", "ステップ応答 [%]")
        self.setYRange(-20, 125, padding=0)

    def set_curves(self, specs: list[CurveSpec]) -> None:
        self._clear_curves()
        self._specs = specs
        xmin, xmax = np.inf, -np.inf
        for s in specs:
            pen = pg.mkPen(QColor(s.color), width=s.width,
                           style=Qt.DashLine if s.dashed else Qt.SolidLine)
            self._items.append(self.plot(s.freqs, s.values, pen=pen, connect="finite", name=s.name))
            if len(s.freqs):
                xmin = min(xmin, float(np.nanmin(s.freqs)))
                xmax = max(xmax, float(np.nanmax(s.freqs)))
        if np.isfinite(xmin) and np.isfinite(xmax) and xmax > xmin:
            self.setXRange(xmin, xmax, padding=0)
        else:
            self.setXRange(-1.0, 20.0, padding=0)

    def clear_curves(self) -> None:
        self._clear_curves()
        self._specs = []

    def _on_mouse(self, pos: QPointF):
        if not self._specs or not self.sceneBoundingRect().contains(pos):
            return
        p = self.getPlotItem().vb.mapSceneToView(pos)
        self._vline.setPos(p.x())
        self._vline.show()
        rows = [f"<b>{p.x():.2f} ms</b>"]
        for s in self._specs[:4]:
            ok = np.isfinite(s.values)
            if not ok.any() or p.x() < s.freqs[ok][0] or p.x() > s.freqs[ok][-1]:
                continue
            v = float(np.interp(p.x(), s.freqs[ok], s.values[ok]))
            rows.append(f"<span style='color:{s.color}'>■</span> {s.name}: {v:.1f} {s.unit}")
        self._readout.setText("<br>".join(rows))
        self._readout.adjustSize()
        self._readout.show()


class SpectrogramPlot(_Plot):
    """Log-frequency heat map of a spectrogram (0 dB = full scale)."""

    ROWS = 256
    LEVELS = (-80.0, 0.0)

    def __init__(self, theme: Theme, parent=None):
        super().__init__(theme, parent)
        pi = self.getPlotItem()
        ticks = [[(np.log10(f), fmt_freq(f)) for f in _MAJOR],
                 [(np.log10(f), "") for f in _MINOR]]
        pi.getAxis("left").setTicks(ticks)
        pi.setLabel("bottom", "時間 [ms]")
        pi.setLabel("left", "周波数 [Hz]")
        self._img = pg.ImageItem(axisOrder="row-major")
        self._img.setColorMap(pg.colormap.get("inferno"))
        self.addItem(self._img, ignoreBounds=True)
        self._t = np.array([])
        self._fy = np.array([])
        self._rows = np.zeros((0, 0))

    def set_image(self, time_ms: np.ndarray, freqs: np.ndarray, db: np.ndarray) -> None:
        if len(time_ms) < 2 or len(freqs) < 2 or db.size == 0:
            self.clear()
            return
        if self._img.scene() is None:  # ImageItem.clear() detaches the item
            self.addItem(self._img, ignoreBounds=True)
        fmin = max(float(freqs[0]), 20.0)
        fmax = min(float(freqs[-1]), 20000.0)
        if fmax <= fmin * 1.01:
            self.clear()
            return
        fy = 10 ** np.linspace(np.log10(fmin), np.log10(fmax), self.ROWS)
        lf = np.log10(np.maximum(np.asarray(freqs, dtype=float), 1e-6))
        rows = np.empty((self.ROWS, len(time_ms)))
        for k in range(len(time_ms)):
            rows[:, k] = np.interp(np.log10(fy), lf, db[:, k])
        self._t, self._fy, self._rows = np.asarray(time_ms), fy, rows
        self._img.setImage(rows, autoLevels=False, levels=self.LEVELS)
        self._img.show()
        t0, t1 = float(time_ms[0]), float(time_ms[-1])
        self._img.setRect(QRectF(t0, np.log10(fmin), max(t1 - t0, 1e-6),
                                 np.log10(fmax) - np.log10(fmin)))
        self.setXRange(t0, t1, padding=0)
        self.setYRange(np.log10(fmin), np.log10(fmax), padding=0)

    def clear(self) -> None:
        # NB: ImageItem.clear() detaches the item from the ViewBox, so replace
        # the image with a hidden 1x1 placeholder instead of calling it.
        self._img.setImage(np.zeros((1, 1)), autoLevels=False, levels=self.LEVELS)
        self._img.hide()
        self._t = np.array([])
        self._fy = np.array([])
        self._rows = np.zeros((0, 0))

    def _on_mouse(self, pos: QPointF):
        if self._rows.size == 0 or not self.sceneBoundingRect().contains(pos):
            return
        p = self.getPlotItem().vb.mapSceneToView(pos)
        t = p.x()
        if t < self._t[0] or t > self._t[-1]:
            return
        it = int(np.clip(np.searchsorted(self._t, t), 0, len(self._t) - 1))
        ir = int(np.clip(np.searchsorted(np.log10(self._fy), p.y()), 0, len(self._fy) - 1))
        self._vline.setPos(t)
        self._vline.show()
        self._readout.setText(f"<b>{self._t[it]:.1f} ms</b>  {fmt_freq_long(self._fy[ir])}"
                              f"<br>{self._rows[ir, it]:.1f} dB")
        self._readout.adjustSize()
        self._readout.show()
