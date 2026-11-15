"""Render the application icon (PNG + multi-size Windows .ico) with Qt.

    python packaging/make_icon.py

Writes iem_measure/resources/icon.png (256 px) and packaging/windows/icon.ico.
The .ico embeds PNG images (supported since Windows Vista).
"""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import (QColor, QGuiApplication, QImage, QLinearGradient, QPainter,  # noqa: E402
                           QPainterPath, QPen)

ROOT = Path(__file__).resolve().parents[1]
SIZES = [16, 24, 32, 48, 64, 128, 256]


def _curve(x: float) -> float:
    """IEM-like response shape on 0..1 (log-frequency), returns 0..1 (up = louder)."""
    import math
    bass = 0.16 / (1 + math.exp((x - 0.28) * 14))          # bass shelf
    peak = 0.30 * math.exp(-((x - 0.66) / 0.075) ** 2)      # ear-gain peak
    dip = -0.16 * math.exp(-((x - 0.80) / 0.03) ** 2)       # 6 kHz dip
    p2 = 0.14 * math.exp(-((x - 0.86) / 0.03) ** 2)         # 8 kHz peak
    roll = -0.35 * max(0.0, x - 0.90) / 0.10               # HF roll-off
    return 0.40 + bass + peak + dip + p2 + roll


def render(size: int) -> QImage:
    img = QImage(size, size, QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    s = float(size)
    m = s * 0.04
    r = QRectF(m, m, s - 2 * m, s - 2 * m)
    g = QLinearGradient(r.topLeft(), r.bottomRight())
    g.setColorAt(0, QColor("#24344a"))
    g.setColorAt(1, QColor("#0e141c"))
    p.setPen(Qt.NoPen)
    p.setBrush(g)
    p.drawRoundedRect(r, s * 0.20, s * 0.20)

    inner = r.adjusted(s * 0.12, s * 0.16, -s * 0.12, -s * 0.16)
    if size >= 48:  # grid only where it stays legible
        p.setPen(QPen(QColor(255, 255, 255, 38), max(1.0, s / 128)))
        for i in range(1, 4):
            x = inner.left() + inner.width() * i / 4
            p.drawLine(QPointF(x, inner.top()), QPointF(x, inner.bottom()))
        for i in range(1, 3):
            y = inner.top() + inner.height() * i / 3
            p.drawLine(QPointF(inner.left(), y), QPointF(inner.right(), y))

    path = QPainterPath()
    n = 120
    for i in range(n + 1):
        x = i / n
        px = inner.left() + inner.width() * x
        py = inner.bottom() - inner.height() * _curve(x)
        path.moveTo(px, py) if i == 0 else path.lineTo(px, py)
    width = max(1.6, s * (0.075 if size <= 32 else 0.06 if size <= 48 else 0.038))
    glow = QPen(QColor(78, 156, 245, 70), width * 2.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(glow)
    p.setBrush(Qt.NoBrush)
    if size >= 48:
        p.drawPath(path)
    p.setPen(QPen(QColor("#5aa8ff"), width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.drawPath(path)
    p.end()
    return img


def png_bytes(img: QImage) -> bytes:
    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.WriteOnly)
    img.save(buf, "PNG")
    buf.close()
    return bytes(ba)


def write_ico(path: Path, images: list[tuple[int, bytes]]) -> None:
    header = struct.pack("<HHH", 0, 1, len(images))
    offset = 6 + 16 * len(images)
    entries, blobs = b"", b""
    for size, data in images:
        dim = 0 if size >= 256 else size
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset + len(blobs))
        blobs += data
    path.write_bytes(header + entries + blobs)


def main() -> int:
    QGuiApplication(sys.argv[:1])
    res = ROOT / "iem_measure" / "resources"
    res.mkdir(parents=True, exist_ok=True)
    win = ROOT / "packaging" / "windows"
    win.mkdir(parents=True, exist_ok=True)
    imgs = {s: render(s) for s in SIZES}
    imgs[256].save(str(res / "icon.png"))
    write_ico(win / "icon.ico", [(s, png_bytes(imgs[s])) for s in SIZES])
    print("wrote", res / "icon.png", "and", win / "icon.ico")
    return 0


if __name__ == "__main__":
    sys.exit(main())
