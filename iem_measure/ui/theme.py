"""Light / dark themes for Qt widgets and plots."""
from __future__ import annotations

import sys
from dataclasses import dataclass

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication


@dataclass(frozen=True)
class Theme:
    name: str
    window: str
    base: str
    alt_base: str
    text: str
    muted: str
    button: str
    accent: str
    border: str
    plot_bg: str
    plot_fg: str
    grid_alpha: float
    target: str


DARK = Theme("dark", window="#1e2127", base="#16181d", alt_base="#20242b", text="#e6e8eb",
             muted="#9aa3ad", button="#2a2f37", accent="#4e9cf5", border="#353b45",
             plot_bg="#14161a", plot_fg="#c9ced6", grid_alpha=0.18, target="#e8e8e8")
LIGHT = Theme("light", window="#f3f4f6", base="#ffffff", alt_base="#f7f8fa", text="#1d2127",
              muted="#5f6b78", button="#e9ebef", accent="#1f6fd1", border="#cfd4db",
              plot_bg="#ffffff", plot_fg="#2b3036", grid_alpha=0.25, target="#202020")

THEMES = {"dark": DARK, "light": LIGHT}


def apply_theme(app: QApplication, theme: Theme) -> None:
    app.setStyle("Fusion")
    p = QPalette()
    c = QColor
    p.setColor(QPalette.Window, c(theme.window))
    p.setColor(QPalette.WindowText, c(theme.text))
    p.setColor(QPalette.Base, c(theme.base))
    p.setColor(QPalette.AlternateBase, c(theme.alt_base))
    p.setColor(QPalette.Text, c(theme.text))
    p.setColor(QPalette.Button, c(theme.button))
    p.setColor(QPalette.ButtonText, c(theme.text))
    p.setColor(QPalette.ToolTipBase, c(theme.base))
    p.setColor(QPalette.ToolTipText, c(theme.text))
    p.setColor(QPalette.Highlight, c(theme.accent))
    p.setColor(QPalette.HighlightedText, c("#ffffff"))
    p.setColor(QPalette.PlaceholderText, c(theme.muted))
    p.setColor(QPalette.Link, c(theme.accent))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, c(theme.muted))
    app.setPalette(p)
    app.setStyleSheet(f"""
        QGroupBox {{ border: 1px solid {theme.border}; border-radius: 6px; margin-top: 14px;
                     padding: 8px 6px 6px 6px; font-weight: 600; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; }}
        QPushButton#primary {{ background: {theme.accent}; color: white; border: none;
                     border-radius: 6px; padding: 9px 12px; font-size: 11pt; font-weight: 700; }}
        QPushButton#primary:disabled {{ background: {theme.border}; color: {theme.muted}; }}
        QPushButton#primary:hover {{ background: {QColor(theme.accent).lighter(115).name()}; }}
        QLabel#muted {{ color: {theme.muted}; }}
        QLabel#warn {{ color: #e5a33a; }}
        QToolBar {{ spacing: 6px; border: none; }}
        QSplitter::handle {{ background: {theme.border}; }}
        QTabWidget::pane {{ border: 1px solid {theme.border}; border-radius: 4px; }}
    """)


def default_font() -> QFont | None:
    if sys.platform == "win32":
        f = QFont("Yu Gothic UI")
        f.setPointSize(9)
        return f
    if sys.platform == "darwin":
        return None
    return None
