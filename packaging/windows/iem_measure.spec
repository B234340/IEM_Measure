# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for IEM Measure on Windows.
# Normally run through:  python packaging/windows/build.py
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files

ROOT = Path(SPECPATH).resolve().parents[1]
BUILD = ROOT / "build"

# Drop files the app never uses (saves ~35 MB):
#  - software OpenGL fallback (widgets are drawn with the raster engine)
#  - Qt translations other than Japanese
#  - PortAudio builds for other platforms / 32-bit Windows
KEEP_TRANSLATIONS = {"qtbase_ja.qm", "qt_ja.qm"}


def keep(dest: str) -> bool:
    d = dest.replace("\\", "/").lower()
    name = d.rsplit("/", 1)[-1]
    if name == "opengl32sw.dll":
        return False
    if "/translations/" in d and name.endswith(".qm"):
        return name in KEEP_TRANSLATIONS
    if "portaudio-binaries/" in d and name.endswith((".dll", ".dylib", ".so")):
        return "64bit" in name
    return True


a = Analysis(
    [str(ROOT / "run.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[(str(ROOT / "iem_measure" / "resources"), "iem_measure/resources")]
          + collect_data_files("_sounddevice_data"),
    # pyqtgraph.Qt.OpenGLHelpers loads these via importlib (invisible to the analyser)
    hiddenimports=["PySide6.QtOpenGL", "PySide6.QtOpenGLWidgets"],
    hookspath=[],
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "IPython", "pytest",
              "PySide6.QtSvg", "PySide6.QtNetwork",
              "PySide6.QtQml", "PySide6.QtQuick"],
    noarchive=False,
)
a.binaries = [b for b in a.binaries if keep(b[0])]
a.datas = [d for d in a.datas if keep(d[0])]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="IEM_Measure",
    icon=str(ROOT / "packaging" / "windows" / "icon.ico"),
    version=str(BUILD / "version_info.txt"),
    console=False,
    debug=False,
    strip=False,
    upx=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="IEM_Measure",
)
