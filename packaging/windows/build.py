r"""Build the Windows distribution of IEM Measure.

Run from the repository root with the project's virtual environment
(build_windows.bat does all of this):

    python packaging\windows\build.py                 # app folder + portable zip + installer
    python packaging\windows\build.py --no-installer  # skip Inno Setup
    python packaging\windows\build.py --skip-selftest

Outputs in dist\:
    IEM_Measure\IEM_Measure.exe              application folder
    IEM_Measure-<ver>-win64-portable.zip     unzip and run (settings stored next to the exe)
    IEM_Measure-<ver>-setup.exe              installer (needs Inno Setup 6)
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WIN = ROOT / "packaging" / "windows"
DIST = ROOT / "dist"
BUILD = ROOT / "build"
APP_DIR = DIST / "IEM_Measure"
EXE = APP_DIR / "IEM_Measure.exe"

PORTABLE_NOTE = """IEM Measure (ポータブル版)

このファイルがあると、設定と自動保存データは同じフォルダ内の data\\ に保存されます
(レジストリや AppData は使いません)。通常の保存場所を使う場合はこのファイルを削除してください。

If this file exists, settings and the autosaved session are stored in data\\ next to
IEM_Measure.exe instead of the registry / AppData. Delete it to use the normal locations.
"""


def log(msg: str) -> None:
    print(f"[build] {msg}", flush=True)


def app_version() -> str:
    text = (ROOT / "iem_measure" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'__version__\s*=\s*"([^"]+)"', text)
    if not m:
        raise SystemExit("version not found in iem_measure/__init__.py")
    return m.group(1)


def write_version_info(ver: str) -> Path:
    nums = [int(x) for x in re.findall(r"\d+", ver)[:4]]
    nums += [0] * (4 - len(nums))
    t = tuple(nums)
    BUILD.mkdir(parents=True, exist_ok=True)
    path = BUILD / "version_info.txt"
    path.write_text(f"""# UTF-8
VSVersionInfo(
  ffi=FixedFileInfo(filevers={t}, prodvers={t}, mask=0x3f, flags=0x0, OS=0x40004,
                    fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[
    StringFileInfo([StringTable('040904B0', [
      StringStruct('CompanyName', 'IEM Measure'),
      StringStruct('FileDescription', 'IEM Measure - IEM frequency response / distortion measurement'),
      StringStruct('FileVersion', '{ver}'),
      StringStruct('InternalName', 'IEM_Measure'),
      StringStruct('OriginalFilename', 'IEM_Measure.exe'),
      StringStruct('ProductName', 'IEM Measure'),
      StringStruct('ProductVersion', '{ver}')])]),
    VarFileInfo([VarStruct('Translation', [0x0409, 1200])])
  ]
)
""", encoding="utf-8")
    return path


def run_pyinstaller() -> None:
    if APP_DIR.exists():
        shutil.rmtree(APP_DIR)
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
           "--distpath", str(DIST), "--workpath", str(BUILD / "pyinstaller"),
           str(WIN / "iem_measure.spec")]
    log(" ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)
    if not EXE.exists():
        raise SystemExit(f"PyInstaller did not produce {EXE}")


def selftest(exe: Path) -> None:
    """Run a simulated measurement through the packaged GUI (headless)."""
    with tempfile.TemporaryDirectory() as home:
        env = dict(os.environ, IEM_MEASURE_HOME=home, QT_QPA_PLATFORM="offscreen")
        r = subprocess.run([str(exe), "--selftest"], env=env, timeout=180)
        msg = (Path(home) / "selftest.log").read_text(encoding="utf-8").strip() \
            if (Path(home) / "selftest.log").exists() else "(no log)"
    if r.returncode != 0 or "OK" not in msg:
        raise SystemExit(f"selftest failed (exit {r.returncode}): {msg}")
    log(f"selftest: {msg}")


def make_portable_zip(ver: str) -> Path:
    out = DIST / f"IEM_Measure-{ver}-win64-portable.zip"
    out.unlink(missing_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(APP_DIR.rglob("*")):
            if f.is_file():
                z.write(f, Path("IEM_Measure") / f.relative_to(APP_DIR))
        z.writestr("IEM_Measure/portable.txt", PORTABLE_NOTE.replace("\n", "\r\n").encode("utf-8-sig"))
        readme = ROOT / "README.md"
        if readme.exists():
            z.write(readme, "IEM_Measure/README.md")
    return out


def find_iscc() -> Path | None:
    found = shutil.which("ISCC") or shutil.which("iscc")
    if found:
        return Path(found)
    bases = [os.environ.get("LOCALAPPDATA", "") + r"\Programs",
             os.environ.get("ProgramFiles(x86)", ""), os.environ.get("ProgramFiles", "")]
    for b in bases:
        p = Path(b) / "Inno Setup 6" / "ISCC.exe"
        if b and p.exists():
            return p
    return None


def build_installer(ver: str) -> Path | None:
    iscc = find_iscc()
    if iscc is None:
        log("Inno Setup 6 が見つからないためインストーラを作成しません。")
        log("  インストール例:  winget install --id JRSoftware.InnoSetup -e --scope user")
        return None
    out = DIST / f"IEM_Measure-{ver}-setup.exe"
    out.unlink(missing_ok=True)
    cmd = [str(iscc), "/Q", f"/DAppVersion={ver}", f"/DSourceDir={APP_DIR}", f"/DOutputDir={DIST}",
           str(WIN / "installer.iss")]
    log(" ".join(cmd))
    subprocess.run(cmd, check=True, cwd=WIN)
    if not out.exists():
        raise SystemExit(f"Inno Setup did not produce {out}")
    return out


def folder_size_mb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-installer", action="store_true", help="do not run Inno Setup")
    ap.add_argument("--skip-selftest", action="store_true", help="do not run the packaged selftest")
    args = ap.parse_args()
    if sys.platform != "win32":
        raise SystemExit("Windows で実行してください (PyInstaller はクロスビルドできません)")

    ver = app_version()
    log(f"IEM Measure {ver}")
    write_version_info(ver)
    run_pyinstaller()
    log(f"app folder: {APP_DIR} ({folder_size_mb(APP_DIR):.0f} MB)")
    if not args.skip_selftest:
        selftest(EXE)
    z = make_portable_zip(ver)
    log(f"portable zip: {z} ({z.stat().st_size / 1e6:.0f} MB)")
    if not args.no_installer:
        inst = build_installer(ver)
        if inst:
            log(f"installer: {inst} ({inst.stat().st_size / 1e6:.0f} MB)")
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
