"""Calibration sets: microphone/coupler response files + coupler information sheets.

A calibration folder as delivered with an IEC 60318-4 (711) coupler, e.g.::

    12345.mic                       1/3-octave response (freq, dB re 1 kHz)
    12345_per24.mic                 1/24-octave response
    coupler_information/12345.xls   serial, sensitivity [mV/Pa], resonance, conditions, date

:func:`find_calibration_set` picks the most detailed response file and the
information sheet; :func:`read_coupler_info` reads the sheet (.xls via xlrd,
.xlsx via openpyxl when installed).
"""
from __future__ import annotations

import datetime as _dt
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .fileio import read_curve_text

RESPONSE_SUFFIXES = {".mic", ".cal", ".frd", ".txt", ".csv"}
INFO_SUFFIXES = {".xls", ".xlsx"}


@dataclass
class CouplerInfo:
    serial: str = ""
    sensitivity_mv_pa: float | None = None
    resonance_khz: float | None = None
    test_frequency_hz: float | None = None
    standard: str = ""
    cal_date: str = ""                      # ISO date
    response_note: str = ""                 # e.g. "re.500hz 1/24 OCT"
    conditions: dict = field(default_factory=dict)
    source: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "CouplerInfo | None":
        if not d:
            return None
        f = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in f})

    def summary(self) -> str:
        parts = []
        if self.serial:
            parts.append(f"S/N {self.serial}")
        if self.sensitivity_mv_pa:
            parts.append(f"{self.sensitivity_mv_pa:g} mV/Pa")
        if self.resonance_khz:
            parts.append(f"共振 {self.resonance_khz:g} kHz")
        if self.cal_date:
            parts.append(f"校正日 {self.cal_date}")
        if self.standard:
            parts.append(self.standard)
        return "  /  ".join(parts)

    def age_days(self, today: _dt.date | None = None) -> int | None:
        try:
            d = _dt.date.fromisoformat(self.cal_date)
        except ValueError:
            return None
        return ((today or _dt.date.today()) - d).days


# ---------------------------------------------------------------------- parsing
def _num(v) -> float | None:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    m = re.search(r"[-+]?\d+(?:\.\d+)?", str(v))
    return float(m.group()) if m else None


def _excel_date(v) -> str:
    if isinstance(v, (_dt.date, _dt.datetime)):
        return (v.date() if isinstance(v, _dt.datetime) else v).isoformat()
    n = _num(v)
    if n is not None and 20000 < n < 80000:  # Excel serial day number (1954..2119)
        return (_dt.date(1899, 12, 30) + _dt.timedelta(days=int(n))).isoformat()
    s = str(v).strip()
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d.%m.%Y", "%Y.%m.%d"):
        try:
            return _dt.datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            pass
    return s


def _fmt_serial(v) -> str:
    n = _num(v)
    if isinstance(v, float) and n is not None and n.is_integer():
        return str(int(n))
    return str(v).strip()


def parse_info_rows(rows: list[list], source: str = "") -> CouplerInfo:
    """Interpret label/value rows of a coupler information sheet."""
    info = CouplerInfo(source=source)
    cond_keys = {"temperature": "温度", "humidity": "湿度", "pressure": "気圧",
                 "polarization": "偏極電圧", "voltage": "電源"}
    last_label = ""
    for raw in rows:
        cells = [c for c in raw if str(c).strip() != ""]
        if not cells:
            continue
        label = str(cells[0]).strip()
        low = label.lower()
        vals = cells[1:]
        val = vals[0] if vals else None
        unit = str(vals[1]).strip().lower() if len(vals) > 1 else ""
        if "serial" in low and val is not None:
            info.serial = _fmt_serial(val)
        elif "sensitivity" in low and val is not None:
            n = _num(val)
            if n is not None:
                if "db" in unit:            # dB re 1 V/Pa
                    n = 1000 * 10 ** (n / 20)
                elif "mv" not in unit and "v/pa" in unit:
                    n = n * 1000
                info.sensitivity_mv_pa = n
        elif "resonan" in low and val is not None:
            n = _num(val)
            if n is not None:
                info.resonance_khz = n / 1000 if unit.startswith("hz") else n
        elif "test frequency" in low and val is not None:
            n = _num(val)
            if n is not None:
                info.test_frequency_hz = n * 1000 if unit.startswith("khz") else n
        elif "conform" in low:
            info.standard = " / ".join(str(v).strip() for v in vals)
        elif low.startswith(("itu", "iec", "ansi")) and "conform" in last_label:
            info.standard = " / ".join(x for x in (info.standard, label) if x)
            continue  # keep last_label so several standard lines are collected
        elif "date" in low and val is not None:
            info.cal_date = _excel_date(val)
        elif "frequency response" in low:
            rest = label[len("frequency response"):].strip()
            info.response_note = " ".join([rest] + [str(v).strip() for v in vals]).strip()
        else:
            for key, name in cond_keys.items():
                if key in low and val is not None:
                    v = str(val).strip()
                    if isinstance(val, float) and val.is_integer():
                        v = str(int(val))
                    numeric = _num(val) is not None
                    info.conditions[name] = f"{v} {vals[1]}".strip() if len(vals) > 1 and numeric else v
                    break
        last_label = low
    return info


def read_coupler_info(path: str | Path) -> CouplerInfo:
    path = Path(path)
    suf = path.suffix.lower()
    rows: list[list] = []
    if suf == ".xls":
        try:
            import xlrd
        except ImportError as e:
            raise RuntimeError("Excel (.xls) の読み込みには xlrd が必要です: pip install xlrd") from e
        wb = xlrd.open_workbook(str(path))
        for sh in wb.sheets():
            for r in range(sh.nrows):
                row = []
                for c in range(sh.ncols):
                    cell = sh.cell(r, c)
                    if cell.ctype == xlrd.XL_CELL_DATE:
                        row.append(xlrd.xldate_as_datetime(cell.value, wb.datemode).date())
                    else:
                        row.append(cell.value)
                rows.append(row)
    elif suf == ".xlsx":
        try:
            import openpyxl
        except ImportError as e:
            raise RuntimeError("Excel (.xlsx) の読み込みには openpyxl が必要です: pip install openpyxl") from e
        wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        for ws in wb.worksheets:
            for row in ws.iter_rows(values_only=True):
                rows.append(["" if v is None else v for v in row])
    else:
        raise ValueError(f"対応していない形式です: {path.suffix}")
    info = parse_info_rows(rows, source=str(path))
    if not (info.serial or info.sensitivity_mv_pa):
        raise ValueError("シリアル番号や感度が見つかりませんでした (カップラー情報のシートではない可能性があります)")
    return info


# ---------------------------------------------------------------------- folders
@dataclass
class CalibrationSet:
    response_path: Path | None = None
    response_points: int = 0
    info: CouplerInfo | None = None
    info_path: Path | None = None
    alternatives: list[Path] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)


def find_calibration_set(folder: str | Path) -> CalibrationSet:
    """Scan a folder (recursively) for a response file and an information sheet.

    The response file with the most data points wins (e.g. the 1/24-octave
    ``.mic`` over the 1/3-octave one); ``.mic`` files are preferred on ties.
    """
    folder = Path(folder)
    out = CalibrationSet()
    responses: list[tuple[int, int, Path]] = []
    for p in sorted(folder.rglob("*")):
        if not p.is_file():
            continue
        suf = p.suffix.lower()
        if suf in INFO_SUFFIXES and out.info is None:
            try:
                out.info = read_coupler_info(p)
                out.info_path = p
            except Exception as e:
                out.messages.append(f"{p.name}: {e}")
        elif suf in RESPONSE_SUFFIXES:
            try:
                f, _m, _ = read_curve_text(p)
            except Exception:
                continue
            if len(f) >= 3 and f.min() < 100 and f.max() > 5000:
                responses.append((len(f), 1 if suf == ".mic" else 0, p))
    if responses:
        responses.sort(key=lambda r: (r[0], r[1]), reverse=True)
        out.response_points = responses[0][0]
        out.response_path = responses[0][2]
        out.alternatives = [r[2] for r in responses[1:]]
    if out.response_path is None:
        out.messages.append("周波数特性の校正ファイル (.mic など) が見つかりませんでした")
    if out.info and out.info.serial and out.response_path and out.info.serial not in out.response_path.name:
        out.messages.append(f"校正ファイル名 ({out.response_path.name}) にシリアル {out.info.serial} が含まれていません")
    return out


def spl_offset_from_sensitivity(sens_mv_pa: float, fullscale_dbu: float) -> float:
    """dBFS -> dB SPL offset from mic sensitivity and the input's 0 dBFS level.

    A 94 dB SPL (1 Pa) tone gives ``sens`` mV rms; 0 dBFS (full-scale sine)
    corresponds to ``fullscale_dbu`` dBu rms (0 dBu = 0.7746 V).
    """
    v_fs = 0.7745967 * 10 ** (fullscale_dbu / 20)
    level_dbfs = 20 * math.log10((sens_mv_pa / 1000.0) / v_fs)
    return 94.0 - level_dbfs
