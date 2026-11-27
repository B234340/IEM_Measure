import datetime as dt
import math
import os
from pathlib import Path

import numpy as np
import pytest

from iem_measure.calfiles import (CouplerInfo, find_calibration_set, parse_info_rows,
                                  spl_offset_from_sensitivity)
from iem_measure.dsp.grid import GRID, value_at
from iem_measure.fileio import load_calibration
from iem_measure.measure import Calibration

# Optional check against a real calibration folder: set IEM_CAL_DIR=<folder>
_CAL_ENV = os.environ.get("IEM_CAL_DIR", "")
REAL_DIR = Path(_CAL_ENV) if _CAL_ENV else None


def _write_mic(path: Path, freqs, dbs):
    # same layout as the coupler vendor's .mic files: header, leading TAB, CRLF
    lines = ["Freq      dB\tComment: \t"] + [f"\t{f:.5f}\t{d:.5f}" for f, d in zip(freqs, dbs)]
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode("ascii"))


def test_mic_format_parses(tmp_path):
    p = tmp_path / "123.mic"
    _write_mic(p, [10, 100, 1000, 10000, 20000], [-1.5, -0.1, 0.0, -0.8, -4.2])
    c = load_calibration(p)
    assert abs(value_at(c, 1000)) < 0.01  # grid interpolation
    assert abs(value_at(c, 10000) + 0.8) < 0.01  # grid interpolation
    assert abs(c[0] + 1.5) < 0.01  # held below the first point


SHEET = [
    ["serial No:", 12345.0, "", ""],
    ["sensitivity:", 31.5, "mv/pa"],
    ["Resonant Frequency", 13.1, "khz"],
    [""],
    ["calibration Conditions:"],
    ["Temperature:", 20.0, "℃"],
    ["Relative Humidity:", 50.0, "%"],
    ["Barometric Pressure:", 1013.0, "hPa"],
    ["Test Frequency:", 1000.0, "hz"],
    ["Polarization voltage:", "（prepolarized）", "V"],
    ["Conforms to:", "IEC 318-4"],
    ["ITU-T Rec.P57 Type 2"],
    ["Calibration Date:", 46000.0],
    ["Frequency Response re.500hz", "1/24 OCT"],
]


def test_parse_info_rows():
    info = parse_info_rows(SHEET, "x.xls")
    assert info.serial == "12345"
    assert info.sensitivity_mv_pa == 31.5
    assert info.resonance_khz == 13.1
    assert info.test_frequency_hz == 1000.0
    assert info.standard == "IEC 318-4 / ITU-T Rec.P57 Type 2"
    assert info.cal_date == (dt.date(1899, 12, 30) + dt.timedelta(days=46000)).isoformat()
    assert info.conditions["温度"] == "20 ℃" and info.conditions["偏極電圧"] == "（prepolarized）"
    assert "1/24 OCT" in info.response_note
    assert CouplerInfo.from_dict(info.to_dict()) == info
    assert "12345" in info.summary()


def test_parse_sensitivity_units():
    assert parse_info_rows([["Sensitivity", -40.0, "dB re 1V/Pa"]]).sensitivity_mv_pa == pytest.approx(10.0)
    assert parse_info_rows([["Sensitivity", 0.05, "V/Pa"]]).sensitivity_mv_pa == pytest.approx(50.0)


def test_find_calibration_set_prefers_detailed_file(tmp_path):
    f3 = [10 * 2 ** (i / 3) for i in range(32)]
    f24 = [10 * 2 ** (i / 24) for i in range(250)]
    _write_mic(tmp_path / "123.mic", f3, [0.0] * len(f3))
    _write_mic(tmp_path / "123_per24.mic", f24, [0.0] * len(f24))
    (tmp_path / "notes.txt").write_text("just some notes\n")
    cs = find_calibration_set(tmp_path)
    assert cs.response_path.name == "123_per24.mic"
    assert [p.name for p in cs.alternatives] == ["123.mic"]
    assert cs.info is None


def test_spl_offset_from_sensitivity():
    # 1 Pa -> 31.6 mV; full scale 0 dBu (0.775 V) -> -27.8 dBFS -> offset 121.8 dB
    off = spl_offset_from_sensitivity(31.6, 0.0)
    assert off == pytest.approx(94 - 20 * math.log10(0.0316 / 0.7745967), abs=1e-9)


def test_mic_cal_is_referenced_to_1khz():
    cal = np.where(GRID > 0, 0.5, np.nan)          # constant +0.5 dB file
    cal = cal + np.where(GRID > 5000, 2.0, 0.0)
    c = Calibration(mic_cal=cal)
    tot = c.total()
    assert abs(value_at(tot, 1000)) < 1e-9          # no level shift at 1 kHz
    assert abs(value_at(tot, 10000) - 2.0) < 1e-9


@pytest.mark.skipif(REAL_DIR is None or not REAL_DIR.is_dir(), reason="IEM_CAL_DIR not set")
def test_real_calibration_folder():
    cs = find_calibration_set(REAL_DIR)
    assert cs.response_path is not None and cs.response_points > 100
    assert cs.info is not None and cs.info.serial and cs.info.sensitivity_mv_pa
    assert cs.info.serial in cs.response_path.name
    cal = load_calibration(cs.response_path)
    assert abs(value_at(cal, 1000)) < 0.05
