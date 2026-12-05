"""Data model: traces (curves) and project persistence."""
from __future__ import annotations

import io
import json
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import __version__
from .dsp.grid import GRID, PPO

PALETTE = [
    "#4e9cf5", "#f2615a", "#3ec27a", "#f5b13d", "#b07cf0", "#38c6d3",
    "#f07cc2", "#a3c43a", "#ff8f4d", "#8c9cff", "#e0d24a", "#5bd6a8",
]

KIND_MEAS = "measurement"
KIND_IMPORT = "imported"
KIND_DERIVED = "derived"
KIND_TARGET = "target"


@dataclass
class Trace:
    name: str
    mag_db: np.ndarray                        # on GRID, already calibrated
    kind: str = KIND_MEAS
    phase_deg: np.ndarray | None = None
    distortion: dict[int, np.ndarray] = field(default_factory=dict)
    color: str = PALETTE[0]
    visible: bool = True
    offset_db: float = 0.0                    # user offset (display + export)
    ir: np.ndarray | None = None              # raw deconvolved IR (float32)
    fs: int | None = None
    cal_db: np.ndarray | None = None          # calibration subtracted (on GRID)
    impedance: np.ndarray | None = None       # |Z| on GRID [ohm] (impedance traces)
    z_phase_deg: np.ndarray | None = None     # impedance phase on GRID [deg]
    crosstalk_l: np.ndarray | None = None     # R-ear level from L drive, re L ear [dB]
    crosstalk_r: np.ndarray | None = None     # L-ear level from R drive, re R ear [dB]
    match_db: np.ndarray | None = None        # L (L drive) − R (R drive) level [dB]
    match_phase_deg: np.ndarray | None = None # same, peak-aligned [deg]
    ild_db: np.ndarray | None = None          # center drive L − R level [dB]
    itd_ms: np.ndarray | None = None          # center drive L − R group delay [ms]
    snr_db: np.ndarray | None = None          # signal-to-noise ratio on GRID [dB] (None: not estimated)
    noise_unit_db: np.ndarray | None = None   # measurement noise per unit window energy on GRID [dB]
    meta: dict = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    @property
    def channel(self) -> str:
        return self.meta.get("channel", "")

    @property
    def is_impedance(self) -> bool:
        return self.impedance is not None

    @property
    def is_spatial(self) -> bool:
        return self.crosstalk_l is not None or self.crosstalk_r is not None

    def display_mag(self) -> np.ndarray:
        return self.mag_db + self.offset_db


_ARRAYS = ("mag_db", "phase_deg", "ir", "cal_db", "impedance", "z_phase_deg",
           "crosstalk_l", "crosstalk_r", "match_db", "match_phase_deg", "ild_db", "itd_ms", "snr_db", "noise_unit_db")


def save_project(path: str | Path, traces: list[Trace], view: dict | None = None) -> None:
    path = Path(path)
    meta = {"app": "IEM Measure", "version": __version__, "grid_ppo": PPO,
            "grid_len": len(GRID), "view": view or {}, "traces": []}
    tmp = path.with_suffix(path.suffix + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for t in traces:
            entry = {"id": t.id, "name": t.name, "kind": t.kind, "color": t.color,
                     "visible": t.visible, "offset_db": t.offset_db, "fs": t.fs,
                     "meta": t.meta, "arrays": [], "harmonics": sorted(t.distortion)}
            for a in _ARRAYS:
                v = getattr(t, a)
                if v is not None:
                    _put(z, f"arrays/{t.id}/{a}.npy", v)
                    entry["arrays"].append(a)
            for k, v in t.distortion.items():
                _put(z, f"arrays/{t.id}/h{k}.npy", v)
            meta["traces"].append(entry)
        z.writestr("project.json", json.dumps(meta, ensure_ascii=False, indent=1, default=_json_default))
    tmp.replace(path)


def load_project(path: str | Path) -> tuple[list[Trace], dict]:
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read("project.json").decode("utf-8"))
        if meta.get("grid_len") != len(GRID):
            raise ValueError("プロジェクトの周波数グリッドが一致しません")
        traces = []
        for e in meta["traces"]:
            arrs = {a: _get(z, f"arrays/{e['id']}/{a}.npy") for a in e.get("arrays", [])}
            dist = {int(k): _get(z, f"arrays/{e['id']}/h{k}.npy") for k in e.get("harmonics", [])}
            traces.append(Trace(
                name=e["name"], mag_db=arrs["mag_db"], kind=e.get("kind", KIND_MEAS),
                phase_deg=arrs.get("phase_deg"), distortion=dist, color=e.get("color", PALETTE[0]),
                visible=e.get("visible", True), offset_db=e.get("offset_db", 0.0),
                ir=arrs.get("ir"), fs=e.get("fs"), cal_db=arrs.get("cal_db"),
                impedance=arrs.get("impedance"), z_phase_deg=arrs.get("z_phase_deg"),
                crosstalk_l=arrs.get("crosstalk_l"), crosstalk_r=arrs.get("crosstalk_r"),
                match_db=arrs.get("match_db"), match_phase_deg=arrs.get("match_phase_deg"),
                ild_db=arrs.get("ild_db"), itd_ms=arrs.get("itd_ms"), snr_db=arrs.get("snr_db"),
                noise_unit_db=arrs.get("noise_unit_db"),
                meta=e.get("meta", {}), id=e["id"]))
    return traces, meta.get("view", {})


def _put(z: zipfile.ZipFile, name: str, arr: np.ndarray) -> None:
    b = io.BytesIO()
    np.save(b, np.asarray(arr), allow_pickle=False)
    z.writestr(name, b.getvalue())


def _get(z: zipfile.ZipFile, name: str) -> np.ndarray:
    return np.load(io.BytesIO(z.read(name)), allow_pickle=False)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
