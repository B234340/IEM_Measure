"""Windows audio enhancements ("SysFx") detection, and a cheap device-change signature.

Windows can run an enhancement chain (AGC, noise suppression, EQ, ...) on every
shared-mode stream.  It corrupts a measurement, so the app warns about it and
recommends WASAPI exclusive mode (which bypasses the chain) or turning the
enhancements off.  Detection is read-only: the app never changes the setting.

The per-endpoint flag lives in the registry
``HKLM\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\MMDevices\\Audio\\{Capture|Render}\\<id>\\FxProperties``
as ``{1da5d803-d492-4edd-8c23-e0c0ffee7f0e},5`` (Disable_SysFx): 1 = disabled,
0 or missing = enabled.  Drivers may keep further private effects that this
flag does not cover, so a "disabled" answer is not a guarantee.
"""
from __future__ import annotations

import sys

_MM = r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio"
_K_DESC = "{a45c254e-df1c-4efd-8020-67d146a850e0},2"       # "マイク" / "スピーカー"
_K_IFACE = "{b3f8fa53-0004-438e-9003-51a46e139bfc},6"      # "USB Sound Device"
_K_DISABLE = "{1da5d803-d492-4edd-8c23-e0c0ffee7f0e},5"    # Disable_SysFx

# Host APIs whose streams pass through the Windows enhancement chain when not exclusive.
FX_HOSTAPIS = ("Windows WASAPI", "MME", "Windows DirectSound")


def _norm(s: str) -> str:
    return " ".join(str(s).split()).casefold()


def split_device_name(name: str) -> tuple[str, str]:
    """``"マイク (3- USB Sound Device   )"`` -> ``("マイク", "USB Sound Device")``."""
    name = name.strip()
    i = name.find(" (")
    if i < 0:
        return name, ""
    # MME truncates long names to 31 characters, so the closing ")" may be missing.
    desc, inner = name[:i], name[i + 2:].removesuffix(")").strip()
    j = 0
    while j < len(inner) and inner[j].isdigit():   # MME/WASAPI prefix "3- "
        j += 1
    if j and inner[j:j + 1] == "-":
        inner = inner[j + 1:]
    return desc.strip(), inner.strip()


def match_endpoint(name: str, entries: list[dict]) -> dict | None:
    """Pick the active endpoint that ``name`` (a PortAudio device name) refers to.

    Returns ``None`` when nothing matches or the match is ambiguous with
    conflicting answers.
    """
    desc, iface = split_device_name(name)
    d, i = _norm(desc), _norm(iface)
    hits = []
    for e in entries:
        if e.get("state") != 1:
            continue
        ed, ei = _norm(e.get("desc", "")), _norm(e.get("iface", ""))
        if d and ed and ed != d and not (len(d) >= 28 and ed.startswith(d)):
            continue
        if i and ei and not (ei.startswith(i) or i.startswith(ei)):
            continue
        if (d and ed) or (i and ei):
            hits.append(e)
    if not hits:
        return None
    if len({bool(h.get("disabled")) for h in hits}) > 1:
        return None
    return hits[0]


def _endpoints(kind: str) -> list[dict]:
    import winreg
    out = []
    try:
        base = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, f"{_MM}\\{kind}")
    except OSError:
        return out
    with base:
        i = 0
        while True:
            try:
                guid = winreg.EnumKey(base, i)
            except OSError:
                break
            i += 1
            try:
                with winreg.OpenKey(base, guid) as k:
                    state = winreg.QueryValueEx(k, "DeviceState")[0]
                e = {"id": guid, "state": state, "desc": "", "iface": "", "disabled": False}
                try:
                    with winreg.OpenKey(base, guid + "\\Properties") as k:
                        e["desc"] = str(winreg.QueryValueEx(k, _K_DESC)[0])
                        try:
                            e["iface"] = str(winreg.QueryValueEx(k, _K_IFACE)[0])
                        except OSError:
                            pass
                except OSError:
                    pass
                try:
                    with winreg.OpenKey(base, guid + "\\FxProperties") as k:
                        e["disabled"] = int(winreg.QueryValueEx(k, _K_DISABLE)[0]) == 1
                except OSError:
                    pass
                out.append(e)
            except OSError:
                continue
    return out


def enhancements_enabled(name: str, capture: bool) -> bool | None:
    """True: Windows enhancements are on for this endpoint; False: off; None: unknown."""
    if sys.platform != "win32" or not name:
        return None
    try:
        e = match_endpoint(name, _endpoints("Capture" if capture else "Render"))
    except Exception:
        return None
    if e is None:
        return None
    return not e["disabled"]


def enhancement_warnings(hostapi: str, in_device: str, out_device: str, exclusive: bool) -> list[str]:
    """Human-readable warnings (Japanese); empty when nothing to report."""
    if sys.platform != "win32" or hostapi not in FX_HOSTAPIS:
        return []
    if exclusive and "WASAPI" in hostapi:
        return []     # exclusive mode bypasses the enhancement chain
    bad = []
    if enhancements_enabled(in_device, True):
        bad.append("入力 (マイク)")
    if enhancements_enabled(out_device, False):
        bad.append("出力 (スピーカー)")
    if not bad:
        return []
    return [f"Windows のオーディオ拡張が {' と '.join(bad)} で有効になっている可能性があります。"
            "自動ゲイン・ノイズ抑制・イコライザなどが測定を歪めます。"
            "「WASAPI 排他モード」にするか、サウンド設定の各デバイスのプロパティ → 拡張機能で"
            "「オーディオ拡張を有効にする」をオフにしてください。"]


def system_signature() -> object | None:
    """Cheap fingerprint of the connected audio endpoints; ``None`` if unavailable.

    Used to decide when PortAudio must be re-initialised to see new devices.
    """
    try:
        if sys.platform == "win32":
            return tuple(sorted((e["id"], e["state"]) for kind in ("Capture", "Render")
                                for e in _endpoints(kind)))
        if sys.platform.startswith("linux"):
            with open("/proc/asound/cards", encoding="utf-8", errors="replace") as f:
                return f.read()
    except Exception:
        pass
    return None
