"""Automatic preflight of the game window, run by the launcher at START.

Before a run starts, the launcher checks (read-only: EnumWindows and window
geometry; nothing is sent, nothing is moved or resized):
* the BlueStacks player window exists;
* a 16:9 game area can be resolved inside it (bsc.capture.viewport_for_window);
* that game area has the SAME shape as the S.C. Field calibration (within the
  calibration's own 1 % tolerance, live/scfield_calibration.py ASPECT_TOL) -
  otherwise every frame would be INVALID and the run could never control.
A different SIZE with the same shape is accepted (the calibration rescales),
and reported.  Problems are returned in plain language; the launcher refuses a
LIVE start on any of them and warns before a TEST RUN.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from live.scfield_calibration import ASPECT_TOL


def probe_bluestacks() -> dict[str, Any]:
    """Read-only: the BlueStacks window and its game area."""
    try:
        from bsc.capture import find_bluestacks_window, viewport_for_window
    except Exception as exc:  # noqa: BLE001
        return {"found": False, "stage": "import", "error": f"{type(exc).__name__}: {exc}"}
    try:
        window = find_bluestacks_window()
    except Exception as exc:  # noqa: BLE001
        return {"found": False, "stage": "window", "error": str(exc)}
    try:
        vp = viewport_for_window(window)
    except Exception as exc:  # noqa: BLE001
        return {"found": True, "stage": "viewport", "error": str(exc), "window_rect": list(window.rect)}
    return {"found": True, "stage": "ok", "window_rect": list(window.rect), "viewport": [vp.width, vp.height]}


#: replaceable in tests (tests never look at real windows)
PROBE: Callable[[], dict[str, Any]] = probe_bluestacks


@dataclass
class PreflightResult:
    problems: list[str] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.problems

    def text(self) -> str:
        if self.ok:
            vp = self.info.get("viewport")
            return f"Preflight OK: BlueStacks game area {vp[0]}x{vp[1]} matches the calibration shape"
        return "Preflight: " + " | ".join(self.problems)


def check_game_window(calibration: Any, probe: Optional[Callable[[], dict[str, Any]]] = None) -> PreflightResult:
    """``calibration``: the run's ScFieldCalibrationParams (approved or proposed), or None."""
    res = PreflightResult()
    p = (probe or PROBE)()
    res.info["probe"] = p
    if not p.get("found"):
        res.problems.append("BlueStacks window not found - open BlueStacks with the Offline Exhibition match "
                            "before START" + (f" ({p.get('error')})" if p.get("stage") == "import" else ""))
        return res
    if p.get("stage") != "ok":
        res.problems.append("no 16:9 game area found inside the BlueStacks window - show the whole game "
                            "(not minimised, not cropped) and try again")
        return res
    w, h = p["viewport"]
    res.info["viewport"] = [w, h]
    if calibration is None:
        res.problems.append("no S.C. Field calibration for this run")
        return res
    cw, ch = int(calibration.viewport_w), int(calibration.viewport_h)
    res.info["calibration_viewport"] = [cw, ch]
    aspect, aspect0 = w / max(1, h), cw / max(1, ch)
    res.info["aspect_error"] = round(abs(aspect - aspect0) / aspect0, 4)
    if abs(aspect - aspect0) / aspect0 > ASPECT_TOL:
        res.problems.append(f"the BlueStacks game area is {w}x{h}, another shape than the calibration "
                            f"({cw}x{ch}); resize BlueStacks to the same 16:9 shape")
    res.info["scale"] = round(w / max(1, cw), 3)
    return res
