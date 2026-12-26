"""Unreal ``FRichCurve`` evaluation.

The extracted keys all use ``InterpMode == 0`` which is ``RCIM_Linear`` in
UE4's ``ERichCurveInterpMode``, so plain linear interpolation is exact.
"""

from __future__ import annotations

from typing import Iterable, Sequence


class RichCurve:
    def __init__(self, keys: Iterable[Sequence[float]]):
        self.keys = sorted((float(t), float(v)) for t, v in keys)
        if not self.keys:
            raise ValueError("curve needs at least one key")

    def eval(self, x: float) -> float:
        keys = self.keys
        if x <= keys[0][0]:
            return keys[0][1]
        if x >= keys[-1][0]:
            return keys[-1][1]
        lo, hi = 0, len(keys) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if keys[mid][0] <= x:
                lo = mid
            else:
                hi = mid
        t0, v0 = keys[lo]
        t1, v1 = keys[hi]
        if t1 == t0:
            return v1
        a = (x - t0) / (t1 - t0)
        return v0 + (v1 - v0) * a

    def __call__(self, x: float) -> float:
        return self.eval(x)


def _from_cfg(name: str) -> RichCurve:
    from .data import CFG

    return RichCurve(CFG["curves"][name]["keys"])


BRAKE_FORCE = _from_cfg("brake_force")
MAX_GROUND_SPEED = _from_cfg("max_ground_speed")
NORMALIZED_DRIVE_FORCE = _from_cfg("normalized_drive_force")
