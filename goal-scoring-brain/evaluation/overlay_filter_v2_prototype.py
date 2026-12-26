"""PROTOTYPE (offline only) of a stricter screen-fixed overlay proof.

Not imported by the runtime.  The live filter (live/ball_filter.py) is unchanged.

Defect it addresses (recording 2026-12-05 22:44:06): the live column rule
proved a REAL ball held near the screen centre by the camera as an overlay
(object (468.6, 201.8) 65.9 px) and then hid it.

Physical discriminator, measured on every recording:
  * a HUD overlay is drawn at a fixed pixel size: its size jitter (relative
    MAD) was 1.35-1.41 % and it did not follow the camera zoom (elasticity
    0.015-0.062 while ref1's width varied 7-8 %);
  * the falsely proven real ball had a size jitter of 3.2 %.
So, on top of the live rule (one column, >= 40 detections, ref1 panned
>= 80 px), a proof here also needs, over the anchor's last WINDOW detections:
  * size relative MAD <= MAX_SIZE_REL_MAD, and
  * if the zoom (ref1 width) varied by >= MIN_ZOOM_VARIATION,
    |d log(size) / d log(zoom)| <= MAX_ELASTICITY.
Thresholds are analysis values from these recordings - proposals, not approved.
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from live.ball_filter import ScreenFixedBallFilter, _Anchor, _centre_size  # noqa: E402

MAX_SIZE_REL_MAD = 0.02
MIN_ZOOM_VARIATION = 0.05
MAX_ELASTICITY = 0.30
WINDOW = 40


def _rel_mad(v: list) -> float:
    m = statistics.median(v)
    return statistics.median(abs(x - m) for x in v) / m if m else float("inf")


def size_evidence(hist: list) -> tuple[bool, str]:
    """hist: [(size_px, zoom_px or None)] of one anchor."""
    sizes = [s for s, _z in hist]
    if len(sizes) < 10:
        return False, "too_few_sizes"
    rm = _rel_mad(sizes)
    if rm > MAX_SIZE_REL_MAD:
        return False, f"size_jitter_{rm:.4f}"
    zooms = [(s, z) for s, z in hist if z]
    if len(zooms) >= 10:
        zr = _rel_mad([z for _s, z in zooms])
        if zr >= MIN_ZOOM_VARIATION:
            el = float(np.polyfit(np.log([z for _s, z in zooms]), np.log([s for s, _z in zooms]), 1)[0])
            if abs(el) > MAX_ELASTICITY:
                return False, f"size_follows_zoom_{el:.3f}"
    return True, "ok"


class OverlayFilterV2(ScreenFixedBallFilter):
    """The live rule (copied, unchanged) plus the size-invariance veto."""

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.blocked_proofs: list[dict] = []

    def classify(self, *, t: float, viewport: tuple[int, int], ball_boxes: list, ref1_boxes: list) -> list[bool]:
        viewport = (int(viewport[0]), int(viewport[1]))
        if self.viewport is not None and viewport != self.viewport:
            self.reset()
        self.viewport = viewport
        lim = self.limits
        ref1_x = zoom = None
        if len(ref1_boxes) == 1:
            ref1_x = _centre_size(ref1_boxes[0])[0]
            zoom = float(ref1_boxes[0][2]) - float(ref1_boxes[0][0])
        self.anchors = [a for a in self.anchors if t - a.last_t <= lim.max_gap_s]
        keep, status = [], []
        self._static_now = []
        for box in ball_boxes:
            cx, cy, size = _centre_size(box)
            if self.matches_fixed(box):
                keep.append(False); status.append("overlay")
                continue
            anchor = next((a for a in self.anchors if a.matches(cx, size, lim)), None)
            if anchor is None:
                anchor = _Anchor(cx, cy, size, t, t, y_min=cy, y_max=cy)
                anchor.add(cy, ref1_x)
                anchor.hist = [(size, zoom)]
                self.anchors.append(anchor)
                if len(self.anchors) > lim.max_anchors:
                    self.anchors.sort(key=lambda a: a.last_t)
                    self.anchors.pop(0)
                keep.append(True); status.append("kept")
                continue
            anchor.frames += 1
            anchor.last_t = t
            anchor.add(cy, ref1_x)
            hist = getattr(anchor, "hist", [])
            hist.append((size, zoom))
            anchor.hist = hist[-WINDOW:]
            if anchor.frames >= lim.min_frames and anchor.pan_px >= lim.min_pan_px:
                ok, why = size_evidence(anchor.hist)
                if ok:
                    self.fixed.append((anchor.cx, anchor.cy, anchor.size))
                    self.anchors.remove(anchor)
                    self.learned_total += 1
                    keep.append(False); status.append("overlay")
                    continue
                if not any(b["object"][:1] == [round(anchor.cx, 1)] for b in self.blocked_proofs[-1:]):
                    self.blocked_proofs.append({"t": round(t, 3), "object": [round(anchor.cx, 1), round(anchor.cy, 1),
                                                                            round(anchor.size, 1)], "why": why})
            keep.append(True)
            if anchor.frames >= lim.static_frames:
                self._static_now.append((cx, size)); self.static_total += 1; status.append("static")
            else:
                status.append("kept")
        rejected = keep.count(False)
        self.rejected_total += rejected
        self.rejected_frames += rejected > 0
        self.last_status = status
        return keep
