"""Reject SCREEN-FIXED objects that the detector labels "ball", and mark
ball detections that cannot be classified (static on screen) as unusable for
calibration.

Evidence (TEST RUN 2026-12-05 18:18:45; docs/handoff/GSB-SCALE-REFERENCE-INVESTIGATION.md
and docs/handoff/GSB-OVERLAYS.md):
* 3,054 "ball" detections of ~50 px sat in ONE screen column (x ~ 900) at
  heights from y = 33 to 510 while the camera panned the world-fixed marker
  ref1 by up to ~690 px: an indicator pinned to the right edge that slides
  vertically.  It does not move horizontally while the world does, so it is
  fixed to the SCREEN, not to the field: it cannot be the ball.
* The real ball never stayed in one column for >= 30 detections while ref1
  panned >= 80 px (longest: 19 detections / 56 px with the camera following;
  62 detections with the camera still at a kickoff).

The rules - camera motion decides, stillness alone never rejects:
1. OVERLAY (rejected): a candidate whose screen x stays within ``pos_tol_px``
   (any y; same size) for >= ``min_frames`` detections while the identified
   ref1 moved >= ``min_pan_px`` in those frames.  Once proven, the column and
   size are remembered for the viewport and later matching detections are
   rejected at once (any y).  A real ball of another size in that column is
   kept.  A viewport change forgets everything.
2. STATIC (kept, but AMBIGUOUS): a candidate that has stayed in one column for
   >= ``static_frames`` detections without that proof - a ball at rest with a
   still camera looks exactly like an overlay with a still camera.  It is NOT
   removed (the tracker and the policy still get it) but ``sample_usable``
   refuses it as a calibration sample.
3. The tracker can keep a lost track alive (PREDICTED) and extrapolate it away
   from the remembered column: a tracked ball that matches a proven overlay
   marks its track id, and that track is dropped while it is only predicted.

Only "ball" detections are ever removed; nothing else is touched.  No keys,
no input, no side effects.  The numbers are derived from the recording above.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Optional

BALL = "ball"
REF1 = "ref1"


@dataclass(frozen=True)
class ScreenFixedBallLimits:
    #: "the same screen column" within this horizontal distance (px).
    #: Measured: the overlay's column spread is ~+-1-2 px; detection jitter ~0.5 px.
    pos_tol_px: float = 3.0
    #: relative size tolerance for "the same object"
    size_tol_frac: float = 0.15
    #: detections in one column needed for the overlay proof ...
    #: Measured on the recording: 20 -> ~100 real-ball detections falsely
    #: rejected, 25 -> 12, 30 -> 0, 40 -> 0 with the same overlay rejection
    #: (2,312).  40 keeps a 1.6x margin; the overlay's runs are 249-377.
    min_frames: int = 40
    #: ... while ref1 (world-fixed) moved at least this much on screen (px).
    #: Measured: real ball <= 56 px within such a run; the overlay 172-686 px.
    min_pan_px: float = 80.0
    #: a column followed this long without a matching detection is forgotten (s)
    max_gap_s: float = 1.0
    #: at most this many columns are followed at once
    max_anchors: int = 8
    #: detections in one column after which an unproven candidate is STATIC
    #: (ambiguous: never a calibration sample).  Kept <= any approvable K, so a
    #: static object alone can never fill a calibration window.
    static_frames: int = 5


@dataclass
class _Anchor:
    cx: float
    cy: float
    size: float
    first_t: float
    last_t: float
    frames: int = 1
    ref1_min: Optional[float] = None
    ref1_max: Optional[float] = None
    y_min: float = 0.0
    y_max: float = 0.0

    def matches(self, cx: float, size: float, lim: ScreenFixedBallLimits) -> bool:
        return abs(cx - self.cx) <= lim.pos_tol_px and abs(size - self.size) <= lim.size_tol_frac * self.size

    def add(self, cy: float, ref1_x: Optional[float]) -> None:
        self.y_min, self.y_max = min(self.y_min, cy), max(self.y_max, cy)
        if ref1_x is not None:
            self.ref1_min = ref1_x if self.ref1_min is None else min(self.ref1_min, ref1_x)
            self.ref1_max = ref1_x if self.ref1_max is None else max(self.ref1_max, ref1_x)

    @property
    def pan_px(self) -> float:
        return 0.0 if self.ref1_min is None else float(self.ref1_max - self.ref1_min)


def _centre_size(box: Any) -> tuple[float, float, float]:
    x1, y1, x2, y2 = (float(v) for v in box)
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, 0.5 * ((x2 - x1) + (y2 - y1))


@dataclass
class ScreenFixedBallFilter:
    limits: ScreenFixedBallLimits = field(default_factory=ScreenFixedBallLimits)
    viewport: Optional[tuple[int, int]] = None
    #: proven overlays: (column x, y at proof, size); matched on x and size
    fixed: list[tuple[float, float, float]] = field(default_factory=list)
    anchors: list[_Anchor] = field(default_factory=list)
    rejected_total: int = 0
    rejected_frames: int = 0
    static_total: int = 0
    learned_total: int = 0
    resets: int = 0
    suppressed_tracked: int = 0
    last_status: list[str] = field(default_factory=list)  # per ball box of the last classify()
    last_filter_status: dict = field(default_factory=dict)  # {raw ball box: kept|static|overlay} (filter_vision)
    _static_now: list[tuple[float, float]] = field(default_factory=list)
    _false_tracks: set = field(default_factory=set)

    def reset(self) -> None:
        self.fixed.clear()
        self.anchors.clear()
        self._static_now.clear()
        self._false_tracks.clear()
        self.resets += 1

    def matches_fixed(self, box: Any) -> bool:
        """True if ``box`` is in a proven overlay's column with its size (any y)."""
        if box is None or not self.fixed:
            return False
        cx, _cy, size = _centre_size(box)
        lim = self.limits
        return any(abs(cx - fx) <= lim.pos_tol_px and abs(size - fs) <= lim.size_tol_frac * fs
                   for fx, _fy, fs in self.fixed)

    def classify(self, *, t: float, viewport: tuple[int, int], ball_boxes: list, ref1_boxes: list) -> list[bool]:
        """One flag per ball box: True = keep (genuine or ambiguous), False =
        reject (proven overlay).  ``last_status`` says which."""
        viewport = (int(viewport[0]), int(viewport[1]))
        if self.viewport is not None and viewport != self.viewport:
            self.reset()
        self.viewport = viewport
        lim = self.limits
        ref1_x = _centre_size(ref1_boxes[0])[0] if len(ref1_boxes) == 1 else None  # identified ref1 only
        self.anchors = [a for a in self.anchors if t - a.last_t <= lim.max_gap_s]
        keep: list[bool] = []
        status: list[str] = []
        self._static_now = []
        for box in ball_boxes:
            cx, cy, size = _centre_size(box)
            if self.matches_fixed(box):
                keep.append(False)
                status.append("overlay")
                continue
            anchor = next((a for a in self.anchors if a.matches(cx, size, lim)), None)
            if anchor is None:
                anchor = _Anchor(cx, cy, size, t, t, y_min=cy, y_max=cy)
                anchor.add(cy, ref1_x)
                self.anchors.append(anchor)
                if len(self.anchors) > lim.max_anchors:
                    self.anchors.sort(key=lambda a: a.last_t)
                    self.anchors.pop(0)
                keep.append(True)
                status.append("kept")
                continue
            anchor.frames += 1
            anchor.last_t = t
            anchor.add(cy, ref1_x)
            if anchor.frames >= lim.min_frames and anchor.pan_px >= lim.min_pan_px:
                # proven: the camera panned while this stayed in one screen column
                self.fixed.append((anchor.cx, anchor.cy, anchor.size))
                self.anchors.remove(anchor)
                self.learned_total += 1
                keep.append(False)
                status.append("overlay")
                continue
            keep.append(True)
            if anchor.frames >= lim.static_frames:
                self._static_now.append((cx, size))
                self.static_total += 1
                status.append("static")
            else:
                status.append("kept")
        rejected = keep.count(False)
        self.rejected_total += rejected
        self.rejected_frames += rejected > 0
        self.last_status = status
        return keep

    def sample_usable(self, ball: Any) -> tuple[bool, str]:
        """May this (tracked) ball define a calibration scale in THIS frame?
        Only a measured, non-overlay, non-static ball may."""
        if ball is None or getattr(ball, "bbox", None) is None:
            return False, "no_ball"
        status = getattr(ball, "status", "measured")
        if str(getattr(status, "value", status)) != "measured":
            return False, "not_measured"
        if self.matches_fixed(ball.bbox):
            return False, "overlay"
        cx, _cy, size = _centre_size(ball.bbox)
        lim = self.limits
        if any(abs(cx - sx) <= lim.pos_tol_px and abs(size - ss) <= lim.size_tol_frac * ss
               for sx, ss in self._static_now):
            return False, "static_ambiguous"
        return True, "usable"

    def filter_tracking(self, tracking: Any) -> Any:
        """Drop a tracked ball that IS a proven overlay, and keep dropping that
        track while the tracker only predicts it (extrapolation can move it
        out of the remembered column)."""
        ball = getattr(tracking, "ball", None)
        if ball is None:
            return tracking
        tid = getattr(ball, "track_id", None)
        status = getattr(ball, "status", None)
        predicted = str(getattr(status, "value", status)) == "predicted"
        false = self.matches_fixed(getattr(ball, "bbox", None))
        if false and tid is not None:
            self._false_tracks.add(tid)
        if not false and tid in self._false_tracks:
            if predicted:
                false = True
            else:
                self._false_tracks.discard(tid)  # re-measured elsewhere: a real detection
        if not false:
            return tracking
        self.suppressed_tracked += 1
        if dataclasses.is_dataclass(tracking):
            return dataclasses.replace(tracking, ball=None)
        clone = type("FilteredTracking", (), {})()
        clone.__dict__.update(getattr(tracking, "__dict__", {}))
        clone.ball = None
        return clone

    def filter_vision(self, vision: Any) -> Any:
        """``vision`` with the overlay ball detections removed (a copy; the
        original is not changed).  Non-ball objects are untouched."""
        objects = list(getattr(vision, "objects", ()) or ())
        balls = [o for o in objects if getattr(o, "class_name", "") == BALL]
        if not balls and not self.anchors and not self.fixed:
            self.last_status = []
            self._static_now = []
            self.last_filter_status = {}
            return vision
        refs = [o.bbox for o in objects if getattr(o, "class_name", "") == REF1]
        keep = self.classify(t=float(getattr(vision, "timestamp_s", 0.0)),
                             viewport=(getattr(vision, "frame_width", 0), getattr(vision, "frame_height", 0)),
                             ball_boxes=[o.bbox for o in balls], ref1_boxes=refs)
        self.last_filter_status = {tuple(float(v) for v in o.bbox): st for o, st in zip(balls, self.last_status)}
        if all(keep):
            return vision
        drop = {id(o) for o, k in zip(balls, keep) if not k}
        kept = tuple(o for o in objects if id(o) not in drop)
        if dataclasses.is_dataclass(vision):
            return dataclasses.replace(vision, objects=kept)
        clone = type("FilteredVision", (), {})()
        clone.__dict__.update(getattr(vision, "__dict__", {}))
        clone.objects = kept
        return clone

    def summary(self) -> dict[str, Any]:
        return {"rejected_detections": self.rejected_total, "frames_with_rejection": self.rejected_frames,
                "tracked_ball_suppressed": self.suppressed_tracked, "static_ambiguous_detections": self.static_total,
                "screen_fixed_objects_learned": self.learned_total,
                "screen_fixed_objects": [[round(v, 1) for v in f] for f in self.fixed],
                "resets": self.resets, "limits": dataclasses.asdict(self.limits)}
