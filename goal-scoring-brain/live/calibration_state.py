"""GSB S5 - strict, fail-closed live calibration (audit I-06 .. I-10).

``StrictSceneCalibration`` is a *live-only* drop-in for the bridge's
``SceneCalibration`` (same interface: ``update``, ``valid``, ``to_cm``,
``plausible``, ``summary``, ``reset``, ``scale_cm_per_px``, ``origin_x_px``,
``ground_y_px``, ``ref_identity_ok``, ``ref_identity_error``).  The runner
injects it into its ``ObservationBridge`` for runs with calibration limits;
the simulator and every offline path keep ``SceneCalibration`` unchanged.

What was wrong (audit)
----------------------
* I-06 the ref1-only fallback invented a mid-range 5.6 cm/px scale and the
  calibration then reported "valid";
* I-07 ref-span, ref1-only and ball-diameter samples shared one pool, so a
  depth-dependent ball scale could make the calibration valid;
* I-08 ``calibration_ref_timeout_s`` was declared but never enforced;
* I-09 the calibration was updated only after the ready streak, so it was
  starved of frames;
* I-10 a window resize did not reset the calibration.

The rules here
--------------
* Only **genuine** samples - ref1 and ref2 both identified in the same frame,
  one box each - set the scale.  Each is stored with its frame timestamp and
  viewport size.  Ref1-only and ball-diameter numbers are *estimates*: they
  are reported, never used for coordinates, never averaged with genuine
  samples.  No constant scale exists anywhere in this class.
* The calibration is reassessed for **every frame**: ``begin_frame()`` names
  the frame (index, timestamp, viewport), ``update()`` assesses it once, and
  ``valid`` is true only for that frame and only in state VERIFIED.
* VERIFIED needs: approved limits; at least ``min_genuine_samples`` genuine
  samples no older than ``sample_window_s``; their spread (median absolute
  deviation / median) at most ``max_scale_spread_frac``; ref1 identified in
  *this* frame (it gives the origin); a ground line.
* A viewport change resets everything (I-10).  No genuine sample within
  ``ref_timeout_s`` of the first frame is a terminal failure (I-08).

States
------
MISSING    no usable reference: no genuine sample yet, or ref1 (the origin)
           is not identified in this frame
ESTIMATED  no genuine sample in the window, only ref1-only / ball estimates
MEASURED   genuine samples present, but not (yet) enough / not approved
STALE      genuine samples existed, but all are older than the window
INVALID    ambiguous markers, implausible span, scale spread too wide, bad
           frame timestamp, update without ``begin_frame``, or the terminal
           reference timeout (``failed``)
VERIFIED   the only state in which ``valid`` is true

The numeric limits ``min_genuine_samples``, ``sample_window_s`` and
``max_scale_spread_frac`` have **no default**: the audit only gave examples,
never approved values.  Without them VERIFIED is unreachable (fail closed).
The scale band, minimum span, pool size and ground window are the values the
existing ``SceneCalibration`` already defines.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any, Optional

from live.bridge import SceneCalibration

Box = tuple[float, float, float, float]


class CalState:
    MISSING = "MISSING"
    ESTIMATED = "ESTIMATED"
    MEASURED = "MEASURED"
    STALE = "STALE"
    INVALID = "INVALID"
    VERIFIED = "VERIFIED"


#: values taken unchanged from the existing SceneCalibration
REF_SPAN_CM = SceneCalibration.REF_SPAN_CM
BALL_DIAMETER_CM = SceneCalibration.BALL_DIAMETER_CM
MIN_SCALE_CM_PER_PX = SceneCalibration.MIN_SCALE_CM_PER_PX
MAX_SCALE_CM_PER_PX = SceneCalibration.MAX_SCALE_CM_PER_PX
MIN_REF_SPAN_PX = 20.0  # SceneCalibration.update: ``if span_px > 20.0``
MIN_BALL_DIAMETER_PX = 8.0  # SceneCalibration.update: ``if diameter_px > 8.0``
POOL_SIZE = 30  # SceneCalibration keeps at most 30 scale samples
GROUND_WINDOW = SceneCalibration.GROUND_WINDOW


@dataclass(frozen=True)
class CalibrationLimits:
    """Strict calibration settings.  ``None`` = not approved."""

    min_genuine_samples: Optional[int] = None
    sample_window_s: Optional[float] = None
    max_scale_spread_frac: Optional[float] = None
    #: from ``LiveMatchConfig.calibration_ref_timeout_s`` (existing setting)
    ref_timeout_s: Optional[float] = None

    def problems(self) -> list[str]:
        out: list[str] = []
        k = self.min_genuine_samples
        if k is None:
            out.append("min_genuine_samples:not_approved")
        elif isinstance(k, bool) or not isinstance(k, int) or k < 1 or k > POOL_SIZE:
            out.append(f"min_genuine_samples:must_be_an_integer_in_1..{POOL_SIZE}")
        for name in ("sample_window_s", "max_scale_spread_frac", "ref_timeout_s"):
            v = getattr(self, name)
            if v is None:
                out.append(f"{name}:not_approved")
            elif isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                out.append(f"{name}:must_be_positive")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"min_genuine_samples": self.min_genuine_samples, "sample_window_s": self.sample_window_s,
                "max_scale_spread_frac": self.max_scale_spread_frac, "ref_timeout_s": self.ref_timeout_s}


@dataclass(frozen=True)
class Assessment:
    """The calibration verdict for exactly one frame."""

    frame_index: Optional[int]
    timestamp_s: Optional[float]
    state: str
    reason: str
    scale_cm_per_px: float = 0.0
    origin_x_px: float = 0.0

    @property
    def valid(self) -> bool:
        return self.state == CalState.VERIFIED


def _centre(box: Box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


class StrictSceneCalibration:
    """Fail-closed live calibration (see the module docstring)."""

    MAX_BALL_HEIGHT_CM = SceneCalibration.MAX_BALL_HEIGHT_CM
    MAX_FIELD_X_CM = SceneCalibration.MAX_FIELD_X_CM

    def __init__(self, limits: Optional[CalibrationLimits]) -> None:
        self.limits = limits
        self.failed = False
        self.failure_reason = ""
        self._first_ts: Optional[float] = None
        self._ever_genuine = False
        self._clear()

    # -- state ------------------------------------------------------------
    def _clear(self) -> None:
        self._genuine: list[tuple[float, float]] = []  # (timestamp_s, scale)
        self._had_genuine_since_reset = False
        self._ground_samples: list[float] = []
        self._viewport: Optional[tuple[int, int]] = None
        self._frame: Optional[tuple[int, float]] = None
        self._last_ts: Optional[float] = None
        self._assessed_frame: Optional[int] = None
        self._estimates: dict[str, float] = {}
        self.assessment = Assessment(None, None, CalState.MISSING, "no_frame_yet")
        self.scale_cm_per_px = 0.0
        self.origin_x_px = 0.0
        self.ground_y_px = 0.0
        self.ref_span_px = 0.0
        self.ref_identity_ok = False
        self.ref_identity_error = "no calibration frame has been seen yet"
        self.reset_this_frame = False
        self.resets = getattr(self, "resets", 0)

    def reset(self) -> None:
        """Forget all samples (a terminal failure is kept)."""
        self.resets = getattr(self, "resets", 0) + 1
        self._clear()

    @property
    def state(self) -> str:
        return self.assessment.state

    # -- per frame ----------------------------------------------------------
    def begin_frame(self, *, frame_index: int, timestamp_s: float, viewport: tuple[int, int]) -> None:
        """Name the frame the next ``update`` assesses.  A viewport change
        resets the calibration (I-10)."""
        viewport = (int(viewport[0]), int(viewport[1]))
        self.reset_this_frame = False
        if self._viewport is not None and viewport != self._viewport:
            self.reset()
            self.reset_this_frame = True
        self._viewport = viewport
        self._frame = (int(frame_index), float(timestamp_s))

    def _valid_for(self, frame_index: int) -> bool:
        a = self.assessment
        i = int(frame_index)
        return (a.valid and a.frame_index == i and self._assessed_frame == i
                and self._frame is not None and self._frame[0] == i)

    def valid_for(self, frame_index: int) -> bool:
        """True only if ``frame_index`` is the current frame and it was
        assessed VERIFIED.  A verdict never outlives its frame."""
        return self._valid_for(frame_index)

    @property
    def valid(self) -> bool:
        """True only for the frame named by the last ``begin_frame``."""
        return self._frame is not None and self._valid_for(self._frame[0])

    def update(self, *, ball_bbox: Optional[Box], car_bbox: Optional[Box], ref1_box: Optional[Box] = None,
               ref2_box: Optional[Box] = None, ref_boxes: Any = (), goal_boxes: Any = ()) -> None:
        """Assess the frame named by ``begin_frame`` (once; later calls for the
        same frame - the bridge's own call inside ``build`` - are ignored)."""
        if self._frame is None:
            self._set(None, None, CalState.INVALID, "update_without_begin_frame")
            return
        index, ts = self._frame
        if self._assessed_frame == index:
            return
        self._assessed_frame = index
        self._assess(index, ts, ball_bbox, car_bbox, ref1_box, ref2_box, list(ref_boxes or ()))

    def _set(self, index: Optional[int], ts: Optional[float], state: str, reason: str) -> None:
        verified = state == CalState.VERIFIED
        self.assessment = Assessment(index, ts, state, reason,
                                     self.scale_cm_per_px if verified else 0.0,
                                     self.origin_x_px if verified else 0.0)

    def _assess(self, index: int, ts: float, ball_bbox: Optional[Box], car_bbox: Optional[Box],
                ref1_box: Optional[Box], ref2_box: Optional[Box], ref_boxes: list) -> None:
        self.scale_cm_per_px = 0.0  # set again only when VERIFIED
        self._estimates = {}
        if self.failed:
            self._set(index, ts, CalState.INVALID, self.failure_reason)
            return
        if not math.isfinite(ts) or (self._last_ts is not None and ts <= self._last_ts):
            self._set(index, ts, CalState.INVALID, "frame_timestamp_not_increasing")
            return
        self._last_ts = ts
        if self._first_ts is None:
            self._first_ts = ts

        # -- the ground line (vertical origin), as SceneCalibration does --
        if car_bbox is not None:
            self._ground_samples.append(float(car_bbox[3]))
            if len(self._ground_samples) > GROUND_WINDOW:
                self._ground_samples.pop(0)
            self.ground_y_px = SceneCalibration._mode(self._ground_samples)

        # -- marker identity ------------------------------------------------
        identified = (ref1_box is not None) + (ref2_box is not None)
        ambiguous = len(ref_boxes) > identified
        self.ref_identity_ok = ref1_box is not None and not ambiguous
        self.ref_identity_error = "" if self.ref_identity_ok else (
            f"markers ambiguous ({len(ref_boxes)} boxes for {identified} identities)" if ambiguous
            else "ref1 (the origin) is not identified in this frame")

        # -- genuine sample: ref1 and ref2 in this frame ----------------------
        span_problem = ""
        if ref1_box is not None and ref2_box is not None and not ambiguous:
            (x1, y1), (x2, y2) = _centre(ref1_box), _centre(ref2_box)
            span_px = math.hypot(x2 - x1, y2 - y1)
            scale = REF_SPAN_CM / span_px if span_px > MIN_REF_SPAN_PX else float("inf")
            if span_px > MIN_REF_SPAN_PX and MIN_SCALE_CM_PER_PX <= scale <= MAX_SCALE_CM_PER_PX:
                self._genuine.append((ts, scale))
                if len(self._genuine) > POOL_SIZE:
                    self._genuine.pop(0)
                self._had_genuine_since_reset = True
                self._ever_genuine = True
                self.ref_span_px = span_px
            else:
                span_problem = "ref_span_implausible"

        # -- estimates: diagnostics only, never coordinates -------------------
        if ball_bbox is not None:
            diameter = 0.5 * ((ball_bbox[2] - ball_bbox[0]) + (ball_bbox[3] - ball_bbox[1]))
            if diameter > MIN_BALL_DIAMETER_PX:
                self._estimates["ball_diameter_cm_per_px"] = BALL_DIAMETER_CM / diameter
        if ref1_box is not None and ref2_box is None and self._genuine:
            self._estimates["ref1_only_with_last_span"] = self._genuine[-1][1]

        # -- I-08: no genuine reference within the timeout --------------------
        limits = self.limits
        timeout = None if limits is None else limits.ref_timeout_s
        if not self._ever_genuine and timeout is not None and ts - self._first_ts > float(timeout):
            self.failed = True
            self.failure_reason = "no_genuine_reference_within_timeout"
            self._set(index, ts, CalState.INVALID, self.failure_reason)
            return

        if ambiguous:
            self._set(index, ts, CalState.INVALID, "markers_ambiguous")
            return
        if span_problem:
            self._set(index, ts, CalState.INVALID, span_problem)
            return

        # -- freshness ------------------------------------------------------
        window = None if limits is None else limits.sample_window_s
        if window is not None:
            self._genuine = [(t, s) for t, s in self._genuine if ts - t <= float(window)]
        if not self._genuine:
            if self._had_genuine_since_reset and window is not None:
                self._set(index, ts, CalState.STALE, "genuine_samples_older_than_window")
            elif self._estimates:
                self._set(index, ts, CalState.ESTIMATED, "only_estimates:" + ",".join(sorted(self._estimates)))
            else:
                self._set(index, ts, CalState.MISSING, "no_genuine_reference")
            return
        if ref1_box is None:
            self._set(index, ts, CalState.MISSING, "origin_ref1_missing_this_frame")
            return
        if limits is None or limits.problems():
            self._set(index, ts, CalState.MEASURED, "calibration_limits_not_approved")
            return
        if len(self._genuine) < int(limits.min_genuine_samples):
            self._set(index, ts, CalState.MEASURED,
                      f"genuine_samples_{len(self._genuine)}_of_{limits.min_genuine_samples}")
            return
        scales = [s for _t, s in self._genuine]
        median = statistics.median(scales)
        spread = statistics.median(abs(s - median) for s in scales) / median
        if spread > float(limits.max_scale_spread_frac):
            self._set(index, ts, CalState.INVALID, f"scale_spread_{spread:.4f}_too_wide")
            return
        if not self._ground_samples:
            self._set(index, ts, CalState.MEASURED, "ground_line_missing")
            return
        self.scale_cm_per_px = median
        self.origin_x_px = _centre(ref1_box)[0]
        self._set(index, ts, CalState.VERIFIED, "genuine_ref_span")

    # -- coordinates (only while VERIFIED for this frame) --------------------
    def to_cm(self, px: float, py: float) -> tuple[float, float]:
        if not self.valid:
            raise RuntimeError(f"calibration is not verified for this frame ({self.state})")
        return ((px - self.origin_x_px) * self.scale_cm_per_px, (self.ground_y_px - py) * self.scale_cm_per_px)

    def plausible(self, ball_cm: Optional[tuple[float, float]]) -> bool:
        if not self.valid:
            return False
        if ball_cm is None:
            return True
        if abs(ball_cm[0]) > self.MAX_FIELD_X_CM:
            return False
        return not (ball_cm[1] < -60.0 or ball_cm[1] > self.MAX_BALL_HEIGHT_CM)

    # -- reporting (numbers only) -------------------------------------------
    @property
    def status(self) -> str:
        return self.state.lower()

    @property
    def source(self) -> str:
        return "ref1->ref2 genuine span (strict)" if self.state == CalState.VERIFIED else "none"

    def summary(self) -> dict[str, Any]:
        a = self.assessment
        scales = [s for _t, s in self._genuine]
        return {
            "strict": True,
            "state": a.state,
            "reason": a.reason,
            "frame_index": a.frame_index,
            "frame_timestamp_s": a.timestamp_s,
            "status": self.status,
            "source": self.source,
            "scale_source": "ref1_ref2_span" if a.valid else "none",
            "scale_cm_per_px": round(a.scale_cm_per_px, 5),
            "origin_x_px": round(a.origin_x_px, 1),
            "ground_y_px": round(self.ground_y_px, 1),
            "genuine_samples_in_window": len(scales),
            "genuine_scale_median": round(statistics.median(scales), 5) if scales else None,
            "estimates_not_used": {k: round(v, 5) for k, v in self._estimates.items()},
            "viewport": list(self._viewport) if self._viewport else None,
            "resets": self.resets,
            "failed": self.failed,
            "ref_identity_ok": self.ref_identity_ok,
            "ref_identity_error": self.ref_identity_error,
            "limits": None if self.limits is None else self.limits.to_dict(),
        }
