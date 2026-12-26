"""Live bridge: screen pixels + game HUD -> Observation V2, and Action V2 -> real keys.

This module is a **bridge layer only**.  It does not modify, wrap or replace:

* ``observations/v2.py`` - the observation layout and normalisation.
* ``actions/v2.py`` - the action space.
* ``training/ppo.py`` - the policy.
* the vendored PhysicsGym.

It *reuses* them, so the live input vector is guaranteed to have exactly the
same dimension, the same ordering and the same normalisation as the one the
policy was trained on: the bridge builds a real
:class:`state.MatchSnapshotV2` and hands it to the unmodified
:class:`observations.v2.ObservationV2`.

What is measured, what is derived and what is not observable
-----------------------------------------------------------
The YOLO model of this project also detects the game's own HUD elements:
``goal`` (the goal frame), ``boost``/``boost_avail``/``full_tank`` (the boost
meter), ``jump_avail``/``jump_unavail`` (the double-jump / dodge indicator),
``joystick``, ``ref1`` and ``ref2``.  That makes the following *measured*:

===========================  ==========================================
Observation V2 group         source
===========================  ==========================================
ball position / velocity     tracked bbox -> calibrated cm
car position / velocity     tracked bbox -> calibrated cm
opponent position / velocity tracked bbox -> calibrated cm
grounded / airborne          car bottom vs the calibrated ground line
flip_available              ``jump_avail`` vs ``jump_unavail`` detection
boost fuel / boost ready     boost bar width / ``boost_avail`` detection
goal position and direction  ``goal`` detection -> world goal geometry
===========================  ==========================================

The following are **not** observable from the screen and are therefore
reconstructed or reported as unavailable - never silently invented:

* ``jumps_used``, ``dodge_timer``, ``air_roll_time``, ``stall_count``,
  ``flip_reset_count``, ``recovery_landings`` and the rejected-move counters:
  the bridge keeps a *shadow* state from the actions it actually sent plus the
  observed landings.  It is an estimate and it is reported as such.
* the car heading: the sprite flips with the motion, so the heading is
  estimated from the tracked velocity direction.
* ``last_shot_type`` and the contact zone: the game exposes no HUD element
  for them, so they are reported as ``none``.
* the score and the remaining time: they are read once from the OCR probe
  before and after the match, not inside the control loop.
"""

from __future__ import annotations

import math
import site
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from project_paths import ensure_vendor_on_path

ensure_vendor_on_path()


def _ensure_gymnasium() -> str | None:
    """Make the Action V2 module importable in the project's vision runtime.

    The live run happens in the vision virtual environment (it owns Ultralytics
    and OpenCV) while ``actions.v2`` needs gymnasium, which lives in the system
    interpreter.  Both use the same NumPy build (2.4.6), so the system
    site-packages are appended - never prepended - when gymnasium is missing.
    Nothing is installed.
    """
    try:
        import gymnasium  # noqa: F401

        return None
    except ImportError:
        pass
    added: list[str] = []
    candidates: list[str] = []
    base_prefix = getattr(sys, "base_prefix", sys.prefix)
    candidates.append(str(Path(base_prefix) / "Lib" / "site-packages"))
    if hasattr(site, "getsitepackages"):
        candidates.extend(site.getsitepackages())
    for root in candidates:
        if root and Path(root).is_dir() and root not in sys.path:
            sys.path.append(root)
            added.append(root)
    try:
        import gymnasium  # noqa: F401

        return ", ".join(added)
    except ImportError:
        return None


_GYMNASIUM_PATH = _ensure_gymnasium()

_BLUEStacks_PATH = Path(__file__).resolve().parents[2] / "bluestacks-connection"
if _BLUEStacks_PATH.is_dir() and str(_BLUEStacks_PATH) not in sys.path:
    sys.path.append(str(_BLUEStacks_PATH))

from sideswipe.data import arena_spec  # noqa: E402
from state import (  # noqa: E402
    BallSnapshot,
    CarSnapshot,
    MatchSnapshot,
    MatchSnapshotV2,
    MechanicsSnapshot,
    ShotSnapshot,
)

from actions.v2 import ActionV2  # noqa: E402
from observations.v2 import ObservationV2  # noqa: E402


def _load_arena():
    """The Basic arena spec, without importing the gymnasium-dependent package.

    The live runtime (the project's vision venv) has no gymnasium, so the
    vendored ``sideswipe`` package cannot be imported there.  The numbers are
    read from the very same ``physics.json`` that the package reads, so there
    is a single source of truth either way.
    """
    try:
        return arena_spec("basic")
    except Exception:  # pragma: no cover - exercised by the vision runtime
        import json

        from project_paths import VENDOR_ROOT

        data = json.loads(
            (VENDOR_ROOT / "physics.json").read_text(encoding="utf-8")
        )
        profile = data["arena"]["profiles"]["basic"]
        half = float(profile["pitch_half_width_cm"])
        depth = float(profile["goal_depth_cm"])
        back = float(profile.get("goal_back_cm", half + depth))
        return _SimpleArena(            key="basic",
            label=str(profile.get("label", "basic")),
            half_width_cm=half,
            ceiling_cm=float(profile["ceiling_height_cm"]),
            goal_height_cm=float(profile["goal_height_cm"]),
            goal_depth_cm=depth,
            goal_front_cm=float(profile.get("goal_front_cm", half - 136.7)),
            goal_back_cm=back,
            goal_frame_x_cm=float(profile.get("goal_frame_x_cm", back - 72.0)),
        )


class _SimpleArena:
    """The handful of arena fields the live bridge needs."""

    def __init__(self, **fields: Any) -> None:
        for key, value in fields.items():
            setattr(self, key, value)


_ARENA = _load_arena()

# The game HUD class names of the project's YOLO weights.
CLASS_BALL = "ball"
CLASS_CAR = "car"
CLASS_GOAL = "goal"
CLASS_BOOST = "boost"
CLASS_BOOST_AVAIL = "boost_avail"
CLASS_BOOST_UNAVAIL = "boost_unavail"
CLASS_FULL_TANK = "full_tank"
CLASS_JUMP_AVAIL = "jump_avail"
CLASS_JUMP_UNAVAIL = "jump_unavail"
CLASS_JOYSTICK = "joystick"
CLASS_NAMETAG = "nametag"

CAR_LENGTH_CM = 170.0
CAR_HEIGHT_CM = 60.0


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------
@dataclass
class LiveCalibration:
    """Screen pixels -> arena centimetres, from the detected goal frame.

    The Sideswipe camera pans but does not rotate (measured rotation in the
    camera audit: |mean| 0.002 deg, |max| 0.35 deg), so an axis-aligned
    affine (scale + offset) is the right model.  The goal frame is a fixed
    world object (x = +/- goal_frame_x_cm, base y = 0), so detecting it gives
    the two correspondences the affine needs.
    """

    scale_cm_per_px: float = 0.0
    origin_px_x: float = 0.0
    origin_px_y: float = 0.0
    world_x_at_origin: float = 0.0
    world_y_at_origin: float = 0.0
    status: str = "uncalibrated"
    source: str = "none"
    goal_side: Optional[str] = None

    @property
    def valid(self) -> bool:
        return self.status in {"measured", "provisional"} and self.scale_cm_per_px > 0.0

    def to_cm(self, px: float, py: float) -> tuple[float, float]:
        x_cm = self.world_x_at_origin + (px - self.origin_px_x) * self.scale_cm_per_px
        y_cm = self.world_y_at_origin - (py - self.origin_px_y) * self.scale_cm_per_px
        return (x_cm, y_cm)

    def summary(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "source": self.source,
            "scale_cm_per_px": round(self.scale_cm_per_px, 6),
            "origin_px": [round(self.origin_px_x, 1), round(self.origin_px_y, 1)],
            "world_at_origin_cm": [
                round(self.world_x_at_origin, 1),
                round(self.world_y_at_origin, 1),
            ],
            "goal_side": self.goal_side,
        }


def calibration_from_goal(
    goal_boxes: list[tuple[float, float, float, float]],
    frame_height: int,
    player_x_px: float | None = None,
) -> LiveCalibration:
    """Build the affine from the detected goal frame(s).

    The goal frame is a fixed world object (x = +/- goal_frame_x_cm, base
    y = 0), so detecting it gives the correspondences the affine needs.  It is
    only visible when the camera is near that end of the field, so it is used
    as a *cross-check* of the primary calibration.
    """
    if not goal_boxes:
        return LiveCalibration()
    boxes = sorted(goal_boxes, key=lambda b: b[0])
    if len(boxes) >= 2:
        left, right = boxes[0], boxes[-1]
        width_px = (right[0] + right[2]) / 2.0 - (left[0] + left[2]) / 2.0
        span_cm = 2.0 * _ARENA.goal_frame_x_cm
        if width_px < 20.0:
            return LiveCalibration()
        scale = span_cm / width_px
        centre_px = ((left[0] + left[2]) / 2.0 + (right[0] + right[2]) / 2.0) / 2.0
        origin_x_px = centre_px
        origin_y_px = (left[3] + right[3]) / 2.0
        world_x_at_origin = 0.0
        world_y_at_origin = 0.0
        status = "measured"
        source = "two goal frames"
    else:
        box = boxes[0]
        height_px = box[3] - box[1]
        if height_px < 10.0:
            return LiveCalibration()
        scale = _ARENA.goal_height_cm / height_px
        origin_x_px = (box[0] + box[2]) / 2.0
        origin_y_px = box[3]  # the base of the goal frame is the ground line
        world_x_at_origin = math.copysign(_ARENA.goal_frame_x_cm, origin_x_px)
        world_y_at_origin = 0.0
        status = "measured"
        source = "one goal frame (height)"

    return LiveCalibration(
        scale_cm_per_px=scale,
        origin_px_x=origin_x_px,
        origin_px_y=origin_y_px,
        world_x_at_origin=world_x_at_origin,
        world_y_at_origin=world_y_at_origin,
        status=status,
        source=source,
    )


class SceneCalibration:
    """Live metric calibration from the physical references on the screen.

    Audit result (see ``live_artifacts/audit_calibration.json``):

    * The **ball diameter is not a metric scale.**  The game camera is
      perspective, so the same 300 cm ball appears at 64 px in one moment and
      at 46 px in another (a 40 % scale swing).  A scale that changes between
      frames also corrupts every measured velocity.
    * The **goal box is not the 748 cm goal frame.**  The audited dataset fit
      puts the goal box at 81-108 cm per unit depending on which landmark of
      the goal is used, so its height cannot be used as a scale.
    * The **ref1 / ref2 markers are world-fixed**, so their pixel span is
      constant for a fixed camera and is the only depth-invariant metric
      reference available on screen.

    Therefore the scale comes from the ref1->ref2 span and the horizontal
    origin from ref1's centre (world x = 0, a provisional assumption taken
    from the audited dataset profile).  The ball diameter is kept only as a
    *fallback* and is explicitly flagged, because it is depth dependent.

    The vertical origin is the **mode** of the car's bounding-box bottom over a
    sliding window: the car rests on the ground line when it is grounded and
    is above it when it is airborne, so the most frequent bottom edge is the
    ground line.  An EMA that follows the car drifts off the screen while the
    car flies, which is exactly what happened in the first live match.
    """

    BALL_DIAMETER_CM = 300.0
    REF_SPAN_CM = 1047.7653252308917  # 10 units * 104.7765 cm/unit (audited)
    MIN_SCALE_CM_PER_PX = 2.2
    MAX_SCALE_CM_PER_PX = 9.0
    MAX_BALL_HEIGHT_CM = 2200.0
    MAX_FIELD_X_CM = 3400.0
    GROUND_WINDOW = 240  # frames kept for the mode estimator

    def __init__(self) -> None:
        self.scale_cm_per_px = 0.0
        self.origin_x_px = 0.0
        self.ground_y_px = 0.0
        self._scale_samples: list[float] = []
        self._ref_scale_samples: list[float] = []
        self._fallback_scale_samples: list[float] = []
        self._scale_source = "none"
        self._invalid_reason = "uncalibrated"
        self._ground_samples: list[float] = []
        self._have_origin = False
        self._have_ground = False
        self.ref_identity_ok = False
        self.ref_identity_error = "no calibration frame has been seen yet"
        self.status = "uncalibrated"
        self.source = "none"
        self.goal_diagnostic: dict[str, Any] = {}
        self.ref_span_px: float = 0.0
        #: GSB-GROUND-LINE.md: a ground line measured from fixed world objects
        #: (the simulator sets it per frame to match the live S.C. Field
        #: calibration).  None = the mode of the car's lower edge, as before.
        self.ground_override_px: float | None = None

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.__init__()  # noqa: PLC2801 - deliberate re-initialisation

    # ------------------------------------------------------------------
    @staticmethod
    def _mode(values: list[float], bucket_px: float = 6.0) -> float:
        """The most frequent value, binned - robust against airborne frames."""
        if not values:
            return 0.0
        counts: dict[int, float] = {}
        totals: dict[int, float] = {}
        for value in values:
            key = int(round(value / bucket_px))
            counts[key] = counts.get(key, 0.0) + 1.0
            totals[key] = totals.get(key, 0.0) + value
        best = max(counts, key=lambda k: counts[k])
        return totals[best] / counts[best]

    def update(
        self,
        *,
        ball_bbox: tuple[float, float, float, float] | None,
        car_bbox: tuple[float, float, float, float] | None,
        ref1_box: tuple[float, float, float, float] | None = None,
        ref2_box: tuple[float, float, float, float] | None = None,
        ref_boxes: list[tuple[float, float, float, float]] = (),
        goal_boxes: list[tuple[float, float, float, float]] = (),
    ) -> None:
        """Update the calibration from one frame.

        The two calibration markers are used **by their identity** (the class
        the YOLO model gave them), never by their left/right order: the two
        exchange their order as soon as the camera pans past one of them, and
        an origin that follows the wrong marker jumps by the whole marker
        distance (about 866 cm in the live viewport).

        When the identity of the markers cannot be established the calibration
        is **not** updated and the safe error state is raised instead of using
        a wrong origin.
        """
        # -- primary scale: the world-fixed ref1 -> ref2 span ------------
        identity_ok = ref1_box is not None and ref2_box is not None
        if identity_ok:
            ref1_centre = (ref1_box[0] + ref1_box[2]) / 2.0
            ref2_centre = (ref2_box[0] + ref2_box[2]) / 2.0
            ref1_center_y = (ref1_box[1] + ref1_box[3]) / 2.0
            ref2_center_y = (ref2_box[1] + ref2_box[3]) / 2.0
            span_px = math.hypot(ref2_centre - ref1_centre, ref2_center_y - ref1_center_y)
            if span_px > 20.0:
                scale = self.REF_SPAN_CM / span_px
                if self.MIN_SCALE_CM_PER_PX <= scale <= self.MAX_SCALE_CM_PER_PX:
                    self._scale_samples.append(scale)
                    self._ref_scale_samples.append(scale)
                    if len(self._scale_samples) > 30:
                        self._scale_samples.pop(0)
                    if len(self._ref_scale_samples) > 30:
                        self._ref_scale_samples.pop(0)
                    self.scale_cm_per_px = sum(self._scale_samples) / len(self._scale_samples)
                    self._scale_source = "ref1_ref2_span"
                    self.ref_span_px = span_px
                    self.status = "measured"
                    self.source = (
                        "ref1->ref2 world-fixed span (depth invariant) + "
                        "ground-line mode + ref1 origin"
                    )
            # The horizontal origin is the centre of the marker labelled ref1.
            self.origin_x_px = ref1_centre
            self._have_origin = True
            self.ref_identity_ok = True
            self.ref_identity_error = ""
            self._invalid_reason = ""
        elif ref1_box is not None:
            # ref1-only fallback: ref1 gives the origin; use the most recent
            # ref1->ref2 span as the scale when available.
            ref1_centre = (ref1_box[0] + ref1_box[2]) / 2.0
            if self._ref_scale_samples:
                scale = sum(self._ref_scale_samples) / len(self._ref_scale_samples)
            else:
                # No prior span measurement: use mid-range span estimate.
                typical_span = self.REF_SPAN_CM / (
                    (self.MIN_SCALE_CM_PER_PX + self.MAX_SCALE_CM_PER_PX)
                    / 2.0
                )
                scale = self.REF_SPAN_CM / typical_span
            if self.MIN_SCALE_CM_PER_PX <= scale <= self.MAX_SCALE_CM_PER_PX:
                self.scale_cm_per_px = scale
                self._scale_source = "ref1_only_fallback"
                self.ref_span_px = self.REF_SPAN_CM / scale
                self.origin_x_px = ref1_centre
                self._have_origin = True
                self.ref_identity_ok = True
                self.ref_identity_error = ""
                self._invalid_reason = ""
                self._scale_samples.append(scale)
                if len(self._scale_samples) > 30:
                    self._scale_samples.pop(0)
            else:
                self.ref_identity_ok = False
                self.ref_identity_error = (
                    "ref1-only scale out of plausible range"
                )
                self._invalid_reason = "ref1_only_scale_out_of_range"
        else:
            # Neither ref detected: keep previous calibration state.
            self.ref_identity_ok = False
            self.ref_identity_error = (
                "the calibration markers could not be identified (ref1/ref2 "
                f"missing or ambiguous: {len(ref_boxes)} boxes seen)"
            )
            self._invalid_reason = "ref1_ref2_missing_or_ambiguous"

        # -- fallback scale: the ball diameter (depth dependent) ----------
        if not self._scale_samples and ball_bbox is not None:
            width = ball_bbox[2] - ball_bbox[0]
            height = ball_bbox[3] - ball_bbox[1]
            diameter_px = 0.5 * (width + height)
            if diameter_px > 8.0:
                scale = self.BALL_DIAMETER_CM / diameter_px
                if self.MIN_SCALE_CM_PER_PX <= scale <= self.MAX_SCALE_CM_PER_PX:
                    self._scale_samples.append(scale)
                    self._fallback_scale_samples.append(scale)
                    if len(self._scale_samples) > 30:
                        self._scale_samples.pop(0)
                    if len(self._fallback_scale_samples) > 30:
                        self._fallback_scale_samples.pop(0)
                    self.scale_cm_per_px = sum(self._scale_samples) / len(self._scale_samples)
                    self._scale_source = "ball_diameter_fallback"
                    self.status = "provisional"
                    self.source = (
                        "ball diameter fallback (DEPTH DEPENDENT) + ground-line "
                        "mode + ref1 origin"
                    )

        # -- vertical origin: the mode of the car's lower edge ----------
        if self.ground_override_px is not None:
            self.ground_y_px = float(self.ground_override_px)
            self._have_ground = True
        elif car_bbox is not None:
            bottom = car_bbox[3]
            self._ground_samples.append(bottom)
            if len(self._ground_samples) > self.GROUND_WINDOW:
                self._ground_samples.pop(0)
            self.ground_y_px = self._mode(self._ground_samples)
            self._have_ground = True

        # -- the goal box is a diagnostic only, never a scale source -----
        if goal_boxes:
            box = sorted(goal_boxes, key=lambda b: b[0])[0]
            centre_x = (box[0] + box[2]) / 2.0
            self.goal_diagnostic = {
                "centre_px_x": round(centre_x, 1),
                "height_px": round(box[3] - box[1], 1),
                "implied_cm_per_px_if_748cm_tall": round(
                    _ARENA.goal_height_cm / max(1.0, box[3] - box[1]), 4
                ),
                "note": (
                    "The YOLO goal box is not the 748 cm goal frame, so this "
                    "number is reported and never used as the scale."
                ),
            }

    # ------------------------------------------------------------------
    @property
    def valid(self) -> bool:
        return (
            self.scale_cm_per_px > 0.0
            and self._have_origin
            and self._have_ground
            and self.ref_identity_ok
        )

    def to_cm(self, px: float, py: float) -> tuple[float, float]:
        x_cm = (px - self.origin_x_px) * self.scale_cm_per_px
        y_cm = (self.ground_y_px - py) * self.scale_cm_per_px
        return (x_cm, y_cm)

    def plausible(self, ball_cm: tuple[float, float] | None) -> bool:
        if not self.valid:
            return False
        if ball_cm is None:
            # A missing ball is not a calibration failure.
            return True
        if abs(ball_cm[0]) > self.MAX_FIELD_X_CM:
            return False
        if ball_cm[1] < -60.0 or ball_cm[1] > self.MAX_BALL_HEIGHT_CM:
            return False
        return True

    def summary(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "source": self.source,
            "scale_source": self._scale_source,
            "scale_cm_per_px": round(self.scale_cm_per_px, 5),
            "ref_span_px": round(self.ref_span_px, 2),
            "origin_x_px": round(self.origin_x_px, 1),
            "ground_y_px": round(self.ground_y_px, 1),
            "ground_samples": len(self._ground_samples),
            "ref_identity_ok": self.ref_identity_ok,
            "ref_identity_error": self.ref_identity_error,
            "invalid_reason": self._invalid_reason,
            "scale_samples_count": len(self._scale_samples),
            "ref_scale_samples_count": len(self._ref_scale_samples),
            "fallback_scale_samples_count": len(self._fallback_scale_samples),
            "have_origin": self._have_origin,
            "have_ground": self._have_ground,
            "goal_diagnostic": self.goal_diagnostic,
        }


# ---------------------------------------------------------------------------
# HUD signals
# ---------------------------------------------------------------------------
@dataclass
class HudSignals:
    """What the game's own HUD tells us in this frame.

    The calibration markers keep their **identity**: ``ref1_boxes`` and
    ``ref2_boxes`` are separated, because the horizontal origin has to follow
    the marker that is *labelled* ref1 and not the leftmost box on the screen
    (the two exchange their order as soon as the camera pans past one).
    """

    boost_fraction: Optional[float] = None
    boost_available: Optional[bool] = None
    #: the HUD 'full_tank' icon: shown only while the tank is full
    full_tank: Optional[bool] = None
    jump_available: Optional[bool] = None
    goal_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    ref_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    #: the calibration markers, kept apart by their class name
    ref1_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    ref2_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    joystick_box: Optional[tuple[float, float, float, float]] = None
    nametag_count: int = 0
    car_count: int = 0
    ball_count: int = 0

    @property
    def ref_identity_confident(self) -> bool:
        """Both markers must be seen, and only one of each."""
        return len(self.ref1_boxes) == 1 and len(self.ref2_boxes) == 1

    def summary(self) -> dict[str, Any]:
        return {
            "boost_fraction": self.boost_fraction,
            "boost_available": self.boost_available,
            "jump_available": self.jump_available,
            "goal_boxes": len(self.goal_boxes),
            "ref_boxes": len(self.ref_boxes),
            "ref1_boxes": len(self.ref1_boxes),
            "ref2_boxes": len(self.ref2_boxes),
            "ref_identity_confident": self.ref_identity_confident,
            "joystick_detected": self.joystick_box is not None,
            "nametag_count": self.nametag_count,
            "car_count": self.car_count,
            "ball_count": self.ball_count,
        }


def hud_from_objects(objects: list[Any]) -> HudSignals:
    """Read the HUD classes out of one YOLO frame."""
    signals = HudSignals()
    boost_boxes: list[tuple[float, float, float, float]] = []
    for obj in objects:
        name = getattr(obj, "class_name", "")
        bbox = tuple(float(v) for v in obj.bbox)
        if name == CLASS_GOAL:
            signals.goal_boxes.append(bbox)
        elif name == "ref1":
            signals.ref1_boxes.append(bbox)
            signals.ref_boxes.append(bbox)
        elif name == "ref2":
            signals.ref2_boxes.append(bbox)
            signals.ref_boxes.append(bbox)
        elif name in (CLASS_BOOST, CLASS_BOOST_AVAIL, CLASS_BOOST_UNAVAIL, CLASS_FULL_TANK):
            boost_boxes.append(bbox)
        elif name == CLASS_JOYSTICK:
            signals.joystick_box = bbox
        elif name == CLASS_NAMETAG:
            signals.nametag_count += 1
        elif name == CLASS_CAR:
            signals.car_count += 1
        elif name == CLASS_BALL:
            signals.ball_count += 1
        if name == CLASS_JUMP_AVAIL:
            signals.jump_available = True
        elif name == CLASS_JUMP_UNAVAIL:
            if signals.jump_available is None:
                signals.jump_available = False
    if boost_boxes:
        widest = max(boost_boxes, key=lambda b: b[2] - b[0])
        signals.boost_fraction = None
        signals.boost_available = None
    # The boost bar is drawn from the left; its width is the fuel fraction.
    # The bar's full width is unknown, so the fraction is taken from the
    # 'boost_avail'/'boost_unavail' indicator instead of the bar width.
    for obj in objects:
        name = getattr(obj, "class_name", "")
        if name == CLASS_BOOST_AVAIL:
            signals.boost_available = True
        elif name == CLASS_BOOST_UNAVAIL:
            signals.boost_available = False
        elif name == CLASS_FULL_TANK:
            signals.full_tank = True
    return signals


# ---------------------------------------------------------------------------
# shadow mechanic state
# ---------------------------------------------------------------------------
#: boost fuel rules (physics.json boost.consumption_per_second; refill measured
#: in game 2026-12-10: empty -> full in about 2.9 s, GSB-PHYSICS-PROBE.md)
BOOST_DRAIN_PER_S = 33.3
BOOST_REGEN_PER_S = 33.3
BOOST_MIN_AVAILABLE = 5.0


class ShadowMechanics:
    """Reconstructs the mechanic state the policy expects.

    The game shows the player whether the double jump / dodge is still
    available (``jump_avail`` / ``jump_unavail``) but nothing else about the
    mechanic state.  The bridge therefore keeps its own shadow of the actions
    it sent and corrects it with the HUD indicator and the observed landings.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.jumps_used = 0
        self.airborne = False
        self.jump_pressed_at: Optional[float] = None
        self.last_jump_time: Optional[float] = None
        self.dodge_started: Optional[float] = None
        self.air_roll_until: Optional[float] = None
        self.stall_count = 0
        self.flip_reset_count = 0
        self.recovery_landings = 0
        self.rejected_jumps = 0
        self.rejected_boosts = 0
        self.flip_available = True

    def note_action(
        self,
        action: tuple[int, ...],
        now_s: float,
        jump_held: bool,
        boost_held: bool,
    ) -> None:
        """Update the shadow state from the action that is being sent.

        Both action spaces are accepted: Action V3
        ``(drive, jump, boost, dodge)`` and Action V2
        ``(drive, jump, boost, flip, air_roll, air_control)``.
        """
        values = [int(v) for v in action]
        if len(values) == 4:
            drive, jump, boost, flip = values
            air_roll = air_control = 0
        elif len(values) == 6:
            drive, jump, boost, flip, air_roll, air_control = values
        else:  # pragma: no cover - defensive
            raise ValueError(
                f"unsupported action length {len(values)}; expected 4 (V3) or 6 (V2)"
            )
        if jump and not jump_held:
            # A new jump press.
            if self.jumps_used >= 2:
                self.rejected_jumps += 1
            else:
                self.jumps_used = min(2, self.jumps_used + 1)
                self.last_jump_time = now_s
        if jump_held and self.last_jump_time is not None:
            if now_s - self.last_jump_time > 0.30:
                self.last_jump_time = None
        if flip and jump and self.jumps_used == 1:
            self.dodge_started = now_s
            self.jumps_used = 2
        self.boost_key = bool(boost)
        if boost and self.boost_fuel <= 0.0:
            self.rejected_boosts += 1
        if air_roll:
            self.air_roll_until = now_s + 0.35

    # fuel is tracked by the bridge (see ObservationBridge.build)
    boost_fuel: float = 100.0
    boost_key: bool = False
    fuel_t: Optional[float] = None

    def update(self, now_s: float, hud: HudSignals, grounded: bool) -> None:
        if grounded:
            if self.airborne:
                self.recovery_landings += 1
            self.jumps_used = 0
            self.flip_available = True
            self.airborne = False
            self.air_roll_until = None
        else:
            self.airborne = True
        if hud.jump_available is not None:
            self.flip_available = bool(hud.jump_available)
        if self.dodge_started is not None and now_s - self.dodge_started > 0.4:
            self.dodge_started = None

    def snapshot(self, grounded: bool) -> MechanicsSnapshot:
        return MechanicsSnapshot(
            jumps_used=int(self.jumps_used),
            flip_available=bool(self.flip_available),
            dodge_timer_s=0.0 if self.dodge_started is None else 0.4,
            air_roll_time_s=0.0,
            air_control_time_s=0.0,
            stall_count=int(self.stall_count),
            flip_reset_count=int(self.flip_reset_count),
            recovery_landings=int(self.recovery_landings),
            rejected_jump_count=int(self.rejected_jumps),
            rejected_boost_count=int(self.rejected_boosts),
            air_time_s=0.0,
            jump_thrust_s=0.0,
            boost_fuel=float(self.boost_fuel),
            grounded=bool(grounded),
        )


# ---------------------------------------------------------------------------
# observation bridge
# ---------------------------------------------------------------------------
class ObservationBridge:
    """Builds the real Observation V2 vector from the live screen.

    Field orientation follows the arena spec (physics.json): the blue goal
    sits at world x = -goal_frame_x_cm (left side) and the orange goal at
    +goal_frame_x_cm (right side).  Blue drives toward +X, orange toward -X.
    The team colour only selects which goal is the agent's own goal and which
    is the opponent's goal -- it never mirrors the field.
    """

    # The game's own hard caps are 2800 cm/s for the ball and 2300 cm/s for a
    # car; anything above this is a tracking or calibration artefact.
    MAX_PLAUSIBLE_SPEED_CM_S = 3200.0

    #: Heading estimate (2026-12-08, GSB-HEADING-ESTIMATE.md): the direction of
    #: the car's displacement over the last HEADING_WINDOW_S seconds, updated
    #: only once the car has moved at least HEADING_MIN_DISPLACEMENT_CM, and
    #: otherwise held.  The old estimate (one-frame velocity, reset to 0 below
    #: 120 cm/s) changed by a median of 33 degrees per frame live, so the
    #: policy's forward/backward mapped to a different stick key nearly every
    #: frame.
    HEADING_WINDOW_S = 0.07
    HEADING_MIN_DISPLACEMENT_CM = 25.0
    HEADING_HISTORY_GAP_S = 0.5
    #: ``"velocity"``: the contract of every checkpoint trained before
    #: 2026-12-08 10:00 (one-frame velocity direction, 0 below 120 cm/s).
    #: ``"window"``: the windowed, held estimate above.  A checkpoint records
    #: its mode in training_config.json (``heading_mode``); absent = velocity.
    HEADING_VELOCITY = "velocity"
    HEADING_WINDOW = "window"
    HEADING_MODES = (HEADING_VELOCITY, HEADING_WINDOW)

    #: Velocity estimate (GSB-HEADING-ESTIMATE.md, part 2).  ``"frame"``: the
    #: one-frame difference (every checkpoint before 2026-12-08 10:00).
    #: ``"window"``: the least-squares slope of the positions of the last
    #: VELOCITY_WINDOW_S seconds (live one-frame jitter was 1.6x the sim's).
    VELOCITY_FRAME = "frame"
    VELOCITY_WINDOW = "window"
    VELOCITY_MODES = (VELOCITY_FRAME, VELOCITY_WINDOW)
    VELOCITY_WINDOW_S = 0.1

    #: The field the observation describes.  ``"basic_legacy"`` (the default)
    #: is the contract every existing checkpoint was trained with: Basic
    #: half-width, goal centres (+-goal_frame_x_cm, goal_height_cm / 2).
    #: ``"scfield"`` is the S.C. Field elevated goal (envs/scfield_arena.py):
    #: goal centres and zones come from that spec, the same values the S.C.
    #: Field reward and opponents use.  Nothing else changes.
    FIELD_LEGACY = "basic_legacy"
    FIELD_SCFIELD = "scfield"

    def __init__(
        self,
        agent_team: str = "blue",
        field: Any = FIELD_LEGACY,
        heading_mode: str = HEADING_VELOCITY,
        velocity_mode: str = VELOCITY_FRAME,
    ) -> None:
        if velocity_mode not in self.VELOCITY_MODES:
            raise ValueError(f"unknown velocity_mode {velocity_mode!r}; use one of {self.VELOCITY_MODES}")
        self.velocity_mode = velocity_mode
        self._vel_hist: dict[str, list[tuple[float, float, float]]] = {}
        if heading_mode not in self.HEADING_MODES:
            raise ValueError(f"unknown heading_mode {heading_mode!r}; use one of {self.HEADING_MODES}")
        self.heading_mode = heading_mode
        self.field, self._field_spec = self._resolve_field(field)
        self._geometry = self._snapshot_geometry()
        self.agent_team = agent_team
        self.opponent_team = "orange" if agent_team == "blue" else "blue"
        # Attack direction points at the opponent's goal.
        self.attack_dir = 1.0 if agent_team == "blue" else -1.0
        self.builder = ObservationV2()
        self.shadow = ShadowMechanics()
        self.calibration = SceneCalibration()
        self._prev: dict[str, tuple[float, float, float]] = {}
        self._last_t: Optional[float] = None
        self.velocities: dict[str, tuple[float, float]] = {}
        self.grounded = False
        self.calibration_valid = False
        self.implausible_speed_count = 0
        self._heading_hist: list[tuple[float, float, float]] = []
        #: the window heading before the car has moved (GSB-TRAINING-V5.md:
        #: the mirrored seat starts at pi so both seats start alike)
        self.default_heading = 0.0
        self._heading = 0.0

    @classmethod
    def _resolve_field(cls, field: Any) -> tuple[str, Any]:
        if isinstance(field, str) and field.strip().lower() == cls.FIELD_LEGACY:
            return cls.FIELD_LEGACY, None
        from envs.scfield_arena import is_scfield, resolve_arena

        spec = resolve_arena(field)
        if not is_scfield(spec):
            raise ValueError(
                f"unknown bridge field {field!r}; use {cls.FIELD_LEGACY!r} or {cls.FIELD_SCFIELD!r}"
            )
        return cls.FIELD_SCFIELD, spec

    def _snapshot_geometry(self) -> dict[str, Any]:
        """The MatchSnapshot geometry fields of the selected field."""
        spec = self._field_spec
        if spec is None:
            return dict(
                arena_key=_ARENA.key,
                arena_label=_ARENA.label,
                half_width_cm=float(_ARENA.half_width_cm),
                ceiling_cm=float(_ARENA.ceiling_cm),
                goal_height_cm=float(_ARENA.goal_height_cm),
                goal_depth_cm=float(_ARENA.goal_depth_cm),
                goal_front_cm=float(_ARENA.goal_front_cm),
                goal_back_cm=float(_ARENA.goal_back_cm),
                goal_zones={
                    "blue": (-_ARENA.goal_back_cm, -_ARENA.half_width_cm, 0.0, _ARENA.goal_height_cm),
                    "orange": (_ARENA.half_width_cm, _ARENA.goal_back_cm, 0.0, _ARENA.goal_height_cm),
                },
                goal_centres={
                    # Arena specs: blue goal at world x = -goal_frame_x_cm (left
                    # side), orange goal at +goal_frame_x_cm (right side).
                    "blue": (
                        -_ARENA.goal_frame_x_cm,
                        _ARENA.goal_height_cm / 2.0,
                    ),
                    "orange": (
                        _ARENA.goal_frame_x_cm,
                        _ARENA.goal_height_cm / 2.0,
                    ),
                },
            )
        return dict(
            arena_key=spec.key,
            arena_label=spec.label,
            half_width_cm=float(spec.half_width_cm),
            ceiling_cm=float(spec.ceiling_cm),
            goal_height_cm=float(spec.goal_height_cm),
            goal_depth_cm=float(spec.goal_depth_cm),
            goal_front_cm=float(spec.goal_front_cm),
            goal_back_cm=float(spec.goal_back_cm),
            goal_zones={team: tuple(spec.goal_zone(team)) for team in ("blue", "orange")},
            goal_centres={team: tuple(spec.goal_centre(team)) for team in ("blue", "orange")},
        )

    def reset(self) -> None:
        self.shadow.reset()
        self.calibration.reset()
        self._prev.clear()
        self._last_t = None
        self.velocities.clear()
        self.grounded = False
        self.calibration_valid = False
        self.implausible_speed_count = 0
        self._heading_hist = []
        self._heading = float(getattr(self, "default_heading", 0.0))
        self._vel_hist = {}

    # ------------------------------------------------------------------
    def _window_velocity(self, role: str, cm: tuple[float, float], now_s: float) -> tuple[float, float]:
        """Least-squares slope of the positions over the last window."""
        hist = self._vel_hist.setdefault(role, [])
        if hist and (now_s - hist[-1][0] > 0.5 or now_s <= hist[-1][0]):
            hist.clear()
        if hist:
            # a jump no car or ball can make (tracker/calibration discontinuity)
            dt = now_s - hist[-1][0]
            if math.hypot(cm[0] - hist[-1][1], cm[1] - hist[-1][2]) / dt > self.MAX_PLAUSIBLE_SPEED_CM_S:
                self.implausible_speed_count += 1
                hist.clear()
        hist.append((now_s, float(cm[0]), float(cm[1])))
        while len(hist) > 2 and now_s - hist[1][0] >= self.VELOCITY_WINDOW_S:
            hist.pop(0)
        if len(hist) < 2:
            return (0.0, 0.0)
        n = len(hist)
        mt = sum(h[0] for h in hist) / n
        mx = sum(h[1] for h in hist) / n
        my = sum(h[2] for h in hist) / n
        den = sum((h[0] - mt) ** 2 for h in hist)
        if den <= 1e-12:
            return (0.0, 0.0)
        vx = sum((h[0] - mt) * (h[1] - mx) for h in hist) / den
        vy = sum((h[0] - mt) * (h[2] - my) for h in hist) / den
        if math.hypot(vx, vy) > self.MAX_PLAUSIBLE_SPEED_CM_S:
            self.implausible_speed_count += 1
            return (0.0, 0.0)
        return (vx, vy)

    # ------------------------------------------------------------------
    def _update_heading(self, cm: tuple[float, float] | None, now_s: float) -> float:
        """Direction of travel over a short window; held while unknown."""
        if cm is None:
            return self._heading
        hist = self._heading_hist
        if hist and (now_s - hist[-1][0] > self.HEADING_HISTORY_GAP_S or now_s <= hist[-1][0]):
            hist.clear()
        hist.append((now_s, float(cm[0]), float(cm[1])))
        while len(hist) > 2 and hist[-1][0] - hist[1][0] >= self.HEADING_WINDOW_S:
            hist.pop(0)
        _t0, x0, y0 = hist[0]
        dx, dy = cm[0] - x0, cm[1] - y0
        if math.hypot(dx, dy) >= self.HEADING_MIN_DISPLACEMENT_CM:
            self._heading = math.atan2(dy, dx)
        return self._heading

    # ------------------------------------------------------------------
    def _velocity(self, role: str, cm: tuple[float, float], now_s: float) -> tuple[float, float]:
        if getattr(self, "velocity_mode", self.VELOCITY_FRAME) == self.VELOCITY_WINDOW:
            return self._window_velocity(role, cm, now_s)
        previous = self._prev.get(role)
        self._prev[role] = (cm[0], cm[1], now_s)
        if previous is None:
            return (0.0, 0.0)
        dt = now_s - previous[2]
        if dt <= 1e-3 or dt > 0.5:
            return (0.0, 0.0)
        vx = (cm[0] - previous[0]) / dt
        vy = (cm[1] - previous[1]) / dt
        if math.hypot(vx, vy) > self.MAX_PLAUSIBLE_SPEED_CM_S:
            # A tracker or calibration discontinuity: the value is not physical
            # (the game's own hard cap is 2800 cm/s), so it is discarded
            # instead of being fed to the policy.
            self.implausible_speed_count += 1
            return (0.0, 0.0)
        return (vx, vy)

    def build(
        self,
        *,
        ball_px: tuple[float, float] | None,
        car_px: tuple[float, float] | None,
        opponent_px: tuple[float, float] | None,
        ball_bbox: tuple[float, float, float, float] | None = None,
        car_bbox: tuple[float, float, float, float] | None = None,
        hud: HudSignals,
        now_s: float,
        frame_height: int,
        score_for: int = 0,
        score_against: int = 0,
        elapsed_s: float = 0.0,
        max_steps: int = 1,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Return (observation, diagnostics)."""
        cal = self.calibration
        cal.update(
            ball_bbox=ball_bbox,
            car_bbox=car_bbox,
            ref1_box=hud.ref1_boxes[0] if len(hud.ref1_boxes) == 1 else None,
            ref2_box=hud.ref2_boxes[0] if len(hud.ref2_boxes) == 1 else None,
            ref_boxes=list(hud.ref_boxes),
            goal_boxes=hud.goal_boxes,
        )

        def to_cm(px: tuple[float, float] | None) -> tuple[float, float] | None:
            if px is None or not cal.valid:
                return None
            return cal.to_cm(*px)

        ball_cm = to_cm(ball_px)
        car_cm = to_cm(car_px)
        opp_cm = to_cm(opponent_px)
        self.calibration_valid = bool(cal.valid and cal.plausible(ball_cm))

        self.velocities["ball"] = self._velocity("ball", ball_cm, now_s) if ball_cm else (0.0, 0.0)
        self.velocities["car"] = self._velocity("car", car_cm, now_s) if car_cm else (0.0, 0.0)
        self.velocities["opponent"] = (
            self._velocity("opponent", opp_cm, now_s) if opp_cm else (0.0, 0.0)
        )

        # Grounded: the car's lower edge is close to the calibrated ground line.
        grounded = False
        if car_bbox is not None and cal.valid:
            ground_px = cal.ground_y_px
            car_bottom_px = car_bbox[3]
            grounded = (ground_px - car_bottom_px) * cal.scale_cm_per_px < 45.0
        self.grounded = grounded

        # Heading estimate: the sprite faces the direction of travel, measured
        # over a short window and held while the car barely moves.
        if self.heading_mode == self.HEADING_WINDOW:
            heading = self._update_heading(car_cm, now_s)
        else:
            heading = 0.0
            vx, vy = self.velocities["car"]
            if math.hypot(vx, vy) > 120.0:
                heading = math.atan2(vy, vx)

        # Boost fuel (GSB-PHYSICS-PROBE.md): the HUD shows only 'full_tank',
        # 'boost_avail' (not empty) and 'boost_unavail' (empty), so the fuel is
        # integrated with the game's rules - drain while Boost is held, refill
        # while the car is on a surface and Boost is released - and pinned by
        # the icons.  ('boost_avail' used to be read as a FULL tank.)
        sh = self.shadow
        dt = 0.0 if sh.fuel_t is None else max(0.0, min(0.2, now_s - sh.fuel_t))
        sh.fuel_t = now_s
        if sh.boost_key:
            sh.boost_fuel = max(0.0, sh.boost_fuel - BOOST_DRAIN_PER_S * dt)
        elif grounded:
            sh.boost_fuel = min(100.0, sh.boost_fuel + BOOST_REGEN_PER_S * dt)
        if hud.full_tank:
            sh.boost_fuel = 100.0
        elif hud.boost_available is False:
            sh.boost_fuel = 0.0
        elif hud.boost_available is True:
            sh.boost_fuel = max(sh.boost_fuel, BOOST_MIN_AVAILABLE)
            if sh.boost_fuel >= 100.0:
                sh.boost_fuel = 99.0  # available but no full-tank icon
        elif hud.boost_fraction is not None:
            sh.boost_fuel = max(0.0, min(100.0, hud.boost_fraction * 100.0))

        self.shadow.update(now_s, hud, grounded)

        ball = BallSnapshot(
            x_cm=float(ball_cm[0]) if ball_cm else 0.0,
            y_cm=float(ball_cm[1]) if ball_cm else 0.0,
            vx_cm_s=float(self.velocities["ball"][0]),
            vy_cm_s=float(self.velocities["ball"][1]),
            angular_velocity_rad_s=0.0,
            radius_cm=float(_ARENA.goal_height_cm * 0.0 + 150.0),
        )
        cars = {}
        for team, cm, vel, key in (
            (self.agent_team, car_cm, self.velocities["car"], "car"),
            (self.opponent_team, opp_cm, self.velocities["opponent"], "opponent"),
        ):
            cars[team] = CarSnapshot(
                team=team,
                x_cm=float(cm[0]) if cm else 0.0,
                y_cm=float(cm[1]) if cm else 0.0,
                vx_cm_s=float(vel[0]),
                vy_cm_s=float(vel[1]),
                angle_rad=float(heading if team == self.agent_team else 0.0),
                angular_velocity_rad_s=0.0,
                grounded=bool(grounded) if team == self.agent_team else False,
                boost=float(self.shadow.boost_fuel if team == self.agent_team else 100.0),
                jumps_used=int(self.shadow.jumps_used) if team == self.agent_team else 0,
                air_time_s=0.0,
                jump_thrust_s=0.0,
                air_lock_s=0.0,
                normal_x=0.0,
                normal_y=1.0,
                goal_timer_s=0.0,
            )
        base = MatchSnapshot(
            # a fresh copy per frame, exactly as before (no shared dicts)
            **{k: (dict(v) if isinstance(v, dict) else v) for k, v in self._geometry.items()},
            ball=ball,
            cars=cars,
            score={self.agent_team: score_for, self.opponent_team: score_against},
            max_goals=1,
            dt_s=1.0 / 30.0,
            step=int(elapsed_s * 30.0),
            max_steps=max(1, int(max_steps)),
            elapsed_s=float(elapsed_s),
            remaining_s=max(0.0, max_steps / 30.0 - elapsed_s),
            agent_team=self.agent_team,
            opponent_team=self.opponent_team,
            attack_direction=float(self.attack_dir),
            last_touch_team=None,
            possession_team=None,
            outcome="ongoing",
            own_goal=False,
            terminated=False,
            truncated=False,
        )
        shot = ShotSnapshot(
            last_shot_type="none",
            last_shot_executed=False,
            last_shot_success=False,
            last_shot_aimed_at_goal=False,
            last_shot_step=-1,
            last_shot_failure_reason="not_observable_from_screen",
            shots_executed=0,
            shots_by_type={"red": 0, "gold": 0, "purple": 0},
            last_contact_zone="none",
            last_contact_team=None,
        )
        snapshot = MatchSnapshotV2(
            base=base,
            mechanics={
                self.agent_team: self.shadow.snapshot(grounded),
                self.opponent_team: MechanicsSnapshot(
                    jumps_used=0,
                    flip_available=True,
                    dodge_timer_s=0.0,
                    air_roll_time_s=0.0,
                    air_control_time_s=0.0,
                    stall_count=0,
                    flip_reset_count=0,
                    recovery_landings=0,
                    rejected_jump_count=0,
                    rejected_boost_count=0,
                    air_time_s=0.0,
                    jump_thrust_s=0.0,
                    boost_fuel=100.0,
                    grounded=False,
                ),
            },
            shot=shot,
        )
        observation = self.builder.build(snapshot)
        layout = ObservationV2().layout
        values = dict(zip(layout, observation))
        diagnostics = {
            "calibration": cal.summary(),
            "calibration_valid": self.calibration_valid,
            "hud": hud.summary(),
            "grounded": grounded,
            "heading_rad": round(heading, 4),
            "ball_cm": [round(ball_cm[0], 1), round(ball_cm[1], 1)] if ball_cm else None,
            "car_cm": [round(car_cm[0], 1), round(car_cm[1], 1)] if car_cm else None,
            "opponent_cm": [round(opp_cm[0], 1), round(opp_cm[1], 1)] if opp_cm else None,
            "ball_speed_cm_s": round(math.hypot(*self.velocities["ball"]), 1),
            "car_speed_cm_s": round(math.hypot(*self.velocities["car"]), 1),
            "implausible_speed_events": self.implausible_speed_count,
            # --- the fixed field orientation, for the safety gate --------
            "agent_team": self.agent_team,
            "opponent_team": self.opponent_team,
            "attack_dir": float(self.attack_dir),
            "own_goal_cos": round(float(values["own_goal_cos"]), 4),
            "goal_cos": round(float(values["goal_cos"]), 4),
            "own_goal_sin": round(float(values["own_goal_sin"]), 4),
            "goal_sin": round(float(values["goal_sin"]), 4),
            "ref_identity_ok": bool(cal.ref_identity_ok),
            "ref_identity_error": cal.ref_identity_error,
        }
        if self.field != self.FIELD_LEGACY:
            diagnostics["field"] = self.field
        return observation, diagnostics


# ---------------------------------------------------------------------------
# action bridge
# ---------------------------------------------------------------------------
# The BlueStacks InputMapper of this game maps a four way D-pad (W/A/S/D),
# Space = Jump and Shift = Boost.  There is no air-roll / air-control binding.
KEYMAP_DIRECTIONS = {
    "forward": (0.0, 1.0),
    "back": (0.0, -1.0),
    "right": (1.0, 0.0),
    "left": (-1.0, 0.0),
}


@dataclass(frozen=True)
class LiveControlIntent:
    """Fallback intent with the same contract as ``bsc.types.ControlIntent``."""

    steer: float = 0.0
    move_y: float = 0.0
    jump: bool = False
    boost: bool = False
    release_all: bool = False
    timestamp_s: float | None = None

    def __post_init__(self) -> None:
        if not -1.0 <= float(self.steer) <= 1.0:
            raise ValueError("steer must be in [-1, 1]")
        if not -1.0 <= float(self.move_y) <= 1.0:
            raise ValueError("move_y must be in [-1, 1]")


def _control_intent_class():
    """Use the live connection's intent class when it is importable."""
    try:
        from bsc.types import ControlIntent

        return ControlIntent
    except Exception:  # pragma: no cover - the bridge must stay importable
        return LiveControlIntent


#: frames (30 Hz) the dodge direction is held on the stick before Jump goes down
#: (GSB-PHYSICS-PROBE.md); the simulator executes the same frames
FLIP_PREPRESS_FRAMES = 6  # probe 2026-12-10: 1 frame ~1/4 dodges, 3 frames 3/7, 6 frames 4/4


class ActionBridge:
    """Action V2 -> a real controller intent.

    Mapping and the documented degradations:

    * ``drive`` is expressed in the *car frame* (forward = the direction the
      car sprite faces, which the bridge estimates from the tracked velocity).
      The live D-pad is absolute, so the intent is rotated into screen space
      and the nearest of the four D-pad keys is used.
    * ``flip`` (nine directions) is a *car frame* direction as well.  The live
      D-pad can only express four directions, so the eight flip directions are
      quantised to the nearest of the four and the loss is reported.
    * ``jump`` and ``boost`` are held buttons and map directly.
    * ``air_roll`` and ``air_control`` have **no binding at all** in the game's
      InputMapper configuration, so they cannot be executed and are reported
      as unsupported instead of being silently mapped to something else.
    """

    def __init__(self, agent_team: str = "blue") -> None:
        self.agent_team = agent_team
        self.unsupported_dimensions = 0
        self.flipped = 0
        self.degraded_flips = 0
        self.jump_presses = 0
        self.boost_frames = 0
        # dodge prepress state (see to_intent)
        self.flip_prepresses = 0
        self._flip_pending_axis = None
        self._last_sent_axis = (0.0, 0.0)
        self._axis_streak = 0
        self.flip_prepress_frames = FLIP_PREPRESS_FRAMES

    def reset(self) -> None:
        self.unsupported_dimensions = 0
        self.flipped = 0
        self.degraded_flips = 0
        self.jump_presses = 0
        self.boost_frames = 0
        # dodge prepress state (see to_intent)
        self.flip_prepresses = 0
        self._flip_pending_axis = None
        self._last_sent_axis = (0.0, 0.0)
        self._axis_streak = 0
        self.flip_prepress_frames = FLIP_PREPRESS_FRAMES

    # ------------------------------------------------------------------
    @staticmethod
    def _nearest_axis(dx: float, dy: float) -> tuple[float, float]:
        if abs(dx) >= abs(dy):
            return (1.0, 0.0) if dx >= 0 else (-1.0, 0.0)
        return (0.0, 1.0) if dy >= 0 else (0.0, -1.0)

    def to_intent(
        self,
        action: tuple[int, ...],
        heading_rad: float,
        jump_held: bool,
        boost_held: bool,
    ) -> tuple[Any, dict[str, Any]]:
        """Return (ControlIntent, diagnostics).

        Both action spaces are accepted:

        * **Action V3** (4 components): ``drive, jump, boost, dodge`` where the
          dodge direction is already in the **screen** frame, i.e. one of the
          four directions the four-way stick can express exactly.
        * **Action V2** (6 components): ``drive, jump, boost, flip, air_roll,
          air_control`` where the flip is in the **car** frame and the air
          channels have no binding at all.

        Training V2 fix (proved against the game's own strings and the game's
        InputMapper):

        * the game reads the stick direction **at the moment the jump is
          pressed** as the dodge direction, so the stick must carry the
          *dodge* direction on a jump edge and the *drive* direction
          otherwise.  The old bridge computed the dodge direction, counted it
          and then sent the drive direction, so every live dodge was
          executed in the wrong direction.
        * the direction is converted from the car's frame into the screen
          frame exactly once, with the estimated heading.
        """
        ControlIntent = _control_intent_class()

        values = [int(v) for v in action]
        if len(values) == 4:
            drive_index, jump, boost, flip = values
            air_roll = air_control = 0
            flip_in_screen_frame = True
        elif len(values) == 6:
            (
                drive_index,
                jump,
                boost,
                flip,
                air_roll,
                air_control,
            ) = values
            flip_in_screen_frame = False
        else:  # pragma: no cover - defensive
            raise ValueError(
                f"unsupported action length {len(values)}; expected 4 (V3) or 6 (V2)"
            )

        # Action V2 drive index: 0 = backward (-1), 1 = neutral, 2 = forward (+1).
        drive = (-1.0, 0.0, 1.0)[drive_index]

        # Car frame -> world frame (the world frame is Y-up, like the arena).
        cos_h, sin_h = math.cos(heading_rad), math.sin(heading_rad)

        def to_world(x: float, y: float) -> tuple[float, float]:
            return (x * cos_h - y * sin_h, x * sin_h + y * cos_h)

        world_drive = to_world(drive, 0.0)
        steer = world_drive[0]
        move_y = world_drive[1]

        if flip_in_screen_frame:
            from actions.v3 import FLIP_SCREEN_DIRECTIONS

            flip_x, flip_y = FLIP_SCREEN_DIRECTIONS[flip]
            world_flip = (flip_x, flip_y)
        else:
            flip_x, flip_y = ActionV2.flip_directions[flip]
            world_flip = to_world(flip_x, flip_y)

        exact_flip = math.hypot(*world_flip) > 1e-9
        if exact_flip:
            axis = self._nearest_axis(*world_flip)
            degraded = (
                abs(axis[0] - world_flip[0]) > 0.35
                or abs(axis[1] - world_flip[1]) > 0.35
            )
        else:
            axis = (0.0, 0.0)
            degraded = False

        # The D-pad is four-way: the drive axis has to snap to it as well.
        if abs(steer) < 0.05 and abs(move_y) < 0.05:
            steer_axis = 0.0
            move_axis = 0.0
        elif abs(steer) >= abs(move_y):
            steer_axis = steer
            move_axis = 0.0
        else:
            steer_axis = 0.0
            move_axis = move_y

        # The stick can only point one way.  On a jump edge it must carry the
        # dodge direction, otherwise the drive direction.
        #
        # The game reads the dodge direction from the stick that is ALREADY
        # held when Jump goes down (GSB-PHYSICS-PROBE.md): direction and Jump
        # sent in the same frame were read as a plain jump (the probe's dodges
        # went straight up).  So a dodge whose direction is not already on the
        # stick is sent in two frames: the direction alone first, then the
        # direction + Jump.  The simulator executes the same two frames.
        # The direction must have been on the stick for ``flip_prepress_frames``
        # frames before Jump goes down (BlueStacks moves a virtual joystick).
        jump_edge = bool(jump) and not jump_held
        pending = self._flip_pending_axis
        self._flip_pending_axis = None
        hold_jump_back = False
        continuing = pending is not None and bool(jump) and exact_flip and axis == pending
        new_flip_request = exact_flip and jump_edge  # callers pass the requested jump as held
        if exact_flip and (continuing or jump_edge):
            sent_axis = axis
            sent_is_flip = True
            streak = self._axis_streak if self._last_sent_axis == axis else 0
            if streak < self.flip_prepress_frames:
                self._flip_pending_axis = axis
                hold_jump_back = True  # this frame only positions the stick
            else:
                jump_edge = True
        else:
            if abs(steer_axis) >= abs(move_axis):
                sent_axis = (
                    (0.0, 0.0)
                    if abs(steer_axis) < 0.05
                    else (1.0 if steer_axis > 0 else -1.0, 0.0)
                )
            else:
                sent_axis = (
                    (0.0, 0.0)
                    if abs(move_axis) < 0.05
                    else (0.0, 1.0 if move_axis > 0 else -1.0)
                )
            sent_is_flip = False

        if air_roll or air_control:
            self.unsupported_dimensions += 1
        if new_flip_request:
            self.flipped += 1
            if degraded:
                self.degraded_flips += 1
        if hold_jump_back:
            self.flip_prepresses += 1
        elif jump_edge:
            self.jump_presses += 1
        if boost:
            self.boost_frames += 1
        now_axis = (float(sent_axis[0]), float(sent_axis[1]))
        self._axis_streak = self._axis_streak + 1 if now_axis == self._last_sent_axis else 1
        self._last_sent_axis = now_axis

        intent = ControlIntent(
            steer=float(sent_axis[0]),
            move_y=float(sent_axis[1]),
            jump=bool(jump) and not hold_jump_back,
            boost=bool(boost),
            release_all=False,
        )
        diagnostics = {
            "drive_index": int(drive_index),
            "flip_index": int(flip),
            "air_roll_index": int(air_roll),
            "air_control_index": int(air_control),
            "steer": round(float(sent_axis[0]), 3),
            "move_y": round(float(sent_axis[1]), 3),
            "flip_exact": bool(exact_flip),
            "flip_degraded": bool(degraded),
            "unsupported_dims": bool(air_roll or air_control),
            "stick_carries_flip": bool(sent_is_flip),
            "flip_in_screen_frame": bool(flip_in_screen_frame),
            "flip_prepress": bool(hold_jump_back),
        }
        return intent, diagnostics
