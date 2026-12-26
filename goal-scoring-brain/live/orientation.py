"""GSB S4 - the authoritative field orientation for live play.

Why this exists (audit I-01, I-02, I-24)
---------------------------------------
* I-01: the runner built ``ObservationBridge()`` without a team, so it always
  played the simulator role "blue" whatever the launcher said.
* I-02: the gate's goal-direction checks used goal positions the bridge fixes
  per role, so they were always true for blue and always false for orange:
  they could not detect a wrong orientation.
* I-24: the launcher's team / own goal / opponent goal settings could
  contradict each other, and ``attack_direction`` was never used.

What is observed and what is configured (audit I-03)
----------------------------------------------------
Nothing in the pipeline observes team colour: YOLO has one "car" class and
one "goal" class, and the tracker tells the player from the opponent by the
markers above the cars.  The team colour is therefore *recorded only*.
Behaviour depends on the screen convention: on which side of the screen the
player's own goal is.

The simulator never mirrors the view, the live calibration maps screen x to
field x directly, and in the simulator "orange" defends +X and attacks -X
(the orange goal is at +goal_frame_x_cm).  So:

    own goal on the RIGHT of the screen (+X)  ->  simulator role "orange"
    own goal on the LEFT  of the screen (-X)  ->  simulator role "blue"

whatever the real colour is.  Both roles are in the training distribution.

Fail-closed state machine (``OrientationMonitor``)
--------------------------------------------------
UNCONFIGURED           no valid convention: no input, ever
CONFIGURED_UNVERIFIED  convention set: observing only, no input
CONFIRMED              operator confirmed this run AND kickoff evidence agrees
CONTRADICTED           evidence disagrees: locked out until restart
EXPIRED                (S11) the kickoff window closed without confirmation:
                       no input for the rest of the run (fail closed)

Kickoff evidence (S11 kickoff window)
-------------------------------------
* The **kickoff** is anchored by the operator, not inferred from car
  positions.  Final mission: the operator MARKS the kickoff while the run is
  ready (the F9 key, read like F10 so BlueStacks keeps the focus), because the
  setup (model load + warm-up) delays the first frame by seconds.  The window
  opens at that mark and closes ``kickoff_window_s`` seconds later; frames
  before the mark never count; a second mark is ignored, so the window never
  reopens; without a mark the orientation can never be confirmed.
* Evidence must come from ``kickoff_frames`` **consecutive** frames: every
  dequeued frame calls ``begin_frame``; a frame that does not deliver
  eligible evidence (calibration not VERIFIED, a car missing, a frame
  rejected earlier in the loop) resets the run of evidence.
* With those frames, the median field x of the player must be on the
  defended half and the median of the opponent on the other half.
* ``kickoff_frames`` and ``kickoff_window_s`` have **no default**: until
  approved values are supplied, orientation can never be CONFIRMED and no
  input is possible.  See docs/handoff/GSB-S11-KICKOFF-AND-WARMUP.md for how a
  no-input observation session can establish them.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Optional

TEAM_COLOURS = ("blue", "orange")
#: screen convention -> the sign of the defended side on the field x axis
SCREEN_CONVENTIONS = {"own_goal_right": 1, "own_goal_left": -1}
SIDE_NAMES = {1: "right", -1: "left"}


class OrientationState:
    UNCONFIGURED = "UNCONFIGURED"
    CONFIGURED_UNVERIFIED = "CONFIGURED_UNVERIFIED"
    CONFIRMED = "CONFIRMED"
    CONTRADICTED = "CONTRADICTED"
    EXPIRED = "EXPIRED"  # S11: the kickoff window closed without confirmation


@dataclass(frozen=True)
class FieldOrientation:
    """The configured orientation of one run.  Immutable."""

    screen_convention: Optional[str] = None
    #: recorded only - nothing in the pipeline observes colour (I-03)
    team_colour: Optional[str] = None
    #: the operator confirmed, for *this* run, the convention AND that the run
    #: is started at a kickoff (S11: the anchor of the kickoff window)
    operator_confirmed: bool = False

    # -- derived values ---------------------------------------------------
    @property
    def defended_sign(self) -> int:
        return SCREEN_CONVENTIONS[self.screen_convention]  # KeyError if invalid

    @property
    def attack_dir(self) -> float:
        return float(-self.defended_sign)

    @property
    def sim_role(self) -> str:
        """The simulator team whose world geometry matches the screen."""
        return "orange" if self.defended_sign > 0 else "blue"

    @property
    def own_goal_side(self) -> str:
        return SIDE_NAMES[self.defended_sign]

    @property
    def opponent_goal_side(self) -> str:
        return SIDE_NAMES[-self.defended_sign]

    # -- validation ---------------------------------------------------------
    def problems(self) -> list[str]:
        out: list[str] = []
        if self.screen_convention is None:
            out.append("screen_convention:missing")
        elif self.screen_convention not in SCREEN_CONVENTIONS:
            out.append(f"screen_convention:unknown:{self.screen_convention}")
        if self.team_colour is not None and self.team_colour not in TEAM_COLOURS:
            out.append(f"team_colour:unknown:{self.team_colour}")
        if not isinstance(self.operator_confirmed, bool):
            out.append("operator_confirmed:not_bool")
        return out

    @property
    def valid(self) -> bool:
        return not self.problems()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "screen_convention": self.screen_convention,
            "team_colour": self.team_colour,
            "operator_confirmed": self.operator_confirmed,
            "problems": self.problems(),
        }
        if self.valid:
            out.update(sim_role=self.sim_role, attack_dir=self.attack_dir,
                       own_goal_side=self.own_goal_side, opponent_goal_side=self.opponent_goal_side)
        return out


def convention_for_own_goal(own_goal_side: Optional[str]) -> Optional[str]:
    return {"right": "own_goal_right", "left": "own_goal_left"}.get(own_goal_side or "")


def orientation_from_config(config: Any, *, operator_confirmed: bool) -> tuple[FieldOrientation, list[str]]:
    """Build the run's orientation from a ``LauncherConfig``-like object.

    Returns the orientation and every configuration problem: a missing or
    unknown convention, and legacy own/opponent goal settings that
    contradict the convention or each other (I-24).  Nothing is guessed:
    a missing convention is not derived from defaults.
    """
    orientation = FieldOrientation(
        screen_convention=getattr(config, "screen_convention", None),
        team_colour=getattr(config, "team", None),
        operator_confirmed=bool(operator_confirmed),
    )
    problems = orientation.problems()
    own = getattr(config, "own_goal", None)
    opp = getattr(config, "opponent_goal", None)
    if own is not None and opp is not None and own == opp:
        problems.append("goals:own_and_opponent_goal_on_the_same_side")
    if orientation.valid:
        if own is not None and own != orientation.own_goal_side:
            problems.append(f"own_goal:contradicts_screen_convention:{own}")
        if opp is not None and opp != orientation.opponent_goal_side:
            problems.append(f"opponent_goal:contradicts_screen_convention:{opp}")
    return orientation, problems


# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class OrientationEvidenceLimits:
    """Kickoff evidence settings.  No default: ``None`` = not approved.

    ``kickoff_frames``: consecutive eligible frames required (count).
    ``kickoff_window_s``: seconds from the operator's F9 kickoff mark during which the
    evidence must be completed (S11).
    """

    kickoff_frames: Optional[int] = None
    kickoff_window_s: Optional[float] = None

    def problems(self) -> list[str]:
        out: list[str] = []
        k = self.kickoff_frames
        if k is None:
            out.append("kickoff_frames:not_approved")
        elif isinstance(k, bool) or not isinstance(k, int) or k < 1:
            out.append("kickoff_frames:must_be_a_positive_integer")
        w = self.kickoff_window_s
        if w is None:
            out.append("kickoff_window_s:not_approved")
        elif isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w <= 0:
            out.append("kickoff_window_s:must_be_positive")
        return out


@dataclass
class OrientationMonitor:
    """The run's orientation state.  Single-threaded (the runner loop)."""

    orientation: Optional[FieldOrientation]
    limits: Optional[OrientationEvidenceLimits] = None
    config_problems: list[str] = field(default_factory=list)
    state: str = OrientationState.UNCONFIGURED
    reason: str = ""
    player_x: list[float] = field(default_factory=list)
    opponent_x: list[float] = field(default_factory=list)
    # S11 kickoff window
    window_start_s: Optional[float] = None
    kickoff_mark_s: Optional[float] = None
    extra_marks: int = 0
    frames_seen: int = 0
    streak_breaks: int = 0
    expired_windows: int = 0  # windows that closed without enough evidence and were re-armed
    _frame_open: bool = False
    _frame_evidence: bool = False

    def __post_init__(self) -> None:
        o = self.orientation
        if o is None:
            self._set(OrientationState.UNCONFIGURED, "orientation_missing")
        elif o.problems() or self.config_problems:
            self._set(OrientationState.UNCONFIGURED, "orientation_invalid:" + ",".join(o.problems() + self.config_problems))
        else:
            self._set(OrientationState.CONFIGURED_UNVERIFIED, self._unverified_reason())

    def _set(self, state: str, reason: str) -> None:
        self.state = state
        self.reason = reason

    def _unverified_reason(self) -> str:
        if not self.orientation.operator_confirmed:
            return "orientation_not_confirmed_by_operator"
        if self.limits is None or self.limits.problems():
            return "orientation_evidence_not_approved"
        return "orientation_awaiting_kickoff_evidence"

    @property
    def confirmed(self) -> bool:
        return self.state == OrientationState.CONFIRMED

    @property
    def contradicted(self) -> bool:
        return self.state == OrientationState.CONTRADICTED

    @property
    def expired(self) -> bool:
        return self.state == OrientationState.EXPIRED

    def _break_streak(self) -> None:
        if self.player_x:
            self.streak_breaks += 1
        self.player_x.clear()
        self.opponent_x.clear()

    def mark_kickoff(self, timestamp_s: float) -> bool:
        """Final mission: the operator's kickoff mark opens the window.  Only
        the first mark counts (the window never reopens)."""
        ts = float(timestamp_s)
        if self.kickoff_mark_s is not None or not math.isfinite(ts):
            self.extra_marks += 1
            return False
        self.kickoff_mark_s = ts
        return True

    def rearm_after_expiry(self) -> bool:
        """A kickoff window closed WITHOUT enough evidence (EXPIRED - never
        CONTRADICTED, which stays final): wait for the next kickoff mark.  The
        new window needs its own consecutive valid frames; nothing carries
        over.  Opt-in by the runner (``kickoff_retry_after_expiry``)."""
        if self.state != OrientationState.EXPIRED:
            return False
        self.player_x.clear()
        self.opponent_x.clear()
        self.kickoff_mark_s = None
        self.window_start_s = None
        self._frame_open = False
        self._frame_evidence = False
        self.expired_windows += 1
        self._set(OrientationState.CONFIGURED_UNVERIFIED, self._unverified_reason())
        return True

    def begin_frame(self, timestamp_s: float) -> str:
        """S11: one dequeued frame of the run.  Breaks the consecutive evidence
        if the previous frame delivered none, ignores frames before the
        operator's kickoff mark, and expires the window (terminally) when it
        closes."""
        if self.state != OrientationState.CONFIGURED_UNVERIFIED:
            return self.state
        if self._unverified_reason() != "orientation_awaiting_kickoff_evidence":
            return self.state
        ts = float(timestamp_s)
        if self._frame_open and not self._frame_evidence:
            self._break_streak()
        self._frame_open = False
        if not math.isfinite(ts):
            return self.state  # no frame context: nothing can count
        if self.kickoff_mark_s is None:
            self.reason = "orientation_awaiting_kickoff_mark"
            return self.state  # no window without the operator's mark
        if ts < self.kickoff_mark_s:
            return self.state  # captured before the mark: never evidence
        if self.window_start_s is None:
            self.window_start_s = self.kickoff_mark_s  # the window opens at the mark
        self.reason = "orientation_awaiting_kickoff_evidence"
        self.frames_seen += 1
        elapsed = ts - self.window_start_s
        if elapsed > float(self.limits.kickoff_window_s):
            self._break_streak()
            self._set(OrientationState.EXPIRED,
                      f"kickoff_window_expired:elapsed_s={elapsed:.3f}>window_s={float(self.limits.kickoff_window_s):g}")
            return self.state
        self._frame_open = True
        self._frame_evidence = False
        return self.state

    def observe(self, diagnostics: dict[str, Any]) -> str:
        """Feed the built frame opened by ``begin_frame``.  Only
        CONFIGURED_UNVERIFIED can change: towards CONFIRMED or CONTRADICTED
        (final for the run).  Evidence outside an open frame never counts."""
        if self.state != OrientationState.CONFIGURED_UNVERIFIED:
            return self.state
        reason = self._unverified_reason()
        if reason != "orientation_awaiting_kickoff_evidence":
            self.reason = reason
            return self.state
        if not self._frame_open or self._frame_evidence:
            return self.state  # no frame context, or this frame already counted
        car = diagnostics.get("car_cm")
        opp = diagnostics.get("opponent_cm")
        eligible = bool(diagnostics.get("calibration_valid", False)) and bool(car) and bool(opp)
        if eligible:
            px, ox = float(car[0]), float(opp[0])
            eligible = math.isfinite(px) and math.isfinite(ox)
        if not eligible:
            self._break_streak()
            self._frame_open = False
            return self.state
        self._frame_evidence = True
        self.player_x.append(px)
        self.opponent_x.append(ox)
        if len(self.player_x) < int(self.limits.kickoff_frames):
            return self.state
        d = self.orientation.defended_sign
        median_player = statistics.median(self.player_x)
        median_opponent = statistics.median(self.opponent_x)
        detail = f"median_player_x={median_player:.1f} median_opponent_x={median_opponent:.1f} defended_sign={d:+d}"
        if median_player * d > 0 and median_opponent * d < 0:
            self._set(OrientationState.CONFIRMED, "kickoff_evidence_agrees:" + detail)
        else:
            self._set(OrientationState.CONTRADICTED, "kickoff_evidence_contradicts:" + detail)
        return self.state

    def summary(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "reason": self.reason,
            "orientation": None if self.orientation is None else self.orientation.to_dict(),
            "config_problems": list(self.config_problems),
            "evidence_limits": None if self.limits is None else {
                "kickoff_frames": self.limits.kickoff_frames, "kickoff_window_s": self.limits.kickoff_window_s},
            "evidence_frames": len(self.player_x),
            "kickoff_window": {"start_s": self.window_start_s, "mark_s": self.kickoff_mark_s,
                               "extra_marks": self.extra_marks, "frames_seen": self.frames_seen,
                               "streak_breaks": self.streak_breaks, "expired_windows": self.expired_windows},
        }


#: How far (cm) a tracked car centre may lie beyond a goal's back plane and
#: still count as "inside that goal" (tracking / calibration noise; the same
#: margin as ``ScFieldCalibration.MAX_FIELD_MARGIN_CM`` for the ball).
GOAL_BACK_TOLERANCE_CM = 150.0


def car_goal_area_side(diagnostics: dict[str, Any], geometry: Optional[dict[str, Any]],
                       defended_sign: int, sim_role: str) -> int:
    """GSB-GOAL-ENTRY-STOP: the side (+1 / -1) of the goal area the car is in, or 0.

    A goal area is the space between the goal line (``|x| >= half_width_cm``)
    and the goal's back plane (``|x| <= goal_back_cm + GOAL_BACK_TOLERANCE_CM``).
    The per-frame direction checks compare the car with the goal CENTRE
    (``x = (half_width + goal_back) / 2``, 2383.8 cm on S.C. Field), so a car
    that legitimately drives deeper than that into a goal flips the sign of
    ``own_goal_cos`` / ``goal_cos``.  This tells the gate when that happens.

    Fails closed (returns 0) when the geometry or the car position is
    missing / not finite, or when the bridge geometry puts the role's own goal
    on the wrong side for the configured orientation (a mirrored geometry is
    never excused).
    """
    if not geometry:
        return 0
    try:
        half = float(geometry["half_width_cm"])
        back = float(geometry["goal_back_cm"])
        own_centre_x = float(geometry["goal_centres"][sim_role][0])
        car = diagnostics.get("car_cm")
        car_x = float(car[0]) if car else float("nan")
    except (KeyError, TypeError, ValueError, IndexError):
        return 0
    if not (math.isfinite(half) and math.isfinite(back) and math.isfinite(car_x)) or back <= half:
        return 0
    if own_centre_x * defended_sign <= 0.0:
        return 0  # the bridge's own goal is not on the defended side: never excuse
    if half <= abs(car_x) <= back + GOAL_BACK_TOLERANCE_CM:
        return 1 if car_x > 0 else -1
    return 0


def goal_direction_check(own_cos: float, goal_cos: float, attack_dir: float, goal_area_side: int) -> str:
    """The per-frame "own goal behind / opponent goal ahead" plausibility check.

    Returns "" when it passes, else the failure reason.  Normally the signs of
    the unit vectors to the goal centres are compared with the attack
    direction.  While the car is inside a goal area (``goal_area_side``, see
    ``car_goal_area_side``) the check of THAT goal is made against the goal's
    back plane instead of its centre, which the goal-area test already
    established (the car is between the goal line and the back plane); the
    other goal's check is unchanged.
    """
    defended = -1 if attack_dir > 0 else 1
    finite = math.isfinite(own_cos) and math.isfinite(goal_cos)
    own_ok = own_cos * attack_dir < 0.0 or (finite and goal_area_side != 0 and goal_area_side == defended)
    goal_ok = goal_cos * attack_dir > 0.0 or (finite and goal_area_side != 0 and goal_area_side == -defended)
    if not own_ok:
        return "own_goal_not_behind_car"
    if not goal_ok:
        return "opponent_goal_not_ahead"
    return ""


def gate_orientation(monitor: Optional[OrientationMonitor], diagnostics: dict[str, Any],
                     geometry: Optional[dict[str, Any]] = None) -> tuple[bool, str]:
    """The orientation part of the safety gate (used when an orientation is
    configured for the run).  Fails closed on anything but CONFIRMED and on
    any disagreement between the configuration and the bridge.

    ``geometry``: the bridge's field geometry (``half_width_cm``,
    ``goal_back_cm``, ``goal_centres``).  With it, a car inside a goal area is
    not refused by the goal-direction check (GSB-GOAL-ENTRY-STOP); without it
    the check is the strict goal-centre comparison."""
    if monitor is None or monitor.orientation is None:
        return False, "orientation_missing"
    if monitor.state == OrientationState.UNCONFIGURED:
        return False, "orientation_unconfigured"
    if monitor.state == OrientationState.CONTRADICTED:
        return False, "orientation_contradicted"
    if monitor.state == OrientationState.EXPIRED:
        return False, "orientation_kickoff_window_expired"
    if monitor.state != OrientationState.CONFIRMED:
        return False, "orientation_unverified"
    o = monitor.orientation
    if str(diagnostics.get("agent_team", "")) != o.sim_role:
        return False, "bridge_role_does_not_match_orientation"
    attack = float(diagnostics.get("attack_dir", 0.0))
    if attack != o.attack_dir:
        return False, "attack_direction_does_not_match_orientation"
    # Per-frame plausibility (I-02, generalised to both roles): the own goal
    # must be behind the car and the opponent's goal ahead of it, measured
    # along the configured attack direction.  Inside a goal area the check of
    # that goal is made against its back plane (GSB-GOAL-ENTRY-STOP).
    own_cos = float(diagnostics.get("own_goal_cos", 0.0))
    goal_cos = float(diagnostics.get("goal_cos", 0.0))
    side = car_goal_area_side(diagnostics, geometry, o.defended_sign, o.sim_role)
    reason = goal_direction_check(own_cos, goal_cos, o.attack_dir, side)
    if reason:
        return False, reason
    return True, ""
