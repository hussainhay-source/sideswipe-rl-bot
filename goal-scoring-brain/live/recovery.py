"""Uncertainty-aware recovery movement (ACTIVE -> RECOVERY -> SAFE HOLD).

States (shown in the launcher; the runner owns the transitions):

ACTIVE     every gate passed: the policy controls (unchanged behaviour).
RECOVERY   only the BALL track is temporarily unreliable (the tracker still
           predicts it, beyond the approved tracking limits), while the player's
           car, the orientation, the calibration and the frame freshness are all
           independently valid.  Conservative positioning only: left / right on
           the ground, toward a point on the own-goal side of the predicted ball.
           Never boost, jump, flip or shoot.  Holding position = all keys up.
SAFE HOLD  anything else: every key released (the existing behaviour).  The run
           ends after the approved ``sustained_loss_s`` without recovery; ACTIVE
           resumes only after ``required_ready_streak`` (5) good frames and every
           existing gate.  F10 / STOP stop immediately in every state.

What is validated and what is not
---------------------------------
* The ball prediction is the existing tracker's constant-velocity Kalman
  prediction (bsc/tracking.py, tracker_core.py); its error by prediction age is
  measured (offline replay of the real tracker on the S.C. Field recording,
  docs/handoff/GSB-TRACKING-LIMITS-INVESTIGATION.md): ``BALL_PREDICTION_P90_DIAM``.
  It is used as the uncertainty that grows with age; a prediction is never
  treated as a measurement (it only places a defensive target, widened by its
  uncertainty).
* The tracker drops a ball track after 30 missed frames (``BALL_CONFIG
  max_age``): no prediction exists beyond that.
* NOT validated by any existing data: how far on the own-goal side to stand,
  when the car counts as arrived, and how old a prediction may be for this
  coarse use.  These are ``RecoveryLimits`` and have NO default: without them
  RECOVERY never moves (it behaves as SAFE HOLD).  Nothing proposes or approves
  them yet.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

CONTROL_ACTIVE = "ACTIVE"
CONTROL_RECOVERY = "RECOVERY"
CONTROL_SAFE_HOLD = "SAFE_HOLD"

#: tracking-gate failures that mean "the ball is still predicted, only beyond the limits"
RECOVERABLE_BALL_REASONS = frozenset({"ball_predicted_too_many_frames", "ball_measurement_too_old"})
#: p90 position error of the tracker's ball prediction by predicted frames, in ball
#: diameters (real-tracker replay, run_20261205-233946; measured, not modelled)
BALL_PREDICTION_P90_DIAM: dict[int, float] = {
    1: 0.05, 2: 0.10, 3: 0.16, 4: 0.22, 5: 0.28, 6: 0.33, 8: 0.44, 10: 0.57,
    12: 0.72, 15: 0.97, 20: 1.36, 25: 1.82, 30: 2.23,
}
TRACKER_MAX_PREDICTION_FRAMES = 30   # bsc/tracking.py BALL_CONFIG["max_age"]
#: the bridge's existing grounded rule: the car's lower edge within 45 cm of the ground line
GROUNDED_MAX_CM = 45.0


def ball_prediction_p90_diam(age_frames: int) -> Optional[float]:
    """Measured p90 error for this prediction age (linear between measured ages);
    None outside the measured range (no prediction can be trusted there)."""
    if not isinstance(age_frames, int) or age_frames < 1 or age_frames > TRACKER_MAX_PREDICTION_FRAMES:
        return None
    ages = sorted(BALL_PREDICTION_P90_DIAM)
    if age_frames in BALL_PREDICTION_P90_DIAM:
        return BALL_PREDICTION_P90_DIAM[age_frames]
    lo = max(a for a in ages if a < age_frames)
    hi = min(a for a in ages if a > age_frames)
    f = (age_frames - lo) / (hi - lo)
    return BALL_PREDICTION_P90_DIAM[lo] + f * (BALL_PREDICTION_P90_DIAM[hi] - BALL_PREDICTION_P90_DIAM[lo])


@dataclass(frozen=True)
class RecoveryLimits:
    """Recovery movement parameters.  ``None`` = not validated: no movement."""

    max_prediction_age_s: Optional[float] = None   # oldest ball measurement recovery may act on
    standoff_cm: Optional[float] = None            # distance kept on the own-goal side of the prediction
    arrival_tolerance_cm: Optional[float] = None   # closer than this to the target = hold (keys up)

    def problems(self) -> list[str]:
        out = []
        for name in ("max_prediction_age_s", "standoff_cm", "arrival_tolerance_cm"):
            v = getattr(self, name)
            if v is None:
                out.append(f"{name}:not_validated")
            elif isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                out.append(f"{name}:must_be_positive")
        return out


@dataclass(frozen=True)
class RecoveryContext:
    """Everything the decision may use, all from THIS frame (or the tracker's own
    bookkeeping of the last measurement).  Built by the runner."""

    frame_fresh: bool
    calibration_verified: bool
    orientation_confirmed: bool
    defended_sign: int                     # +1: own goal on +X (right)
    player_ok: bool                        # the player track passed the tracking gate
    car_x_cm: Optional[float]
    car_bottom_cm: Optional[float]         # lower edge above the ground line
    ball_status: Optional[str]             # "predicted" for a coasting track
    ball_age_frames: Optional[int]
    ball_since_measured_s: Optional[float]
    ball_x_cm: Optional[float]             # world x of the tracker's PREDICTED centre
    cm_per_diameter: Optional[float]
    half_width_cm: float
    car_half_length_cm: float


@dataclass
class RecoveryDecision:
    action: str                            # "move" | "hold" (RECOVERY, keys up) | "release" (SAFE HOLD)
    reason: str
    steer: float = 0.0                     # screen direction: -1 left (A), +1 right (D)
    uncertainty_cm: Optional[float] = None
    target_x_cm: Optional[float] = None

    @property
    def state(self) -> str:
        return CONTROL_SAFE_HOLD if self.action == "release" else CONTROL_RECOVERY


def decide(limits: Optional[RecoveryLimits], ctx: RecoveryContext) -> RecoveryDecision:
    """The recovery decision for one frame.  Fails closed at every step."""
    if limits is None or limits.problems():
        return RecoveryDecision("release", "recovery_movement_not_validated")
    if not ctx.frame_fresh:
        return RecoveryDecision("release", "frame_not_fresh")
    if not ctx.calibration_verified:
        return RecoveryDecision("release", "calibration_not_verified")
    if not ctx.orientation_confirmed or ctx.defended_sign not in (-1, 1):
        return RecoveryDecision("release", "orientation_not_confirmed")
    if not ctx.player_ok or ctx.car_x_cm is None or not math.isfinite(ctx.car_x_cm):
        return RecoveryDecision("release", "player_localization_invalid")
    if ctx.car_bottom_cm is None or not ctx.car_bottom_cm < GROUNDED_MAX_CM:
        return RecoveryDecision("release", "car_not_grounded")
    if ctx.ball_status != "predicted" or ctx.ball_x_cm is None or ctx.ball_since_measured_s is None:
        return RecoveryDecision("release", "no_ball_prediction")
    if ctx.ball_since_measured_s > float(limits.max_prediction_age_s):
        return RecoveryDecision("release", "prediction_too_old")
    p90 = ball_prediction_p90_diam(ctx.ball_age_frames)
    if p90 is None or not ctx.cm_per_diameter:
        return RecoveryDecision("release", "prediction_too_old")
    uncertainty = p90 * float(ctx.cm_per_diameter)
    s = int(ctx.defended_sign)
    # never drive through the uncertain ball toward the own goal
    if s * (ctx.car_x_cm - ctx.ball_x_cm) <= uncertainty:
        return RecoveryDecision("hold", "car_not_on_own_goal_side", uncertainty_cm=uncertainty)
    limit = ctx.half_width_cm - ctx.car_half_length_cm
    target = ctx.ball_x_cm + s * (float(limits.standoff_cm) + uncertainty)
    target = max(-limit, min(limit, target))
    dx = target - ctx.car_x_cm
    if abs(dx) <= float(limits.arrival_tolerance_cm):
        return RecoveryDecision("hold", "at_recovery_position", uncertainty_cm=uncertainty, target_x_cm=target)
    return RecoveryDecision("move", "moving_to_recovery_position", steer=1.0 if dx > 0 else -1.0,
                            uncertainty_cm=uncertainty, target_x_cm=target)


@dataclass
class RecoveryStats:
    states: dict = field(default_factory=dict)
    reasons: dict = field(default_factory=dict)
    last: Optional[dict] = None

    def note(self, state: str, reason: str = "", decision: Any = None) -> None:
        self.states[state] = self.states.get(state, 0) + 1
        if reason:
            self.reasons[reason] = self.reasons.get(reason, 0) + 1
        if decision is not None:
            self.last = {"action": decision.action, "reason": decision.reason, "steer": decision.steer,
                         "uncertainty_cm": None if decision.uncertainty_cm is None else round(decision.uncertainty_cm, 1),
                         "target_x_cm": None if decision.target_x_cm is None else round(decision.target_x_cm, 1)}

    def summary(self) -> dict:
        return {"states": dict(self.states), "reasons": dict(self.reasons), "last": self.last}
