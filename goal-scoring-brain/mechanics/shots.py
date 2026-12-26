"""Shot mechanics layer for Action V2.

Evidence boundary
-----------------
The shipped game assets contain the official mechanic names **Jump Shot**,
**Dodge Shot**, **Critical Hit** and **Flip Reset**, and the real
``[/Script/RL2D.VehicleSettings_RL]`` values.  They do **not** contain any
``RedShot`` / ``GoldShot`` / ``PurpleShot`` class, asset or localisation
string.  The three colour names are community aliases, so this layer classifies
*geometry and action state*, never a colour label:

======================  ==========================================  =====================================
community alias         official mechanic                          official evidence (04463.bin)
======================  ==========================================  =====================================
Red / Power             Critical Strike (front / nose contact)     "Dodge when your car is very close
                                                                   to the ball to Critically Strike the
                                                                   ball."
Gold / Backwards        Dodge Shot (rear contact, dodge away)       "To perform a "Dodge Shot," dodge away
                                                                   from the ball while the rear of the
                                                                   car is making contact with the ball."
Purple / Underside      Jump Shot (wheels on ball, jump away)       "Jumping away from the ball while the
                                                                   wheels of the car are on it will perform
                                                                   a "Jump Shot.""
======================  ==========================================  =====================================

Every shot additionally requires a real Box2D car/ball manifold.  A shot is
never accepted from a label, a proximity estimate or a timer.

Physics boundary
----------------
The vendored PhysicsGym has **no** special-hit / shot-force implementation.
Pure Box2D collisions reproduce the Red/front critical strike well, because the
car really drives into the ball.  The other two shots are *separating*
contacts by definition (the official text says "dodge away from the ball" and
"jumping away from the ball"), so a pure collision cannot launch the ball.
The extracted game settings provide the missing rule set, and this layer
implements it:

* ``DodgeShotRange=200`` / ``JumpShotRange=150`` - maximum car-to-ball
  surface distance at which a shot may trigger.
* ``DodgeShotForceMinScaler=20`` / ``DodgeShotForceMaxScaler=20`` and
  ``JumpShotForceMinScaler=15`` / ``JumpShotForceMaxScaler=15`` - the shot
  force scalers (dodge is stronger than jump, matching the official text
  "The 'Dodge Shot' is very similar to the 'Jump Shot,' though with slightly
  more force.").
* ``SpeedDifferenceToCancelImpulse=700`` and ``SpeedForMaxImpulse=1800`` -
  the relative car/ball speed below which the impulse is cancelled, and the
  relative speed at which it reaches its maximum.
* ``ActionShotCancelRatio=0.75`` - the fraction of the car's own shot
  direction velocity that is cancelled when the shot fires.
* ``MaxCarHitImpulse=10`` - the native upper bound of one car hit impulse.
  The cooked assets do not define the native impulse unit, so the layer uses
  an explicit, documented cm/s calibration instead of guessing that unit.

The shot force is applied as a **collision-triggered impulse at the real
contact point**.  The ball velocity is never assigned and the ball position is
never teleported.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from project_paths import ensure_vendor_on_path

ensure_vendor_on_path()

from Box2D import b2Vec2  # noqa: E402

from mechanics.contact import CarBallContact  # noqa: E402
from mechanics.vehicle import MechanicsVehicle  # noqa: E402

# --- extracted from pak_data/04459.bin ([/Script/RL2D.VehicleSettings_RL]) ---
DODGE_SHOT_RANGE_CM = 200.0
JUMP_SHOT_RANGE_CM = 150.0
DODGE_SHOT_FORCE_SCALER = 20.0
JUMP_SHOT_FORCE_SCALER = 15.0
SPEED_DIFFERENCE_TO_CANCEL_IMPULSE_CM_S = 700.0
SPEED_FOR_MAX_IMPULSE_CM_S = 1800.0
ACTION_SHOT_CANCEL_RATIO = 0.75
MAX_CAR_HIT_IMPULSE_NATIVE = 10.0

# --- documented calibration -------------------------------------------------
# The cooked assets do not expose the native unit of the force scalers.  The
# calibration below maps one scaler unit to 60 cm/s of ball speed, which puts
# a full Dodge Shot (20) at 1200 cm/s and a full Jump Shot (15) at 900 cm/s.
# Both stay inside the extracted ball speed caps (soft 1380 / hard 2800 cm/s).
FORCE_CALIBRATION_CM_S_PER_SCALER = 60.0

SHOT_MIN_DELTA_SPEED_CM_S = 100.0
SHOT_WINDOW_STEPS = 15          # 0.5 s at 30 Hz
CONTACT_MAX_AGE_STEPS = 2
BALL_HARD_CAP_CM_S = 2800.0
SEPARATION_EPSILON_CM_S = 30.0
NOSE_HIT_VEHICLE_DAMPING = 0.10
ROOF_HIT_VEHICLE_DAMPING = 0.10
WHEEL_HIT_VEHICLE_DAMPING = 0.10


class ShotType(str, Enum):
    RED = "red"
    GOLD = "gold"
    PURPLE = "purple"


SHOT_DEFINITIONS: dict[ShotType, dict[str, Any]] = {
    ShotType.RED: {
        "alias": "Red / Power",
        "official": "Critical Strike (front / nose contact)",
        "official_evidence": (
            "Dodge when your car is very close to the ball to Critically Strike "
            "the ball."
        ),
        "range_cm": DODGE_SHOT_RANGE_CM,
        "force_scaler": DODGE_SHOT_FORCE_SCALER,
    },
    ShotType.GOLD: {
        "alias": "Gold / Backwards",
        "official": "Dodge Shot (rear contact, dodge away)",
        "official_evidence": (
            "To perform a \"Dodge Shot,\" dodge away from the ball while the rear "
            "of the car is making contact with the ball."
        ),
        "range_cm": DODGE_SHOT_RANGE_CM,
        "force_scaler": DODGE_SHOT_FORCE_SCALER,
    },
    ShotType.PURPLE: {
        "alias": "Purple / Underside",
        "official": "Jump Shot (wheels on ball, jump away)",
        "official_evidence": (
            "Jumping away from the ball while the wheels of the car are on it "
            "will perform a \"Jump Shot.\""
        ),
        "range_cm": JUMP_SHOT_RANGE_CM,
        "force_scaler": JUMP_SHOT_FORCE_SCALER,
    },
}


@dataclass
class ShotAttempt:
    team: str
    shot_type: ShotType
    activation_step: int
    action_kind: str
    action_local: tuple[float, float]
    car_pose: dict[str, float]
    ball_center: tuple[float, float]
    ball_velocity_at_activation: tuple[float, float]
    car_velocity_at_activation: tuple[float, float]
    ball_local: tuple[float, float]
    surface_distance_cm: float
    range_cm: float
    in_range: bool
    activation_contact: bool
    reasons: list[str] = field(default_factory=list)
    consumed: bool = False


@dataclass
class ShotResult:
    team: str
    shot_type: ShotType
    activation_step: int
    contact_step: int | None
    executed: bool
    success: bool
    official_mechanic: str
    official_evidence: str
    reasons: list[str]
    action_kind: str
    action_local: tuple[float, float]
    car_pose_at_activation: dict[str, float]
    ball_center_at_activation: tuple[float, float]
    surface_distance_cm: float
    range_cm: float
    contact_point_cm: tuple[float, float] | None
    contact_normal_car_to_ball: tuple[float, float] | None
    contact_zone: str | None
    contact_local_cm: tuple[float, float] | None
    car_pose_at_contact: dict[str, float] | None
    heading_at_contact_rad: float | None
    heading_at_activation_rad: float | None
    contact_delay_steps: int | None
    contact_delay_s: float | None
    ball_before_cm_s: tuple[float, float]
    ball_at_contact_cm_s: tuple[float, float] | None
    ball_after_cm_s: tuple[float, float]
    ball_speed_before_cm_s: float
    ball_speed_after_cm_s: float
    ball_speed_delta_cm_s: float
    ball_direction_after: tuple[float, float] | None
    ball_direction_after_deg: float | None
    relative_speed_cm_s: float | None
    impulse_scale: float
    impulse_ns: float
    impulse_vector_ns: tuple[float, float]
    target_normal_speed_cm_s: float
    normal_speed_at_contact_cm_s: float | None
    car_action_cancelled_cm_s: float

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["shot_type"] = self.shot_type.value
        return d


def _dot(a: tuple[float, float], b: tuple[float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _unit(v: tuple[float, float]) -> tuple[float, float]:
    n = math.hypot(v[0], v[1])
    if n < 1e-12:
        return (0.0, 0.0)
    return v[0] / n, v[1] / n


class ShotMechanicsLayer:
    """Track attempts, classify contacts and apply collision-triggered force."""

    def __init__(self, ball_radius_cm: float = 150.0):
        self.ball_radius_cm = float(ball_radius_cm)
        self.attempts: list[ShotAttempt] = []
        self.results: list[ShotResult] = []
        self.stall_events: list[dict[str, Any]] = []
        self._active: dict[str, ShotAttempt] = {}
        self._last_flip_reset_count: dict[str, int] = {}
        self._last_stall_count: dict[str, int] = {}
        self._step = 0

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self.attempts.clear()
        self.results.clear()
        self.stall_events.clear()
        self._active.clear()
        self._last_flip_reset_count.clear()
        self._last_stall_count.clear()
        self._step = 0

    def before_step(
        self,
        car: MechanicsVehicle,
        control: dict[str, Any],
        ball: Any,
        step: int,
    ) -> None:
        self._step = int(step)
        ball_center = (float(ball.position.x * 100.0), float(ball.position.y * 100.0))
        ball_vel = (float(ball.linearVelocity.x * 100.0), float(ball.linearVelocity.y * 100.0))
        surface_dist = car.ball_surface_distance(ball_center, self.ball_radius_cm)
        events = car.last_action_events

        # Flip reset / stall are emergent consequences of a real wheel contact,
        # not a separate force.  Record whatever the vehicle actually did.
        reset_count = int(car.flip_reset_count)
        stall_count = int(car.stall_count)
        if reset_count > self._last_flip_reset_count.get(car.team, 0):
            self.stall_events.append(
                {
                    "team": car.team,
                    "step": int(step),
                    "kind": "flip_reset",
                    "flip_resets": reset_count,
                    "stalls": stall_count,
                    "air_roll_active": bool(abs(float(control.get("air_roll", 0.0))) > 0.05),
                    "pos_cm": [float(car.pos[0]), float(car.pos[1])],
                }
            )
        if stall_count > self._last_stall_count.get(car.team, 0):
            self.stall_events.append(
                {
                    "team": car.team,
                    "step": int(step),
                    "kind": "stall",
                    "flip_resets": reset_count,
                    "stalls": stall_count,
                    "air_roll_active": bool(abs(float(control.get("air_roll", 0.0))) > 0.05),
                    "pos_cm": [float(car.pos[0]), float(car.pos[1])],
                }
            )
        self._last_flip_reset_count[car.team] = reset_count
        self._last_stall_count[car.team] = stall_count

        if car.team in self._active:
            prior = self._active[car.team]
            if int(step) - prior.activation_step > SHOT_WINDOW_STEPS:
                self._finalize(prior, None, None, None, reason="window_expired")

        flip_local = control.get("flip_dir", (0.0, 0.0))
        try:
            flip_x, flip_y = float(flip_local[0]), float(flip_local[1])
        except Exception:  # pragma: no cover - defensive
            flip_x, flip_y = 0.0, 0.0
        has_direction = abs(flip_x) + abs(flip_y) > 1e-9

        if "dodge" in events:
            local_dir = _unit(car.last_dodge_local_dir)
            to_ball = (ball_center[0] - car.pos[0], ball_center[1] - car.pos[1])
            ball_local = (_dot(to_ball, car.forward), _dot(to_ball, car.up))
            ball_local_unit = _unit(ball_local)
            approach = _dot(local_dir, ball_local_unit)
            toward_ball = ball_local[0] > 35.0 and approach > 0.35
            away_from_ball = ball_local[0] < -35.0 and approach < -0.35
            shot_type = ShotType.RED if toward_ball else ShotType.GOLD
            in_range = surface_dist <= DODGE_SHOT_RANGE_CM
            attempt = ShotAttempt(
                team=car.team,
                shot_type=shot_type,
                activation_step=int(step),
                action_kind="dodge",
                action_local=local_dir,
                car_pose=self._pose(car),
                ball_center=ball_center,
                ball_velocity_at_activation=ball_vel,
                car_velocity_at_activation=(float(car.vel[0]), float(car.vel[1])),
                ball_local=ball_local,
                surface_distance_cm=float(surface_dist),
                range_cm=DODGE_SHOT_RANGE_CM,
                in_range=bool(in_range),
                activation_contact=bool(surface_dist <= 20.0),
            )
            if not (toward_ball or away_from_ball):
                attempt.reasons.append("dodge_geometry_not_red_or_gold")
            if not in_range:
                attempt.reasons.append("out_of_dodge_shot_range")
            self._replace_active(attempt)
        elif (
            "ground_jump" in events
            or "coyote_jump" in events
            or "air_jump" in events
            or "double_jump" in events
        ) and not has_direction:
            to_ball = (ball_center[0] - car.pos[0], ball_center[1] - car.pos[1])
            ball_local = (_dot(to_ball, car.forward), _dot(to_ball, car.up))
            in_range = surface_dist <= JUMP_SHOT_RANGE_CM
            attempt = ShotAttempt(
                team=car.team,
                shot_type=ShotType.PURPLE,
                activation_step=int(step),
                action_kind="jump",
                action_local=(0.0, 0.0),
                car_pose=self._pose(car),
                ball_center=ball_center,
                ball_velocity_at_activation=ball_vel,
                car_velocity_at_activation=(float(car.vel[0]), float(car.vel[1])),
                ball_local=ball_local,
                surface_distance_cm=float(surface_dist),
                range_cm=JUMP_SHOT_RANGE_CM,
                in_range=bool(in_range),
                activation_contact=bool(surface_dist <= 20.0),
                reasons=[] if in_range else ["out_of_jump_shot_range"],
            )
            self._replace_active(attempt)

    def after_step(
        self,
        car: MechanicsVehicle,
        contacts: list[CarBallContact],
        ball: Any,
        step: int,
    ) -> list[ShotResult]:
        self._step = int(step)
        attempt = self._active.get(car.team)
        if attempt is None or attempt.consumed:
            return []
        contact = next((c for c in contacts if c.team == car.team), None)
        if contact is None:
            return []
        if int(step) - int(contact.step) > CONTACT_MAX_AGE_STEPS:
            return []
        if not attempt.in_range:
            result = self._finalize(
                attempt, contact, ball, None, reason="out_of_range", car=car
            )
            return [result] if result else []

        contact_point = self._usable_contact_point(contact)
        zone, local_point = self._zone(car, contact_point)
        reasons: list[str] = []
        if attempt.shot_type is ShotType.RED:
            if zone != "nose":
                reasons.append(f"expected_nose_contact_got_{zone}")
            if _dot(attempt.action_local, _unit(attempt.ball_local)) <= 0.35:
                reasons.append("dodge_not_toward_ball")
        elif attempt.shot_type is ShotType.GOLD:
            if zone != "rear":
                reasons.append(f"expected_rear_contact_got_{zone}")
            if _dot(attempt.action_local, _unit(attempt.ball_local)) >= -0.35:
                reasons.append("dodge_not_away_from_ball")
        else:
            # Jump Shot: "Jumping away from the ball while the wheels of the
            # car are on it".  The jump axis must carry the car away from the
            # ball, and the contact must be through the wheels.
            if zone not in {"wheels", "underside"}:
                reasons.append(f"expected_wheels_contact_got_{zone}")
            # The jump axis must carry the car away from the ball.  Both
            # vectors are compared in the car's own frame.
            fx, fy = car.forward
            ux, uy = car.up
            axis = car.jump_axis
            jump_local = (
                axis[0] * fx + axis[1] * fy,
                axis[0] * ux + axis[1] * uy,
            )
            if _dot(_unit(jump_local), _unit(attempt.ball_local)) > -0.20:
                reasons.append("jump_must_be_away_from_the_ball")
        if "dodge_geometry_not_red_or_gold" in attempt.reasons:
            reasons.append("dodge_geometry_not_red_or_gold")

        if reasons:
            result = self._finalize(
                attempt,
                contact,
                ball,
                local_point,
                reason="; ".join(reasons),
                zone=zone,
                contact_point=contact_point,
                car=car,
            )
            return [result] if result else []

        normal = _unit(contact.normal)
        car_vel = attempt.car_velocity_at_activation
        ball_v_before = attempt.ball_velocity_at_activation
        definition = SHOT_DEFINITIONS[attempt.shot_type]
        range_factor = max(
            0.0, 1.0 - 0.4 * (attempt.surface_distance_cm / attempt.range_cm)
        )
        scaler = float(definition["force_scaler"])

        # Closing speed along the contact normal, measured from the pre-step
        # velocities: positive means the car is driving into the ball,
        # negative means the car is separating from it.
        closing_speed = _dot(car_vel, normal) - _dot(ball_v_before, normal)
        separating = closing_speed < -SEPARATION_EPSILON_CM_S
        relative_speed = abs(closing_speed)
        impulse_scale = 1.0
        if attempt.shot_type is ShotType.RED:
            # Critical strike: the car drives into the ball, so the physical
            # Box2D collision already supplies most of the momentum.
            if closing_speed <= 0.0:
                result = self._finalize(
                    attempt,
                    contact,
                    ball,
                    local_point,
                    reason="critical_strike_requires_closing_contact",
                    zone=zone,
                    contact_point=contact_point,
                    car=car,
                    relative_speed=relative_speed,
                )
                return [result] if result else []
            # The native car-hit impulse family (MaxCarHitImpulse /
            # SpeedForMaxImpulse / SpeedDifferenceToCancelImpulse) is
            # cancelled below the extracted speed difference and ramps to full
            # strength at SpeedForMaxImpulse.
            if relative_speed < SPEED_DIFFERENCE_TO_CANCEL_IMPULSE_CM_S:
                result = self._finalize(
                    attempt,
                    contact,
                    ball,
                    local_point,
                    reason="impulse_cancelled_low_relative_speed",
                    zone=zone,
                    contact_point=contact_point,
                    car=car,
                    relative_speed=relative_speed,
                )
                return [result] if result else []
            span = (
                SPEED_FOR_MAX_IMPULSE_CM_S
                - SPEED_DIFFERENCE_TO_CANCEL_IMPULSE_CM_S
            )
            impulse_scale = min(
                1.0,
                max(
                    0.0,
                    (relative_speed - SPEED_DIFFERENCE_TO_CANCEL_IMPULSE_CM_S)
                    / span,
                ),
            )
            target = (
                scaler
                * FORCE_CALIBRATION_CM_S_PER_SCALER
                * range_factor
                * (1.0 + 0.25 * impulse_scale)
            )
        else:
            # Dodge Shot / Jump Shot are *separating* contacts by definition
            # ("dodge away from the ball", "jumping away from the ball"), so
            # the shot force comes from the extracted force scaler rather than
            # from a closing collision.  The extracted min/max scalers are
            # equal for both shots (20/20 and 15/15), so the force is
            # constant and only the distance range attenuates it.
            if not separating:
                result = self._finalize(
                    attempt,
                    contact,
                    ball,
                    local_point,
                    reason="shot_requires_separating_contact",
                    zone=zone,
                    contact_point=contact_point,
                    car=car,
                    relative_speed=relative_speed,
                )
                return [result] if result else []
            target = scaler * FORCE_CALIBRATION_CM_S_PER_SCALER * range_factor

        # The ball velocity *after* the Box2D step already contains the
        # physical collision response.  The shot impulse only tops the ball
        # up to the extracted shot speed when the collision was not enough.
        ball_v_now = (
            float(ball.linearVelocity.x * 100.0),
            float(ball.linearVelocity.y * 100.0),
        )
        normal_speed_before = _dot(ball_v_now, normal)
        impulse = (0.0, 0.0)
        impulse_ns = 0.0
        if normal_speed_before < target:
            mass = float(getattr(ball, "mass", 0.0))
            if mass <= 0.0:
                mass = math.pi * (self.ball_radius_cm / 100.0) ** 2 * 0.005
            gain = min(target - normal_speed_before, BALL_HARD_CAP_CM_S)
            impulse_ns = mass * gain / 100.0
            impulse = (normal[0] * impulse_ns, normal[1] * impulse_ns)
            point_m = b2Vec2(contact_point[0] / 100.0, contact_point[1] / 100.0)
            ball.ApplyLinearImpulse(b2Vec2(impulse[0], impulse[1]), point_m, True)
            ball.awake = True

        # ActionShotCancelRatio: the car loses most of its velocity along the
        # shot direction, i.e. the momentum really does leave the car.
        car_component = _dot(car_vel, normal)
        cancelled = ACTION_SHOT_CANCEL_RATIO * car_component
        if abs(cancelled) > 1e-9:
            car.vel[0] -= normal[0] * cancelled
            car.vel[1] -= normal[1] * cancelled
            car.body.linearVelocity = (
                car.vel[0] / 100.0,
                car.vel[1] / 100.0,
            )

        # NoseHit/RoofHit/WheelHitVehicleDampingScalar: the car keeps only a
        # tenth of the speed it had along the hit normal.
        damping = {
            "nose": NOSE_HIT_VEHICLE_DAMPING,
            "roof": ROOF_HIT_VEHICLE_DAMPING,
            "wheels": WHEEL_HIT_VEHICLE_DAMPING,
            "underside": WHEEL_HIT_VEHICLE_DAMPING,
        }.get(zone or "", 0.0)
        if damping > 0.0:
            car.vel[0] *= 1.0 - damping
            car.vel[1] *= 1.0 - damping
            car.body.linearVelocity = (
                car.vel[0] / 100.0,
                car.vel[1] / 100.0,
            )

        result = self._finalize(
            attempt,
            contact,
            ball,
            local_point,
            reason="ok",
            zone=zone,
            contact_point=contact_point,
            car=car,
            impulse_ns=impulse_ns,
            impulse_vector=impulse,
            target_normal_speed=target,
            normal_speed_before=normal_speed_before,
            relative_speed=relative_speed,
            impulse_scale=impulse_scale,
            car_action_cancelled=cancelled,
        )
        return [result] if result else []

    def flush(self, step: int | None = None) -> list[ShotResult]:
        """Finalize attempts that never produced a contact (test/report use)."""
        out = []
        for team in list(self._active):
            attempt = self._active[team]
            out.append(self._finalize(attempt, None, None, None, reason="no_contact"))
        self._active.clear()
        return [r for r in out if r is not None]

    def refresh_after_caps(self, ball: Any, results: list[ShotResult]) -> None:
        """Re-read the ball speed after the environment applied the speed caps.

        The impulse is applied before the caps so that the caps, not the shot,
        define the final speed.  The recorded numbers must describe the state
        that the rest of the simulator actually sees.
        """
        vx = float(ball.linearVelocity.x * 100.0)
        vy = float(ball.linearVelocity.y * 100.0)
        speed = math.hypot(vx, vy)
        for result in results:
            result.ball_after_cm_s = (vx, vy)
            result.ball_speed_after_cm_s = float(speed)
            result.ball_speed_delta_cm_s = float(speed - result.ball_speed_before_cm_s)
            if speed > 1e-9:
                result.ball_direction_after = (vx / speed, vy / speed)
                result.ball_direction_after_deg = math.degrees(
                    math.atan2(vy, vx)
                )
            if result.executed:
                normal = result.contact_normal_car_to_ball
                direction_ok = True
                if normal is not None and speed > 1e-9:
                    direction_ok = (
                        vx * normal[0] + vy * normal[1] > 0.15 * speed
                    )
                result.success = bool(
                    result.ball_speed_delta_cm_s >= SHOT_MIN_DELTA_SPEED_CM_S
                    and direction_ok
                )
                if not result.success:
                    if result.ball_speed_delta_cm_s < SHOT_MIN_DELTA_SPEED_CM_S:
                        if "ball_speed_delta_too_small" not in result.reasons:
                            result.reasons.append("ball_speed_delta_too_small")
                    if not direction_ok:
                        if "ball_direction_not_away_from_car" not in result.reasons:
                            result.reasons.append("ball_direction_not_away_from_car")

    # ------------------------------------------------------------------
    def _replace_active(self, attempt: ShotAttempt) -> None:
        prior = self._active.get(attempt.team)
        if prior is not None and not prior.consumed:
            self._finalize(prior, None, None, None, reason="superseded")
        self.attempts.append(attempt)
        self._active[attempt.team] = attempt

    def _pose(self, car: MechanicsVehicle) -> dict[str, float]:
        x, y, angle = car.to_cm()
        return {
            "x_cm": float(x),
            "y_cm": float(y),
            "logical_angle_rad": float(angle),
            "body_angle_rad": float(car.angle),
            "vx_cm_s": float(car.vel[0]),
            "vy_cm_s": float(car.vel[1]),
            "angular_velocity_rad_s": float(car.angvel),
            "jumps_used": int(car.jumps_used),
            "grounded": bool(car.grounded),
        }

    def _zone(
        self, car: MechanicsVehicle, point: tuple[float, float]
    ) -> tuple[str, tuple[float, float]]:
        dx_world = point[0] - car.to_cm()[0]
        dy_world = point[1] - car.to_cm()[1]
        fwd = car.forward
        up = car.up
        local = (_dot((dx_world, dy_world), fwd), _dot((dx_world, dy_world), up))
        lx, ly = local
        half = float(car.half_len)
        top = float(car.top)
        bottom = float(car.bottom)
        # A rotated car can bring a rear/nose corner well outside the
        # unrotated body height.  The long-axis test identifies the end; a
        # generous cross-axis tolerance covers the contact point projected
        # onto the ball surface.
        if lx >= half * 0.45 and abs(ly) <= top + 60.0:
            return "nose", local
        if lx <= -half * 0.45 and abs(ly) <= top + 60.0:
            return "rear", local
        if ly <= -bottom * 0.15 and abs(lx) <= half + 15.0:
            return "wheels", local
        if ly >= top * 0.35 and abs(lx) <= half + 15.0:
            return "roof", local
        return "side", local

    def usable_contact_point(self, contact: CarBallContact) -> tuple[float, float]:
        """Return a point on the ball near the car, not the ball centre.

        pybox2d 2.3.10 can expose a zero ``worldManifold.points[0]`` during a
        callback.  The listener then falls back to the ball centre.  Using the
        centre would put a nose contact at the wrong local coordinate and make
        every shot look like a body-side hit.  The geometric point on the ball
        along the real contact normal is exact for the circle side and keeps
        the classification tied to the real manifold normal.
        """
        px, py = contact.point
        bx, by = contact.ball_x_cm, contact.ball_y_cm
        distance = math.hypot(px - bx, py - by)
        if distance < 5.0 or distance > self.ball_radius_cm + 20.0:
            return (
                bx - contact.normal_x * self.ball_radius_cm,
                by - contact.normal_y * self.ball_radius_cm,
            )
        return px, py

    def _usable_contact_point(self, contact: CarBallContact) -> tuple[float, float]:
        return self.usable_contact_point(contact)

    def _finalize(
        self,
        attempt: ShotAttempt,
        contact: CarBallContact | None,
        ball: Any,
        local_point: tuple[float, float] | None,
        *,
        reason: str,
        zone: str | None = None,
        contact_point: tuple[float, float] | None = None,
        car: MechanicsVehicle | None = None,
        impulse_ns: float = 0.0,
        impulse_vector: tuple[float, float] = (0.0, 0.0),
        target_normal_speed: float = 0.0,
        normal_speed_before: float | None = None,
        relative_speed: float | None = None,
        impulse_scale: float = 0.0,
        car_action_cancelled: float = 0.0,
    ) -> ShotResult | None:
        if attempt.consumed:
            return None
        attempt.consumed = True
        self._active.pop(attempt.team, None)

        ball_before = attempt.ball_velocity_at_activation
        ball_at_contact = None
        ball_after = ball_before
        if contact is not None:
            ball_at_contact = (contact.ball_vx_cm_s, contact.ball_vy_cm_s)
        if ball is not None:
            ball_after = (
                float(ball.linearVelocity.x * 100.0),
                float(ball.linearVelocity.y * 100.0),
            )
        before_speed = math.hypot(*ball_before)
        after_speed = math.hypot(*ball_after)
        delta = after_speed - before_speed
        reasons = list(attempt.reasons)
        if reason != "ok":
            reasons.append(reason)
        normal = _unit(contact.normal) if contact is not None else None
        direction = None
        direction_deg = None
        if after_speed > 1e-9:
            direction = (ball_after[0] / after_speed, ball_after[1] / after_speed)
            direction_deg = math.degrees(math.atan2(direction[1], direction[0]))
        direction_ok = True
        if normal is not None and after_speed > 1e-9:
            direction_ok = _dot(ball_after, normal) > 0.15 * after_speed
        success = (
            reason == "ok"
            and contact is not None
            and zone is not None
            and delta >= SHOT_MIN_DELTA_SPEED_CM_S
            and direction_ok
        )
        if not success and reason == "ok":
            if delta < SHOT_MIN_DELTA_SPEED_CM_S:
                reasons.append("ball_speed_delta_too_small")
            if not direction_ok:
                reasons.append("ball_direction_not_away_from_car")

        definition = SHOT_DEFINITIONS[attempt.shot_type]
        car_pose_at_contact = self._pose(car) if car is not None else None
        heading_at_contact = None
        if car is not None:
            heading_at_contact = float(car.logical_angle)
        result = ShotResult(
            team=attempt.team,
            shot_type=attempt.shot_type,
            activation_step=attempt.activation_step,
            contact_step=None if contact is None else int(contact.step),
            executed=bool(contact is not None and reason == "ok"),
            success=bool(success),
            official_mechanic=definition["official"],
            official_evidence=definition["official_evidence"],
            reasons=reasons,
            action_kind=attempt.action_kind,
            action_local=attempt.action_local,
            car_pose_at_activation=attempt.car_pose,
            ball_center_at_activation=attempt.ball_center,
            surface_distance_cm=attempt.surface_distance_cm,
            range_cm=attempt.range_cm,
            contact_point_cm=contact_point,
            contact_normal_car_to_ball=normal,
            contact_zone=zone,
            contact_local_cm=local_point,
            car_pose_at_contact=car_pose_at_contact,
            heading_at_contact_rad=heading_at_contact,
            heading_at_activation_rad=float(
                attempt.car_pose.get("logical_angle_rad", 0.0)
            ),
            contact_delay_steps=(
                None
                if contact is None
                else int(contact.step) - int(attempt.activation_step)
            ),
            contact_delay_s=(
                None
                if contact is None
                else (int(contact.step) - int(attempt.activation_step)) / 30.0
            ),
            ball_before_cm_s=ball_before,
            ball_at_contact_cm_s=ball_at_contact,
            ball_after_cm_s=ball_after,
            ball_speed_before_cm_s=float(before_speed),
            ball_speed_after_cm_s=float(after_speed),
            ball_speed_delta_cm_s=float(delta),
            ball_direction_after=direction,
            ball_direction_after_deg=direction_deg,
            relative_speed_cm_s=relative_speed,
            impulse_scale=float(impulse_scale),
            impulse_ns=float(impulse_ns),
            impulse_vector_ns=tuple(impulse_vector),
            target_normal_speed_cm_s=float(target_normal_speed),
            normal_speed_at_contact_cm_s=normal_speed_before,
            car_action_cancelled_cm_s=float(car_action_cancelled),
        )
        self.results.append(result)
        return result

    # ------------------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        by_type: dict[str, dict[str, Any]] = {}
        for shot_type in ShotType:
            rows = [r for r in self.results if r.shot_type is shot_type]
            successes = sum(1 for r in rows if r.success)
            executed = sum(1 for r in rows if r.executed)
            by_type[shot_type.value] = {
                "alias": SHOT_DEFINITIONS[shot_type]["alias"],
                "official": SHOT_DEFINITIONS[shot_type]["official"],
                "official_evidence": SHOT_DEFINITIONS[shot_type]["official_evidence"],
                "range_cm": SHOT_DEFINITIONS[shot_type]["range_cm"],
                "force_scaler": SHOT_DEFINITIONS[shot_type]["force_scaler"],
                "attempts": len(rows),
                "executed": executed,
                "successes": successes,
                "success_rate": (successes / len(rows)) if rows else 0.0,
                "mean_ball_speed_after_cm_s": (
                    sum(r.ball_speed_after_cm_s for r in rows) / len(rows)
                    if rows
                    else 0.0
                ),
                "mean_ball_speed_delta_cm_s": (
                    sum(r.ball_speed_delta_cm_s for r in rows) / len(rows)
                    if rows
                    else 0.0
                ),
            }
        return {
            "by_type": by_type,
            "attempts": len(self.results),
            "successes": sum(1 for r in self.results if r.success),
            "stall_events": len(self.stall_events),
            "force_model": {
                "kind": "collision-triggered linear impulse at the real contact point",
                "calibration_cm_s_per_scaler": FORCE_CALIBRATION_CM_S_PER_SCALER,
                "cancel_below_relative_speed_cm_s": SPEED_DIFFERENCE_TO_CANCEL_IMPULSE_CM_S,
                "max_impulse_at_relative_speed_cm_s": SPEED_FOR_MAX_IMPULSE_CM_S,
                "action_shot_cancel_ratio": ACTION_SHOT_CANCEL_RATIO,
                "note": "no direct ball velocity assignment, no ball teleport",
            },
        }
