"""Game rules extracted from the RL Sideswipe 1.12.5 native code (2026-12-15).

Source and evidence: game-reverse-engineering/03-notes/claude-findings-2026-12-15.md
(VehicleSettings_RL constructor 0x38c37b8, ball-hit 0x38cb7d0, dodge 0x38c8ec0,
action shot 0x38c9fd4, boost 0x38c86d0, CanJump 0x38c9e38, CanDodge 0x38ca624;
Ghidra 12.2).  Impulses are Box2D velocity changes in m/s -> x100 = cm/s.

``GameShotLayer`` replaces ``mechanics.shots.ShotMechanicsLayer`` when an env
turns the game rules on (``ActionV2Env.set_game_rules(True)``); the default
(off) leaves every env exactly as before.  It has the same interface:
reset / before_step / after_step / refresh_after_caps / usable_contact_point.

Rules
-----
* Action shots (at the moment the action executes, no speed condition):
  Dodge Shot - a dodge with the ball BEHIND the car (probe along -nose, gap
  <= 200 cm): ball dv = dir x 2000 cm/s + 0.75 x the opposing ball speed;
  Jump Shot - a ground jump with the ball UNDER the car (probe along -up, gap
  <= 150 cm): dv = dir x 1500 + cancel.  dir = car centre -> ball centre.
* Ball hits (on a new car/ball contact), zone by the contact normal:
  nose (<= 40 deg from the nose): dv = nose x lerp(200, 350, s),
  s = clamp(|v_car - v_ball| / 3000); during a dodge (<= 0.75 s, once per
  dodge) + nose x 35 x (0.75 - t / 0.75); t <= 0.15 s = Critical Hit;
  tail (<= 40 deg from the tail): -nose x lerp(200, 350, s);
  roof (<= 50 deg from up): up x lerp(0, 350, s), on the ground + a dribble
  pop up x lerp(0, 200, forward gap / 170);
  wheels (<= 50 deg from down): up x lerp(-10, -50, s); ball within 80 cm of
  the car centre (lateral) -> Ball Reset: boost +400/s.
  + within 0.4 s of a jump: normal x 85; car grounded: up x 150.
  The car gets -dv x 0.1 (vehicle damping), at most every 0.35 s.
* Inputs: a jump press < 0.075 s after the last jump is ignored; a dodge press
  < 0.3 s after the last dodge is ignored; no boost < 0.1 s after a dodge;
  the dodge direction = 0.5 stick + 0.5 nose (the stick if within 30 deg).
* Boost: burn 40/s, surface refill 45/s (VehicleParams).
"""

from __future__ import annotations

import math
from typing import Any

from mechanics.shots import CONTACT_MAX_AGE_STEPS, ShotResult, ShotType

DT = 1.0 / 30.0

DODGE_SHOT_RANGE_CM = 200.0
JUMP_SHOT_RANGE_CM = 150.0
DODGE_SHOT_DV = 2000.0
JUMP_SHOT_DV = 1500.0
ACTION_SHOT_CANCEL = 0.75
CAR_HALF_LENGTH_CM = 85.0
CAR_HALF_HEIGHT_CM = 30.0

NOSE_ANGLE_DEG = 40.0          # 180 - NoseCollisionAngleLimit 140
ROOF_ANGLE_DEG = 50.0          # RoofHitAngleLimit
NOSE_DV = (200.0, 350.0)       # Min/MaxNoseHitImpulse 2.0 / 3.5
ROOF_DV = (0.0, 350.0)
WHEELS_DV = (-10.0, -50.0)
HIT_SPEED_RATIO_CM_S = 3000.0  # BallHitVelocityDiffRatio
DODGE_HIT_DV = 35.0            # DodgeHitImpulse 0.35
DODGE_HIT_ACTIVE_S = 0.75
CRITICAL_CUTOFF_S = 0.15
DRIBBLE_DV = (0.0, 200.0)      # ini Min/MaxGroundDribbleImpulse 0 / 2
DRIBBLE_DIST_CM = 170.0        # ini GroundDribbleForwardDistanceLimit
BALL_RESET_DIST_CM = 80.0
BALL_RESET_REGEN = 400.0
JUMP_HIT_DV = 85.0             # ini JumpHitImpulse 0.85
JUMP_HIT_ACTIVE_S = 0.4
GROUNDED_HIT_UP_DV = 150.0     # ini GroundedHitUpImpulseScaler 1.5
CAR_DAMPING = 0.1
# per-hit vehicle damping (ini + constructor): nose 0.1, tail 0, roof 0.1, wheels 0.1,
# jump hit 0, pop-up (grounded) 0, dodge hit 15
DAMP = {'nose': 0.1, 'rear': 0.0, 'roof': 0.1, 'wheels': 0.1, 'jump': 0.0, 'popup': 0.0, 'dodge': 15.0}
NOSE_CURVE_MIN_SPEED = 10.0      # NoseHitModifierForVelocity: 0 below 10, 1 above
ACTION_CANCEL_CAP_CM_S = 1000.0  # the opposing speed term is capped at 10 m/s
COUNTER_IMPULSE_BUFFER_S = 0.35

JUMP_GAP_S = 0.075
DODGE_GAP_S = 0.3
NO_BOOST_AFTER_DODGE_S = 0.1
DODGE_INPUT_RATIO = 0.5
FAVOR_INPUT_ANGLE_DEG = 30.0

BOOST_BURN = 40.0
BOOST_REGEN = 45.0


def _unit(x: float, y: float) -> tuple[float, float]:
    n = math.hypot(x, y)
    return (x / n, y / n) if n > 1e-9 else (0.0, 0.0)


def _angle_deg(a: tuple[float, float], b: tuple[float, float]) -> float:
    d = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1]))
    return math.degrees(math.acos(d))


def _lerp(lo_hi: tuple[float, float], s: float) -> float:
    return lo_hi[0] + (lo_hi[1] - lo_hi[0]) * s


def _ball_add(ball: Any, dvx: float, dvy: float) -> None:
    from Box2D import b2Vec2

    v = ball.linearVelocity
    ball.linearVelocity = b2Vec2(float(v.x) + dvx / 100.0, float(v.y) + dvy / 100.0)
    ball.awake = True


def _ball_v(ball: Any) -> tuple[float, float]:
    v = ball.linearVelocity
    return float(v.x) * 100.0, float(v.y) * 100.0


def _result(team: str, kind: ShotType, step: int, mech: str, ball_before, car, dv, zone) -> ShotResult:
    sp = math.hypot(*ball_before)
    pose = {"x": float(car.pos[0]), "y": float(car.pos[1]), "angle": float(getattr(car, "angle", 0.0))}
    return ShotResult(
        team=team, shot_type=kind, activation_step=int(step), contact_step=int(step), executed=True,
        success=True, official_mechanic=mech, official_evidence="libUE4.so 1.12.5 (Ghidra)", reasons=[],
        action_kind=mech, action_local=(0.0, 0.0), car_pose_at_activation=pose,
        ball_center_at_activation=(0.0, 0.0), surface_distance_cm=0.0, range_cm=0.0,
        contact_point_cm=None, contact_normal_car_to_ball=_unit(*dv), contact_zone=zone,
        contact_local_cm=None, car_pose_at_contact=pose, heading_at_contact_rad=None,
        heading_at_activation_rad=None, contact_delay_steps=0, contact_delay_s=0.0,
        ball_before_cm_s=tuple(ball_before), ball_at_contact_cm_s=tuple(ball_before),
        ball_after_cm_s=tuple(ball_before), ball_speed_before_cm_s=sp, ball_speed_after_cm_s=sp,
        ball_speed_delta_cm_s=0.0, ball_direction_after=None, ball_direction_after_deg=None,
        relative_speed_cm_s=None, impulse_scale=1.0, impulse_ns=math.hypot(*dv),
        impulse_vector_ns=tuple(dv), target_normal_speed_cm_s=math.hypot(*dv),
        normal_speed_at_contact_cm_s=None, car_action_cancelled_cm_s=0.0,
    )


class GameShotLayer:
    """The game's action shots, ball hits and input rules (see the module doc)."""

    def __init__(self, ball_radius_cm: float = 150.0):
        self.ball_r = float(ball_radius_cm)
        self.reset()

    def reset(self) -> None:
        self.t = {"blue": 0.0, "orange": 0.0}
        self.last_jump = {"blue": -9.0, "orange": -9.0}
        self.last_dodge = {"blue": -9.0, "orange": -9.0}
        self.dodge_hit_used = {"blue": True, "orange": True}
        self.last_counter = {"blue": -9.0, "orange": -9.0}
        self.criticals = {"blue": 0, "orange": 0}
        self.dodge_shots = {"blue": 0, "orange": 0}
        self.jump_shots = {"blue": 0, "orange": 0}
        self.ball_resets = {"blue": 0, "orange": 0}

    # ---------------------------------------------------------------- inputs
    def filter_control(self, car: Any, control: dict, prev_jump: bool) -> dict:
        """The game's input rules, applied before the car sees the control."""
        team = car.team
        t = self.t[team]
        c = dict(control)
        pressed = bool(c.get("jump")) and not prev_jump
        if pressed:
            airborne = not bool(car.grounded)
            fd = c.get("flip_dir", (0.0, 0.0)) or (0.0, 0.0)
            dodge_like = airborne and int(car.jumps_used) <= 1 and (abs(fd[0]) + abs(fd[1]) > 1e-9
                                                                   or c.get("stick") is not None)
            if dodge_like and t - self.last_dodge[team] < DODGE_GAP_S:
                c["jump"] = False
            elif t - self.last_jump[team] < JUMP_GAP_S:
                c["jump"] = False
            elif dodge_like:
                lx, ly = float(fd[0]), float(fd[1])
                if abs(lx) + abs(ly) > 1e-9 and _angle_deg(_unit(lx, ly), (1.0, 0.0)) >= FAVOR_INPUT_ANGLE_DEG:
                    bx = DODGE_INPUT_RATIO * _unit(lx, ly)[0] + (1.0 - DODGE_INPUT_RATIO)
                    by = DODGE_INPUT_RATIO * _unit(lx, ly)[1]
                    if math.hypot(bx, by) >= 1e-3:
                        n = math.hypot(lx, ly)
                        ux, uy = _unit(bx, by)
                        c["flip_dir"] = (ux * n, uy * n)
        if c.get("boost") and t - self.last_dodge[team] < NO_BOOST_AFTER_DODGE_S:
            c["boost"] = False
        return c

    # ------------------------------------------------------------ the layer
    def before_step(self, car: Any, control: dict, ball: Any, step: int):
        """Called right after car.pre_step: action events of this step."""
        team = car.team
        self.t[team] += DT
        ev = getattr(car, "last_action_events", {}) or {}
        out = []
        if ev.get("dodge"):
            self.last_dodge[team] = self.t[team]
            self.dodge_hit_used[team] = False
            r = self._action_shot(car, ball, step, back=True)
            if r:
                out.append(r)
        if ev.get("ground_jump") or ev.get("coyote_jump") or ev.get("air_jump") or ev.get("double_jump"):
            self.last_jump[team] = self.t[team]
            # the game's jump function (0x38c80b0) runs the Jump Shot probe on every jump
            r = self._action_shot(car, ball, step, back=False)
            if r:
                out.append(r)
        self._pending = getattr(self, "_pending", [])
        self._pending.extend(out)
        return None

    def _action_shot(self, car: Any, ball: Any, step: int, back: bool):
        cx, cy = float(car.pos[0]), float(car.pos[1])
        bx, by = float(ball.position.x) * 100.0, float(ball.position.y) * 100.0
        fx, fy = car.forward
        ux, uy = car.up
        ax, ay = (-fx, -fy) if back else (-ux, -uy)
        half = CAR_HALF_LENGTH_CM if back else CAR_HALF_HEIGHT_CM
        side = CAR_HALF_HEIGHT_CM if back else CAR_HALF_LENGTH_CM
        rx, ry = bx - cx, by - cy
        along = rx * ax + ry * ay
        lateral = abs(rx * (-ay) + ry * ax)
        if along <= 0.0 or lateral > self.ball_r + side:
            return None
        gap = along - half - math.sqrt(max(0.0, self.ball_r ** 2 - max(0.0, lateral - side) ** 2))
        rng = DODGE_SHOT_RANGE_CM if back else JUMP_SHOT_RANGE_CM
        if gap > rng:
            return None
        dx, dy = _unit(rx, ry)
        v = _ball_v(ball)
        opposing = min(ACTION_CANCEL_CAP_CM_S, max(0.0, -(v[0] * dx + v[1] * dy)))
        mag = (DODGE_SHOT_DV if back else JUMP_SHOT_DV) + ACTION_SHOT_CANCEL * opposing
        _ball_add(ball, dx * mag, dy * mag)
        if back:
            self.dodge_shots[car.team] += 1
            kind, mech = ShotType.GOLD, "Dodge Shot"
        else:
            self.jump_shots[car.team] += 1
            kind, mech = ShotType.PURPLE, "Jump Shot"
        return _result(car.team, kind, step, mech, v, car, (dx * mag, dy * mag), "rear" if back else "wheels")

    def after_step(self, car: Any, contacts: list, ball: Any, step: int) -> list:
        team = car.team
        out = [r for r in getattr(self, "_pending", []) if r.team == team]
        self._pending = [r for r in getattr(self, "_pending", []) if r.team != team]
        contact = next((c for c in contacts if c.team == team), None)
        if contact is None or int(step) - int(contact.step) > CONTACT_MAX_AGE_STEPS:
            return out
        t = self.t[team]
        n = _unit(float(contact.normal_x), float(contact.normal_y))   # car -> ball
        fwd = tuple(car.forward)
        up = tuple(car.up)
        car_speed = math.hypot(contact.car_vx_cm_s, contact.car_vy_cm_s)   # the CAR speed (0x38cb7d0)
        s = max(0.0, min(1.0, car_speed / HIT_SPEED_RATIO_CM_S))
        curve = 1.0 if car_speed > NOSE_CURVE_MIN_SPEED else 0.0
        dvx = dvy = 0.0
        cvx = cvy = 0.0      # the car's counter impulse (per-type damping)
        zone = "side"
        new = bool(getattr(contact, "is_new", True))
        crit = False
        if _angle_deg(n, fwd) <= NOSE_ANGLE_DEG:
            zone = "nose"
            if new:
                m = _lerp(NOSE_DV, s) * curve
                dvx += fwd[0] * m
                dvy += fwd[1] * m
                cvx += fwd[0] * m * DAMP['nose']
                cvy += fwd[1] * m * DAMP['nose']
            td = t - self.last_dodge[team]
            if not self.dodge_hit_used[team] and td <= DODGE_HIT_ACTIVE_S:
                self.dodge_hit_used[team] = True
                k = DODGE_HIT_DV * max(0.0, DODGE_HIT_ACTIVE_S - td / DODGE_HIT_ACTIVE_S)
                dvx += fwd[0] * k
                dvy += fwd[1] * k
                cvx += fwd[0] * k * DAMP['dodge']
                cvy += fwd[1] * k * DAMP['dodge']
                if td <= CRITICAL_CUTOFF_S:
                    crit = True
                    self.criticals[team] += 1
        elif _angle_deg(n, (-fwd[0], -fwd[1])) <= NOSE_ANGLE_DEG:
            zone = "rear"
            if new:
                m = _lerp(NOSE_DV, s)
                dvx -= fwd[0] * m
                dvy -= fwd[1] * m
        elif _angle_deg(n, up) <= ROOF_ANGLE_DEG:
            zone = "roof"
            if new:
                m = _lerp(ROOF_DV, s)
                dvx += up[0] * m
                dvy += up[1] * m
                cvx += up[0] * m * DAMP['roof']
                cvy += up[1] * m * DAMP['roof']
                if car.grounded:
                    bxy = (contact.ball_x_cm - contact.car_x_cm, contact.ball_y_cm - contact.car_y_cm)
                    fgap = max(0.0, min(1.0, (bxy[0] * fwd[0] + bxy[1] * fwd[1]) / DRIBBLE_DIST_CM))
                    k = _lerp(DRIBBLE_DV, max(0.0, min(1.0, s + fgap)))
                    dvx += fwd[0] * k
                    dvy += fwd[1] * k
        elif _angle_deg(n, (-up[0], -up[1])) <= ROOF_ANGLE_DEG:
            zone = "wheels"
            if new:
                # dv = -(up x lerp(-0.1, -0.5)): pulls the ball toward the wheels
                m = -_lerp(WHEELS_DV, s)
                dvx += up[0] * m
                dvy += up[1] * m
                cvx += up[0] * m * DAMP['wheels']
                cvy += up[1] * m * DAMP['wheels']
            # BallReset: the CONTACT point within 80 cm of the car centre along the car axis
            pxy = (contact.point_x_cm - contact.car_x_cm, contact.point_y_cm - contact.car_y_cm)
            lateral = abs(pxy[0] * fwd[0] + pxy[1] * fwd[1])
            if lateral < BALL_RESET_DIST_CM:
                car.boost = min(100.0, float(car.boost) + BALL_RESET_REGEN * DT)
                self.ball_resets[team] += 1
        if new:
            if t - self.last_jump[team] < JUMP_HIT_ACTIVE_S:
                dvx += n[0] * JUMP_HIT_DV
                dvy += n[1] * JUMP_HIT_DV
            if car.grounded:
                dvx += up[0] * GROUNDED_HIT_UP_DV
                dvy += up[1] * GROUNDED_HIT_UP_DV   # PopUpHitVehicleDampingScalar 0: no car counter
        if abs(dvx) + abs(dvy) > 1e-9:
            v = _ball_v(ball)
            _ball_add(ball, dvx, dvy)
            if (abs(cvx) + abs(cvy) > 1e-9) and t - self.last_counter[team] > COUNTER_IMPULSE_BUFFER_S:
                self.last_counter[team] = t
                car.vel[0] -= cvx
                car.vel[1] -= cvy
            if crit:
                out.append(_result(team, ShotType.RED, step, "Critical Hit", v, car, (dvx, dvy), zone))
        return out

    def refresh_after_caps(self, ball: Any, results: list) -> None:
        vx, vy = _ball_v(ball)
        sp = math.hypot(vx, vy)
        for r in results:
            r.ball_after_cm_s = (vx, vy)
            r.ball_speed_after_cm_s = sp
            r.ball_speed_delta_cm_s = sp - r.ball_speed_before_cm_s
            if sp > 1e-9:
                r.ball_direction_after = (vx / sp, vy / sp)
                r.ball_direction_after_deg = math.degrees(math.atan2(vy, vx))

    def usable_contact_point(self, contact: Any) -> tuple[float, float]:
        return float(contact.point_x_cm), float(contact.point_y_cm)

    def summary(self) -> dict:
        return {"criticals": dict(self.criticals), "dodge_shots": dict(self.dodge_shots),
                "jump_shots": dict(self.jump_shots), "ball_resets": dict(self.ball_resets)}
