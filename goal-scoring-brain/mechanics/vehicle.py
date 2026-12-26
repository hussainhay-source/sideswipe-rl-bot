"""Corrected mechanics vehicle for Action V2.

This is an *extension layer*, not an edit to the vendored PhysicsGym.  It keeps
the vendor's kinematic car, four suspension probes, extracted drive/jump/boost
constants and Box2D collision fixture, then fixes four things that Action V1
could not express:

1. The second jump is the dodge.  The game has ``MaxJumps=2``; a second jump
   with a direction is a flip/dodge, and without a direction is a double jump.
   The vendored controller instead treats a third press as the dodge.
2. Jump is a held button.  The extracted ``JumpForceTime=0.25 s`` thrust is
   applied while held and cancelled on release.
3. The body can rotate in the air.  ``body.angularVelocity`` is set so spin is
   part of the real Box2D collision, not a cosmetic number.
4. The analytic arena clamp uses the rotated car extents.  The vendor clamp
   uses the unrotated half-length, which pulls a wall-driving car off the wall.

Coordinates: +X right, +Y up, centimetres.  The Box2D body is physical; the
nose is ``facing * body_x`` (``logical_angle = body_angle + pi`` when facing is
-1).  Blue starts facing +1 (right), orange -1 (left), as before.

Game-match layer (docs/handoff/GSB-SIM-MATCH-GAME.md, in-game probes of
2026-12-10).  Every number below is either physics.json or fitted to the
probes; the evidence is in the report:

5. **Turnaround.**  The game has no reverse: a stick opposite to the nose
   turns the car around (a 3D yaw; the box narrows for ~0.25 s).  On a
   surface and in the air.  ``facing`` flips; the roof stays.
6. **Air control.**  The stick (a SCREEN direction) is the target nose
   direction: the car pitches toward it at up to ``air_roll_speed``
   (525 deg/s), or turns around first when the target is behind the nose.
   No stick = no torque (the car keeps its attitude).
7. **The dodge needs the direction held first.**  An airborne Jump press is a
   dodge only if the stick has been held in that direction for
   ``DODGE_STICK_MIN_FRAMES`` frames before (probe: 0 frames never, 6 always).
8. **Sticky wheels.**  On a surface the car is held by a sticky acceleration a
   little below gravity: it drives up walls (rounded S.C. Field corners) and
   falls from a flat ceiling after ~0.7 s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields as dc_fields, replace
from typing import Any

from project_paths import ensure_vendor_on_path

ensure_vendor_on_path()

from sideswipe.data import CFG  # noqa: E402
from sideswipe.vehicle import (  # noqa: E402
    ACCEL_UNIT,
    AIR_TORQUE_ACCEL,
    ALIGN_RATE,
    BOOST,
    D,
    DI,
    GROUND_MASK,
    IMPULSE_UNIT,
    J,
    PHYS,
    RIDE_HEIGHT,
    ROLL_RESIST,
    SUSPENSION_LENGTH,
    SUSP_X,
    Vehicle,
    _clamp,
    _lerp_angle,
    _move_toward,
)
from sideswipe.curves import BRAKE_FORCE, NORMALIZED_DRIVE_FORCE  # noqa: E402
from sideswipe.world import raycast, to_m, vec_to_m  # noqa: E402

AIR_ROLL_SPEED_RAD_S = math.radians(float(CFG["vehicle"]["air"]["air_roll_speed"]))
DODGE_SPEED = float(DI["di_speed_cap_cm_s"])
DODGE_SPIN = 12.0
DODGE_FREE_FALL = 980.0 * float(DI["di_free_fall_impulse_down"])
HARD_CAR_SPEED = float(D["hard_velocity_cap_cm_s"])
MAX_ANGVEL = math.radians(3600.0)
COYOTE_TIME = float(CFG["vehicle"]["default_physics_data"].get("jump_coyote_time_s", 0.10))
# The extracted VehicleSettings has JumpCoyoteTime=0.1; physics.json does not
# currently expose it in the default physics block, so keep the literal here and
# make the provenance explicit in the report.
COYOTE_TIME = 0.10
#: Boost refill (GSB-PHYSICS-PROBE.md): the game refills the boost while ALL
#: wheels touch a surface (ground, wall, ceiling or the ball) and the boost
#: button is NOT held; holding the button stops the refill.  physics.json has
#: no refill (its boost block is "NOT FOUND ... CALIBRATED"), so the rate is
#: provisional until it is measured: 33.3 fuel/s = empty -> full in 3 s.
BOOST_REGEN_PER_S = 33.3
#: a car resting on its nose/tail/roof tips onto its wheels (GSB-SIM-MATCH-GAME.md)
TIP_OVER_REST_S = 0.15
TIP_OVER_RATE_RAD_S = 6.0
FLIP_RESET_MARGIN_CM = 25.0
FLIP_RESET_COOLDOWN_S = 0.30
FLIP_RESET_AIR_ROLL_WINDOW_S = 0.35

# --- game-match constants (GSB-SIM-MATCH-GAME.md) ---------------------------
#: Values physics.json marks CALIBRATED / NOT FOUND, re-fitted to the in-game
#: probes with the same estimator applied to the game and to the simulator
#: (scripts/validate_sim_vs_game.py).  physics.json itself is unchanged.
#: * dodge: 10 sideways dodges in 3 probes, peak |vx| 1046 cm/s and 903 cm of
#:   travel; the sim matches with 950-1000 (1850 gave 1934 / 2277).
#: * boost: peak speed 1638 cm/s (3 boosts), the wall climb with boost holds
#:   ~1450 cm/s; the speed curves fit best with cap 1500-1600, accel 2500
#:   (rmse 341-372 cm/s against 726 for 2300 / 3500).
GAME_DODGE_SPEED_CM_S = 980.0
GAME_BOOST_CAP_CM_S = 1600.0
GAME_BOOST_ACCEL_CM_S2 = 2500.0
#: air control: the nose turns toward the stick at up to air_roll_speed
#: (physics.json 525 deg/s).  The approach is proportional (rate = gain x
#: remaining angle) with a finite angular acceleration, fitted to the two
#: stick-up probes (nose angle 17-31 / 53-61 / 70-79 / 79-87 deg at
#: 0.11 / 0.21 / 0.31 / 0.41 s after the key latency).
AIR_CONTROL_RATE_RAD_S = AIR_ROLL_SPEED_RAD_S
AIR_CONTROL_ACCEL_RAD_S2 = 60.0
AIR_CONTROL_GAIN_PER_S = 8.0
#: turnaround (yaw) duration: the box narrows for 0.2-0.3 s in the probes
TURN_TIME_S = 0.25
#: no drive force for the first part of a ground turnaround (probe_drive: the
#: car starts to move ~0.15 s after the latency-corrected key press)
TURN_DRIVE_DELAY_S = 0.15
#: a Jump press in the air is a dodge only if the stick direction was held
#: before it (the BlueStacks virtual joystick needs time to deflect).  Share of
#: dodges by the number of frames the direction was held first, measured in
#: the probes (sideways dodges / trials with the keys actually sent):
#: 0 -> 0/9, 1 -> 1/4, 3 -> 7/15, 6 -> 8/8.  Linear in between.
DODGE_PREHOLD_PROBABILITY = (0.0, 0.25, 0.36, 0.47, 0.65, 0.85, 1.0)
DODGE_STICK_MIN_FRAMES = 6   # from here on a dodge is certain
#: sticky wheels: acceleration toward the surface while the wheels touch it.
#: Below gravity, so a car on a flat ceiling separates; fitted to the one
#: ceiling drive in the probes (held ~0.7 s): 980 - 40 cm/s / 0.7 s.
STICKY_ACCEL_CM_S2 = 923.0
#: a stick held ACROSS the surface (no component along it) brakes with the
#: brake curve and holds the car still (probe_drive: Right held on the right
#: wall stopped the car 474 cm up and held it; released, it slid down)
HOLD_USES_BRAKE = True
#: the screen stick throttles only while it is within this cosine of the
#: surface direction (0.05 = any component; 0.71 = within 45 deg)
THROTTLE_MIN_ALIGNMENT = 0.05
#: coasting (no stick): a share of the brake curve, i.e. a drag that fades
#: to zero at rest (probe_drive coasts decay with a ~1 s time constant, and a
#: car released on a wall slides down).  None = the vendor's constant 900.
COAST_BRAKE_FRACTION: float | None = 1.3
#: speed above which a car leaving a surface counts as moving away (cm/s)
MOVING_AWAY_CM_S = 40.0


@dataclass(frozen=True)
class VehicleParams:
    """Every tunable car constant in one place (per-episode randomisation).

    The defaults are the simulator's calibrated values; ``scaled`` returns a
    copy with multipliers applied (training/physics_randomization.py).
    """

    gravity: float = 980.0
    jump_impulse: float = float(J["jump_impulse_scale"]) * IMPULSE_UNIT
    jump_force: float = float(J["jump_force_scale"]) * IMPULSE_UNIT
    double_jump_scale: float = float(CFG["calibration"]["double_jump_scale"])
    drive_accel_scale: float = 1.0
    max_drive_speed: float = float(D["max_drive_speed_cm_s"])
    coast_decel: float = ROLL_RESIST
    boost_accel: float = GAME_BOOST_ACCEL_CM_S2
    boost_cap: float = GAME_BOOST_CAP_CM_S
    boost_consumption: float = float(BOOST["consumption_per_second"])
    boost_regen: float = BOOST_REGEN_PER_S
    dodge_speed: float = GAME_DODGE_SPEED_CM_S
    dodge_free_fall: float = DODGE_FREE_FALL
    air_control_rate: float = AIR_CONTROL_RATE_RAD_S
    air_control_accel: float = AIR_CONTROL_ACCEL_RAD_S2
    turn_time: float = TURN_TIME_S
    sticky_accel: float = STICKY_ACCEL_CM_S2

    def scaled(self, **multipliers: float) -> "VehicleParams":
        names = {f.name for f in dc_fields(self)}
        bad = set(multipliers) - names
        if bad:
            raise KeyError(f"unknown vehicle parameter(s) {sorted(bad)}")
        return replace(self, **{k: getattr(self, k) * float(v) for k, v in multipliers.items()})

    def with_values(self, **values: float) -> "VehicleParams":
        return replace(self, **{k: float(v) for k, v in values.items()})


DEFAULT_PARAMS = VehicleParams()


def _unit(x: float, y: float) -> tuple[float, float]:
    n = math.hypot(x, y)
    if n < 1e-12:
        return 0.0, 0.0
    return x / n, y / n


class MechanicsVehicle(Vehicle):
    """A physically executed Action V2 car."""

    def __init__(
        self,
        world,
        x_cm: float,
        y_cm: float,
        angle: float = 0.0,
        team: str = "blue",
        arena=None,
    ):
        # +1 when the nose points along the body's +x axis, -1 along -x.  It
        # starts at the team's convention (blue +1, orange -1) and flips with a
        # turnaround (the game has no reverse gear).
        self._team_facing = 1.0 if team == "blue" else -1.0
        self.facing = self._team_facing
        self.params: VehicleParams = DEFAULT_PARAMS
        self.turn_timer = 0.0
        self.turn_count = 0
        self._stick = (0.0, 0.0)
        self._stick_frames = 0
        self._detach_v = 0.0
        self.mech_seed = 0 if team == "blue" else 1
        self._draws = 0
        self._poly_local = [tuple(map(float, p)) for p in PHYS["body_polygon_cm"]]
        super().__init__(world, x_cm, y_cm, angle, team=team, arena=arena)

        # Mechanism state that is not present in the vendor Vehicle.
        self.flip_available = False
        self.dodge_timer = 0.0
        self.dodge_elapsed = 0.0
        self.jump_hold_active = False
        self.last_dodge_local_dir = (0.0, 0.0)
        self.last_dodge_world_dir = (0.0, 0.0)
        self.last_action_events: dict[str, Any] = {}
        self.flip_reset_count = 0
        self.stall_count = 0
        self.recovery_landings = 0
        self.rejected_jump_count = 0
        self.rejected_boost_count = 0
        self.air_roll_time = 0.0
        self.air_control_time = 0.0
        self.sim_time = 0.0
        self._air_roll_last_time = -1.0
        self._flip_reset_cooldown = 0.0
        self._was_airborne_for = 0.0
        self._landing_count = 0
        self._grounded_at_pre = False
        self._coyote_time = 0.0

    # ------------------------------------------------------------------
    # reset / pose helpers
    # ------------------------------------------------------------------
    @property
    def _logical_offset(self) -> float:
        return 0.0 if self.facing > 0 else math.pi

    @property
    def _nose_sign(self) -> float:
        """+1 when the nose is the body's +x axis: car-frame pitch -> world spin."""
        return self.facing

    @property
    def turn_progress(self) -> float:
        """0 -> 1 through a turnaround (0 when not turning)."""
        if self.turn_timer <= 0.0 or self.params.turn_time <= 0.0:
            return 0.0
        return 1.0 - self.turn_timer / self.params.turn_time

    def _reset_game_state(self) -> None:
        self.facing = self._team_facing
        self.turn_timer = 0.0
        self.turn_count = 0
        self._stick = (0.0, 0.0)
        self._stick_frames = 0
        self._detach_v = 0.0

    def reset(self, x_cm: float, y_cm: float, angle: float = 0.0) -> None:
        self._reset_game_state()
        logical = float(angle)
        body_angle = logical - self._logical_offset
        self.body.transform = (vec_to_m(x_cm, y_cm), body_angle)
        self.body.linearVelocity = (0.0, 0.0)
        self.body.angularVelocity = 0.0
        self.body.awake = True
        self.pos = [float(x_cm), float(y_cm)]
        self.vel = [0.0, 0.0]
        self.angle = body_angle
        self.angvel = 0.0
        self.grounded = False
        self.normal = (0.0, 1.0)
        self.jumps_used = 0
        self.jump_thrust = 0.0
        self.jump_axis = (0.0, 1.0)
        self.air_time = 0.0
        self.boost = float(BOOST["max_fuel"])
        self.goal_timer = 0.0
        self.air_lock = 0.0
        self._jump_prev = False

        self.flip_available = False
        self.dodge_timer = 0.0
        self.dodge_elapsed = 0.0
        self.jump_hold_active = False
        self.last_action_events = {}
        self.flip_reset_count = 0
        self.stall_count = 0
        self.recovery_landings = 0
        self.rejected_jump_count = 0
        self.rejected_boost_count = 0
        self.air_roll_time = 0.0
        self.air_control_time = 0.0
        self.sim_time = 0.0
        self._air_roll_last_time = -1.0
        self._flip_reset_cooldown = 0.0
        self._was_airborne_for = 0.0
        self._landing_count = 0
        self._grounded_at_pre = False
        self._coyote_time = 0.0

    def set_pose(
        self,
        x_cm: float,
        y_cm: float,
        angle: float = 0.0,
        vx_cm_s: float = 0.0,
        vy_cm_s: float = 0.0,
        angular_velocity: float = 0.0,
        *,
        jumps_used: int = 1,
        boost: float | None = None,
        grounded: bool = False,
    ) -> None:
        """Place the car for a controlled mechanics test.

        This is a test/authoring helper.  It changes the initial state, never the
        result of a shot: all ball motion still comes from Box2D contacts and
        collision-triggered impulses.
        """
        self._reset_game_state()
        logical = float(angle)
        body_angle = logical - self._logical_offset
        self.body.transform = (vec_to_m(x_cm, y_cm), body_angle)
        self.body.linearVelocity = (to_m(vx_cm_s), to_m(vy_cm_s))
        self.body.angularVelocity = float(angular_velocity)
        self.body.awake = True
        self.pos = [float(x_cm), float(y_cm)]
        self.vel = [float(vx_cm_s), float(vy_cm_s)]
        self.angle = body_angle
        self.angvel = float(angular_velocity)
        self.grounded = bool(grounded)
        self.normal = (0.0, 1.0)
        self.jumps_used = int(jumps_used)
        self.flip_available = int(jumps_used) <= 1
        self.jump_thrust = 0.0
        self.air_time = 0.0
        self.air_lock = 0.0
        self.dodge_timer = 0.0
        self.dodge_elapsed = 0.0
        self._grounded_at_pre = bool(grounded)
        if boost is not None:
            self.boost = float(max(0.0, min(float(BOOST["max_fuel"]), boost)))

    # ------------------------------------------------------------------
    # frames
    # ------------------------------------------------------------------
    @property
    def right(self) -> tuple[float, float]:
        return (math.cos(self.angle), math.sin(self.angle))

    @property
    def up(self) -> tuple[float, float]:
        """Physical roof direction of the Box2D body."""
        return (-math.sin(self.angle), math.cos(self.angle))

    @property
    def forward(self) -> tuple[float, float]:
        """Logical facing direction, including the orange team's pi offset."""
        a = self.angle + self._logical_offset
        return (math.cos(a), math.sin(a))

    @property
    def logical_angle(self) -> float:
        return self.angle + self._logical_offset

    def to_cm(self) -> tuple[float, float, float]:
        p = self.body.position
        return p.x * 100.0, p.y * 100.0, self.logical_angle

    def wheel_points(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """World positions of the two wheel/axle contact points."""
        c, s = math.cos(self.angle), math.sin(self.angle)
        points = []
        for sx in (-SUSP_X, SUSP_X):
            lx, ly = sx, -self.bottom
            points.append(
                (
                    self.pos[0] + c * lx - s * ly,
                    self.pos[1] + s * lx + c * ly,
                )
            )
        return points[0], points[1]

    def _probe(self):
        down = (-self.up[0], -self.up[1])
        right = self.right
        length = self.bottom + SUSPENSION_LENGTH
        hits = []
        for sx in (-SUSP_X, SUSP_X):
            px = self.pos[0] + right[0] * sx
            py = self.pos[1] + right[1] * sx
            p1 = vec_to_m(px, py)
            p2 = vec_to_m(px + down[0] * length, py + down[1] * length)
            hit = raycast(self.world, p1, p2, mask=GROUND_MASK, ignore_body=self.body)
            if hit is not None:
                frac, point, normal = hit
                hits.append(
                    (
                        frac * length,
                        (point.x * 100.0, point.y * 100.0),
                        (normal.x, normal.y),
                    )
                )
        return hits

    def pre_step(self, dt: float, action: dict) -> None:
        p = self.params
        self.sim_time += dt
        self.last_action_events = {}
        self._flip_reset_cooldown = max(0.0, self._flip_reset_cooldown - dt)
        if self.dodge_timer > 0.0:
            self.dodge_timer = max(0.0, self.dodge_timer - dt)
            self.dodge_elapsed += dt
        if self.turn_timer > 0.0:
            self.turn_timer = max(0.0, self.turn_timer - dt)

        pos = self.body.position
        self.pos = [pos.x * 100.0, pos.y * 100.0]
        self.angle = self.body.angle
        self.angvel = float(self.body.angularVelocity)

        move = float(action.get("move", 0.0))
        jump_held = bool(action.get("jump", False))
        boost = bool(action.get("boost", False))
        flip_local = action.get("flip_dir", (0.0, 0.0))
        try:
            fx, fy = float(flip_local[0]), float(flip_local[1])
        except Exception:  # pragma: no cover - defensive against malformed tools
            fx, fy = 0.0, 0.0
        air_roll = float(action.get("air_roll", 0.0))
        air_control = float(action.get("air_control", 0.0))
        # The RAW screen stick (ScreenEnv / the game's input).  Controls without
        # it (the Action V2 bots) keep the legacy air channels.
        stick = action.get("stick")
        if stick is not None:
            sx, sy = float(stick[0]), float(stick[1])
            if abs(sx) < 0.05 and abs(sy) < 0.05:
                sx = sy = 0.0
            now = (sx, sy)
            if now == (0.0, 0.0):
                self._stick_frames = 0
            elif now == self._stick:
                self._stick_frames += 1
            else:
                self._stick_frames = 1
            self._stick = now

        jump_pressed = bool(jump_held and not self._jump_prev)
        jump_released = bool((not jump_held) and self._jump_prev)
        self._jump_prev = bool(jump_held)
        self._grounded_at_pre = bool(self.grounded)

        hits = self._probe()
        was_grounded = bool(self.grounded)
        if self.air_lock > 0.0:
            self.air_lock = max(0.0, self.air_lock - dt)

        if hits:
            nx0 = sum(h[2][0] for h in hits)
            ny0 = sum(h[2][1] for h in hits)
            ln0 = math.hypot(nx0, ny0) or 1.0
            n0 = (nx0 / ln0, ny0 / ln0)
        else:
            n0 = self.normal
        moving_away = (self.vel[0] * n0[0] + self.vel[1] * n0[1]) > MOVING_AWAY_CM_S
        self.grounded = bool(hits) and self.air_lock <= 0.0 and not moving_away

        if hits:
            closest = min(h[0] for h in hits)
            near = [h for h in hits if h[0] <= closest + 12.0]
            nx = sum(h[2][0] for h in near)
            ny = sum(h[2][1] for h in near)
            ln = math.hypot(nx, ny) or 1.0
            self.normal = (nx / ln, ny / ln)

        # Boost refill: both axle probes (all four wheels) on a surface and the
        # boost button released.  Holding boost never refills.
        if not boost and len(hits) >= 2 and self.boost < float(BOOST["max_fuel"]):
            self.boost = min(float(BOOST["max_fuel"]), self.boost + p.boost_regen * dt)
            self.last_action_events["boost_refill"] = True

        if self.grounded:
            self.air_time = 0.0
            self._was_airborne_for = 0.0
            self._coyote_time = 0.0
            self.jumps_used = 0
            self.flip_available = True
            self.jump_thrust = 0.0
            n = self.normal
            t = (n[1], -n[0])
            target = math.atan2(n[1], n[0]) - math.pi / 2
            self.angle = _lerp_angle(self.angle, target, min(1.0, ALIGN_RATE * dt))
            self.angvel = 0.0

            # Turnaround: there is no reverse gear.  A stick against the nose
            # turns the car (the roof stays on the surface).  Only for the RAW
            # game stick: the Action V2 bots' "backward" is car-relative and
            # keeps the legacy reverse.
            if stick is not None and move < -0.05 and self.turn_timer <= 0.0:
                self._turn_around()
                move = -move

            vn = self.vel[0] * n[0] + self.vel[1] * n[1]
            vt = self.vel[0] * t[0] + self.vel[1] * t[1]
            self.vel = [self.vel[0] - n[0] * vn, self.vel[1] - n[1] * vn]

            max_speed = p.max_drive_speed
            boosting = boost and self.boost > 0.0
            limit = p.boost_cap if boosting else max_speed
            drive_sign = 1.0
            dot_forward_t = self.forward[0] * t[0] + self.forward[1] * t[1]
            if dot_forward_t < 0.0:
                drive_sign = -1.0
            if stick is not None and abs(move) < THROTTLE_MIN_ALIGNMENT:
                move = 0.0          # the stick points across the surface: no throttle
            driven_move = move * drive_sign
            g_t = -p.gravity * t[1]          # gravity along the surface
            stick_held = stick is not None and self._stick != (0.0, 0.0)

            if abs(vt) > limit:
                vt = _move_toward(vt, math.copysign(limit, vt), 1500.0 * dt)
            elif abs(driven_move) > 0.05:
                if driven_move * vt < -1.0:
                    force = BRAKE_FORCE(min(abs(vt), 6000.0))
                    decel = float(D["brake_force_scaler"]) * ACCEL_UNIT * force * min(
                        1.0, abs(driven_move)
                    )
                    vt = _move_toward(vt, 0.0, decel * dt)
                else:
                    f = NORMALIZED_DRIVE_FORCE(min(abs(vt) / max_speed, 1.0))
                    accel = float(D["move_force_scaler"]) * ACCEL_UNIT * f * p.drive_accel_scale
                    if self.turn_timer > max(0.0, p.turn_time - TURN_DRIVE_DELAY_S):
                        accel = 0.0
                    vt += accel * driven_move * dt
                    vt = _clamp(vt, -limit, limit)
            elif stick_held:
                # The stick is held across the surface (e.g. into a wall): the
                # wheels hold the car (probe_drive: the car stayed on the wall
                # while Right was held, and slid down once it was released).
                decel = p.coast_decel
                if HOLD_USES_BRAKE:
                    decel = max(decel, float(D["brake_force_scaler"]) * ACCEL_UNIT
                                * BRAKE_FORCE(min(abs(vt), 6000.0)))
                vt = _move_toward(vt, 0.0, decel * dt)
                if abs(vt) <= abs(g_t) * dt * 1.5:
                    vt, g_t = 0.0, 0.0      # static: the wheels hold the car
            else:
                vt = _move_toward(vt, 0.0, self._coast_decel(vt) * dt)

            vt += g_t * dt

            # Sticky wheels: the normal part of gravity pulls the car off a
            # ceiling-like surface when it exceeds the sticky acceleration.
            g_n = -p.gravity * n[1]                     # + = away from the surface
            away = g_n - p.sticky_accel
            if away > 0.0:
                self._detach_v += away * dt
            else:
                self._detach_v = 0.0
            self.vel = [t[0] * vt + n[0] * self._detach_v, t[1] * vt + n[1] * self._detach_v]

            if jump_pressed:
                self._first_jump(self.normal)
                self.last_action_events["ground_jump"] = True
            if boost and self.boost > 0.0:
                # Jump and boost are separate buttons in the game, so they may
                # be pressed on the same frame (the "boost jump").
                fwd_t = (t[0] * drive_sign, t[1] * drive_sign)
                self._apply_boost(fwd_t, dt)
            elif boost:
                self.rejected_boost_count += 1
                self.last_action_events["boost_rejected"] = "no_fuel"

            self.vel = self._cap_speed(self.vel, HARD_CAR_SPEED)
        else:
            self._detach_v = 0.0
            self.air_time += dt
            if was_grounded:
                self._was_airborne_for = 0.0
            else:
                self._was_airborne_for += dt
            # The coyote window (JumpCoyoteTime) is armed when the car leaves
            # the ground; see post_step.
            self._coyote_time = max(0.0, self._coyote_time - dt)

            self.vel[1] -= p.gravity * dt

            if jump_pressed:
                self._air_jump_press(fx, fy, stick is not None)

            if self.dodge_timer <= 0.0:
                if stick is not None:
                    self._air_stick_control(dt)
                elif abs(air_roll) > 0.05:
                    target = math.copysign(AIR_ROLL_SPEED_RAD_S, air_roll)
                    self.angvel = _move_toward(self.angvel, target, 60.0 * dt)
                    self.air_roll_time += dt
                    self._air_roll_last_time = self.sim_time
                    self.last_action_events["air_roll"] = True
                else:
                    # nose-up / nose-down are car-frame commands: the world spin
                    # that raises the nose flips with the facing
                    self.angvel += air_control * self._nose_sign * AIR_TORQUE_ACCEL * dt
                    if abs(air_control) > 0.05:
                        self.air_control_time += dt
                        self.last_action_events["air_control"] = True
                if not (stick is not None and self._stick != (0.0, 0.0)):
                    self.angvel -= self.angvel * float(
                        CFG["vehicle"]["air"]["air_damping"]
                    ) * dt
                self.angvel = _clamp(self.angvel, -MAX_ANGVEL, MAX_ANGVEL)
                self._tip_over_if_resting(dt, stick)
            else:
                # During the active dodge the flip spin is held; no air-roll
                # target can overwrite it.
                self.angvel -= self.angvel * 0.5 * dt

            if boost and self.boost > 0.0:
                self._apply_boost(self.forward, dt)
            elif boost:
                self.rejected_boost_count += 1
                self.last_action_events["boost_rejected"] = "no_fuel"

            self.vel = self._cap_speed(self.vel, HARD_CAR_SPEED)

        if jump_released:
            self.jump_thrust = 0.0
            self.jump_hold_active = False
            self.last_action_events["jump_released"] = True

        if self.jump_thrust > 0.0:
            if not jump_held:
                self.jump_thrust = 0.0
            else:
                step = min(dt, self.jump_thrust)
                rate = p.jump_force
                self.vel[0] += self.jump_axis[0] * rate * step
                self.vel[1] += self.jump_axis[1] * rate * step
                self.jump_thrust -= step
                self.jump_hold_active = True
                self.last_action_events["jump_thrust"] = True

        self.vel = self._cap_speed(self.vel, HARD_CAR_SPEED)
        self.angvel = _clamp(float(self.angvel), -MAX_ANGVEL, MAX_ANGVEL)
        self.body.transform = (vec_to_m(self.pos[0], self.pos[1]), self.angle)
        self.body.linearVelocity = (to_m(self.vel[0]), to_m(self.vel[1]))
        self.body.angularVelocity = float(self.angvel)
        self.body.awake = True

    # ------------------------------------------------------------------
    def _air_jump_press(self, fx: float, fy: float, raw_stick: bool) -> None:
        """A Jump press while airborne: coyote jump, dodge, double / air jump."""
        if raw_stick:
            # The game reads the stick that is ALREADY held (GSB-PHYSICS-PROBE.md):
            # the direction must have been on the stick for a few frames.
            sx, sy = self._stick
            held_before = max(0, self._stick_frames - 1)
            if held_before >= len(DODGE_PREHOLD_PROBABILITY):
                share = 1.0
            else:
                share = DODGE_PREHOLD_PROBABILITY[held_before]
            if (sx, sy) != (0.0, 0.0) and (share >= 1.0 or (share > 0.0 and self._uniform() < share)):
                fwd, up = self.forward, self.up
                fx = sx * fwd[0] + sy * fwd[1]
                fy = sx * up[0] + sy * up[1]
            else:
                fx = fy = 0.0
        has_dir = abs(fx) + abs(fy) > 1e-9
        if self.jumps_used == 0:
            # First press while airborne.
            # * Within the coyote window (JumpCoyoteTime) the car still counts
            #   as grounded, so this is a late *ground* jump along the last
            #   surface normal.
            # * Otherwise it is the plain airborne jump.
            if self._coyote_time > 0.0:
                self._first_jump(self.normal)
                self.last_action_events["coyote_jump"] = True
            elif has_dir:
                # Airborne without a jump (boost, a ramp, a bump): one press
                # with a direction held is the dodge itself (the game's rule,
                # GSB-PHYSICS-PROBE.md).
                self._dodge(fx, fy)
                self.flip_available = False
                self.last_action_events["dodge"] = True
                self.last_action_events["air_dodge_no_jump"] = True
            else:
                self._air_jump()
                self.last_action_events["air_jump"] = True
        elif self.jumps_used == 1:
            # Second press: the Double Jump, or the Dodge/flip when a joystick
            # direction is held ("Jump, hold the joystick any direction, then
            # press Jump again to perform a Dodge.").
            if has_dir:
                self._dodge(fx, fy)
                self.flip_available = False
                self.last_action_events["dodge"] = True
            else:
                self._double_jump()
                self.last_action_events["double_jump"] = True
        else:
            self.rejected_jump_count += 1
            self.last_action_events["jump_rejected"] = "no_jump_or_flip"

    def _coast_decel(self, vt: float) -> float:
        """Rolling deceleration with no throttle (cm/s^2)."""
        if COAST_BRAKE_FRACTION is None:
            return self.params.coast_decel
        return (self.params.coast_decel / ROLL_RESIST) * COAST_BRAKE_FRACTION * float(
            D["brake_force_scaler"]) * ACCEL_UNIT * BRAKE_FORCE(min(abs(vt), 6000.0))

    def _uniform(self) -> float:
        """A deterministic uniform draw (the env reseeds ``mech_seed`` per episode)."""
        # SplitMix64 on a per-car counter: no global RNG is consumed, so the
        # rest of the episode's random stream is unchanged.
        self._draws += 1
        z = (self.mech_seed * 0x9E3779B97F4A7C15 + self._draws * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z ^= z >> 31
        return (z >> 11) / float(1 << 53)

    def _turn_around(self) -> None:
        """The game's turnaround: the nose reverses, the roof stays."""
        self.facing = -self.facing
        self.turn_timer = self.params.turn_time
        self.turn_count += 1
        self.last_action_events["turnaround"] = True

    def _air_stick_control(self, dt: float) -> None:
        """Air control: the stick (screen direction) is the target nose direction."""
        p = self.params
        sx, sy = self._stick
        if (sx, sy) == (0.0, 0.0):
            return
        if self.turn_timer > 0.0:
            # the yaw turn is in progress: no pitch until it is done
            self.angvel = _move_toward(self.angvel, 0.0, p.air_control_accel * dt)
            return
        target = math.atan2(sy, sx)
        err = (target - self.logical_angle + math.pi) % (2.0 * math.pi) - math.pi
        if abs(err) > math.pi / 2.0 + 1e-6:
            # the target is behind the nose: turn around (yaw) first
            self._turn_around()
            self.angvel = 0.0
            self.air_control_time += dt
            self.last_action_events["air_control"] = True
            return
        # proportional approach (rate = gain x error, capped at air_roll_speed)
        # reached with a finite angular acceleration
        want = math.copysign(min(p.air_control_rate, AIR_CONTROL_GAIN_PER_S * abs(err)), err)
        self.angvel = _move_toward(self.angvel, want, p.air_control_accel * dt)
        self.air_control_time += dt
        self.last_action_events["air_control"] = True

    def _tip_over_if_resting(self, dt: float, stick: Any) -> None:
        """A car resting on its nose / tail / roof tips onto its wheels.

        In the game a car that lands standing (e.g. nose down after holding
        the stick down) falls flat within a fraction of a second; without this
        the simulated car stood on its nose forever and never counted as
        grounded (GSB-SIM-MATCH-GAME.md, remaining difference 4).  Only while
        no stick is held (a held stick is air control) and the car has barely
        been held up by a surface (not falling) for 0.15 s.
        """
        pos = (float(self.pos[0]), float(self.pos[1]))
        prev = getattr(self, "_tip_prev_pos", None)
        self._tip_prev_pos = pos
        neutral = stick is None or tuple(stick) == (0.0, 0.0)
        if prev is None or not neutral or dt <= 0.0:
            self._tip_rest_s = 0.0
            return
        # resting = held up by a surface: not falling although gravity pulls
        # (it may still slide along the surface - airborne cars have no grip)
        v_n = (pos[1] - prev[1]) / dt  # vertical: only a floor holds a car up
        self._tip_rest_s = (getattr(self, "_tip_rest_s", 0.0) + dt) if abs(v_n) < 5.0 else 0.0
        if self._tip_rest_s < TIP_OVER_REST_S:
            return
        target = 0.0  # wheels on the floor (body angle 0)
        diff = (target - self.angle + math.pi) % (2 * math.pi) - math.pi
        self.angvel = _clamp(diff * 10.0, -TIP_OVER_RATE_RAD_S, TIP_OVER_RATE_RAD_S)
        self.last_action_events["tip_over"] = True

    def post_step(self, dt: float) -> None:
        was_airborne = not bool(self._grounded_at_pre) or (not self.grounded)
        pos = self.body.position
        self.pos = [pos.x * 100.0, pos.y * 100.0]
        self.angle = float(self.body.angle)
        self.angvel = float(self.body.angularVelocity)

        hits = self._probe()
        if hits:
            nx = sum(h[2][0] for h in hits)
            ny = sum(h[2][1] for h in hits)
            ln = math.hypot(nx, ny) or 1.0
            n = (nx / ln, ny / ln)
            moving_away = (self.vel[0] * n[0] + self.vel[1] * n[1]) > MOVING_AWAY_CM_S
            if not moving_away:
                closest = min(h[0] for h in hits)
                near = [h for h in hits if h[0] <= closest + 12.0]
                avg_dist = sum(h[0] for h in near) / len(near)
                corr = avg_dist - (self.bottom + RIDE_HEIGHT)
                if self._detach_v > 0.0 and corr > 0.0:
                    corr = 0.0          # separating from a ceiling: no snap back
                self.pos[0] -= n[0] * corr
                self.pos[1] -= n[1] * corr
                self.grounded = self.air_lock <= 0.0
                self.normal = n
            else:
                self.grounded = False
        else:
            self.grounded = False

        self._resolve_bounds()

        # Re-probe after bounds correction so a wall contact is visible in the
        # same step's snapshot.
        hits2 = self._probe()
        if hits2:
            nx = sum(h[2][0] for h in hits2)
            ny = sum(h[2][1] for h in hits2)
            ln = math.hypot(nx, ny) or 1.0
            n = (nx / ln, ny / ln)
            moving_away = (self.vel[0] * n[0] + self.vel[1] * n[1]) > MOVING_AWAY_CM_S
            self.normal = n
            self.grounded = bool(not moving_away and self.air_lock <= 0.0)
        else:
            self.grounded = False

        if self.grounded:
            if was_airborne and self._was_airborne_for > 0.10:
                self.recovery_landings += 1
            self.jumps_used = 0
            self.flip_available = True
            self.dodge_timer = 0.0
            self.jump_thrust = 0.0
            self.air_time = 0.0
        elif self._coyote_time <= 0.0 and self._was_airborne_for <= 0.0:
            # The wheels have just left a surface: arm the coyote window
            # (JumpCoyoteTime) so a jump press in the next moments still counts
            # as a ground jump along the last surface normal.
            self._coyote_time = COYOTE_TIME

        self.body.transform = (vec_to_m(self.pos[0], self.pos[1]), self.angle)
        self.body.linearVelocity = (to_m(self.vel[0]), to_m(self.vel[1]))
        self.body.angularVelocity = float(self.angvel)
        self.body.awake = True

    # ------------------------------------------------------------------
    # mechanics primitives
    # ------------------------------------------------------------------
    def _first_jump(self, normal: tuple[float, float]) -> None:
        self.jumps_used = 1
        speed = self.params.jump_impulse
        cancel = float(J["jump_velocity_cancel_scaler"])
        vn = self.vel[0] * normal[0] + self.vel[1] * normal[1]
        if vn < 0.0:
            self.vel[0] -= normal[0] * vn * cancel
            self.vel[1] -= normal[1] * vn * cancel
        self.vel[0] += normal[0] * speed
        self.vel[1] += normal[1] * speed
        self.jump_axis = normal
        self.jump_thrust = float(J["jump_force_time_s"])
        self.air_lock = 0.14
        self.grounded = False
        self.flip_available = True
        self._detach_v = 0.0

    def _air_jump(self) -> None:
        """The first airborne jump when the car left the ground without one.

        The car still has one jump left after walking off a ledge, so this is
        the plain upward boost (no flip).
        """
        self.jumps_used = 1
        speed = self.params.jump_impulse * self.params.double_jump_scale
        up = self.up
        self.vel[0] += up[0] * speed
        self.vel[1] += up[1] * speed
        self.jump_axis = up
        self.jump_thrust = float(J["jump_force_time_s"]) * 0.5
        self.flip_available = True
        self.air_lock = 0.10

    def _double_jump(self) -> None:
        self.jumps_used = 2
        speed = self.params.jump_impulse * self.params.double_jump_scale
        up = self.up
        self.vel[0] += up[0] * speed
        self.vel[1] += up[1] * speed
        self.jump_axis = up
        self.jump_thrust = float(J["jump_force_time_s"]) * 0.5
        self.flip_available = False
        self.air_lock = 0.10

    def _dodge(self, local_x: float, local_y: float) -> None:
        direction_local = _unit(local_x, local_y)
        if direction_local == (0.0, 0.0):
            return
        fwd = self.forward
        up = self.up
        direction = _unit(
            fwd[0] * direction_local[0] + up[0] * direction_local[1],
            fwd[1] * direction_local[0] + up[1] * direction_local[1],
        )
        self.jumps_used = 2
        speed = self.params.dodge_speed
        self.vel = [direction[0] * speed, direction[1] * speed]
        self.vel[1] -= self.params.dodge_free_fall
        lateral = direction_local[0]
        vertical = direction_local[1]
        if abs(lateral) >= 0.20:
            spin = -DODGE_SPIN * (1.0 if lateral > 0.0 else -1.0)
        else:
            spin = DODGE_SPIN * (1.0 if vertical >= 0.0 else -1.0)
        # The flip pitch is relative to the car's nose (a forward dodge pitches
        # it down).  The world spin of that pitch flips with the facing.
        self.angvel = spin * self._nose_sign
        self.jump_thrust = 0.0
        self.jump_hold_active = False
        self.flip_available = False
        self.dodge_timer = 0.40
        self.dodge_elapsed = 0.0
        self.air_lock = 0.14
        self.last_dodge_local_dir = direction_local
        self.last_dodge_world_dir = direction

    def _apply_boost(self, direction: tuple[float, float], dt: float) -> None:
        p = self.params
        self.vel[0] += direction[0] * p.boost_accel * dt
        self.vel[1] += direction[1] * p.boost_accel * dt
        self.boost = max(0.0, self.boost - p.boost_consumption * dt)
        speed_cap = p.boost_cap
        speed = math.hypot(self.vel[0], self.vel[1])
        if speed > speed_cap:
            k = speed_cap / speed
            self.vel[0] *= k
            self.vel[1] *= k

    # ------------------------------------------------------------------
    # arena bounds / ball contact
    # ------------------------------------------------------------------

    def _rotated_extents(self) -> tuple[float, float, float, float]:
        c, s = math.cos(self.angle), math.sin(self.angle)
        xs = []
        ys = []
        for x, y in self._poly_local:
            xs.append(c * x - s * y)
            ys.append(s * x + c * y)
        return min(xs), max(xs), min(ys), max(ys)

    def _resolve_bounds(self) -> None:
        a = self.arena.half_width_cm
        d = self.arena.goal_depth_cm
        g = self.arena.goal_height_cm
        c = self.arena.ceiling_cm
        # An elevated goal (S.C. Field, envs/scfield_arena.py) sits on a solid
        # block: the goal is open only between goal_floor_cm and goal_top_cm.
        # Ground-level arenas (Basic, LongField) have no floor attribute and
        # keep exactly the original rule below.
        floor = float(getattr(self.arena, "goal_floor_cm", 0.0))
        min_dx, max_dx, min_dy, max_dy = self._rotated_extents()
        x, y = self.pos
        vx, vy = self.vel
        top_y = y + max_dy
        if floor > 0.0:
            goal_top = float(self.arena.goal_top_cm)
            fits_goal = y + min_dy >= floor and top_y <= goal_top
        else:
            fits_goal = top_y <= g
        if fits_goal:
            x_min = -a - d - min_dx
            x_max = a + d - max_dx
        else:
            x_min = -a - min_dx
            x_max = a - max_dx
        y_min = -min_dy
        y_max = c - max_dy

        if x < x_min:
            x, vx = x_min, max(vx, 0.0)
        elif x > x_max:
            x, vx = x_max, min(vx, 0.0)
        if floor > 0.0 and abs(x) > a:
            # inside the elevated goal: its floor and roof bound the car
            y_min = floor - min_dy
            y_max = float(self.arena.goal_top_cm) - max_dy
        if y < y_min:
            y, vy = y_min, max(vy, 0.0)
        elif y > y_max:
            y, vy = y_max, min(vy, 0.0)

        self.pos = [x, y]
        self.vel = [vx, vy]
        arcs = getattr(self.arena, "corner_arcs", None)
        if arcs is not None:
            self._resolve_corner_arcs(arcs())

    def _resolve_corner_arcs(self, arcs) -> None:
        """Keep the body inside the rounded corners (S.C. Field quarter pipes).

        Each arc is ``(cx, cy, r, sx, sy)``: a body vertex in the corner
        quadrant (``sx*(x-cx) > 0`` and ``sy*(y-cy) > 0``) must lie within ``r``
        of the centre.  Box2D does not collide the kinematic car with the
        static level, so this analytic clamp is the car's wall.
        """
        c, s = math.cos(self.angle), math.sin(self.angle)
        for _ in range(3):
            worst = 0.0
            push = None
            for lx, ly in self._poly_local:
                vx = self.pos[0] + c * lx - s * ly
                vy = self.pos[1] + s * lx + c * ly
                for cx, cy, r, sx, sy in arcs:
                    dx, dy = vx - cx, vy - cy
                    if sx * dx <= 0.0 or sy * dy <= 0.0:
                        continue
                    d = math.hypot(dx, dy)
                    if d > r and d - r > worst:
                        worst = d - r
                        push = (-dx / d, -dy / d)
            if push is None:
                return
            self.pos[0] += push[0] * worst
            self.pos[1] += push[1] * worst
            v_out = -(self.vel[0] * push[0] + self.vel[1] * push[1])
            if v_out > 0.0:
                self.vel[0] += push[0] * v_out
                self.vel[1] += push[1] * v_out

    def ball_surface_distance(self, ball_center: tuple[float, float], ball_radius: float) -> float:
        dx = ball_center[0] - self.pos[0]
        dy = ball_center[1] - self.pos[1]
        center_dist = math.hypot(dx, dy)
        return max(0.0, center_dist - self.half_len - float(ball_radius))

    def observe_ball_contact(
        self,
        ball_center: tuple[float, float],
        ball_radius: float,
        contact_point: tuple[float, float] | None,
        step: int,
    ) -> str | None:
        """Handle an airborne car/ball contact.

        Two different official behaviours come out of the same physical
        situation (wheels on the ball while airborne), and they are separated
        by whether the car was rolling at the moment of contact:

        * **Flip Reset** - the wheels touch the ball without a roll in
          progress.  The second jump becomes available again
          (``jumps_used`` returns to 1) so the player may dodge again.
        * **Stall** - the wheels touch the ball *while an air roll is in
          progress*.  The roll is interrupted: the angular velocity is killed
          and the jump is *not* restored, so the player loses the flip.

        Both require a real car/ball contact manifold and both wheel points
        inside the ball plus a tolerance.  Proximity alone never triggers
        either one.
        """
        if contact_point is None or self.grounded:
            return None
        if self._flip_reset_cooldown > 0.0:
            return None
        w0, w1 = self.wheel_points()
        limit = float(ball_radius) + FLIP_RESET_MARGIN_CM
        d0 = math.hypot(w0[0] - ball_center[0], w0[1] - ball_center[1])
        d1 = math.hypot(w1[0] - ball_center[0], w1[1] - ball_center[1])
        if d0 > limit or d1 > limit:
            return None

        rolling = (self.sim_time - self._air_roll_last_time) <= FLIP_RESET_AIR_ROLL_WINDOW_S
        self._flip_reset_cooldown = FLIP_RESET_COOLDOWN_S
        if rolling:
            # Stall: the roll is cut short and the jump is lost.
            self.angvel = 0.0
            self.jump_thrust = 0.0
            self.stall_count += 1
            return "stall"
        # Flip reset: the dodge becomes available again.
        self.jumps_used = 1
        self.flip_available = True
        self.flip_reset_count += 1
        return "flip_reset"
