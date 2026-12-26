"""The car: a kinematic Box2D body driven by the game's extracted constants.

Why kinematic?
--------------
``BP_Vehicle.PhysicsBody`` is a ``VehicleBodyComponent_RL`` with
``BodyType = Kinematic``.  Contacts come from four ``SuspensionSpringComponent2D``
sensors, not from rigid-body dynamics, so the car is moved by game code and the
ball simply bounces off an (effectively infinite-mass) moving box.

This class reproduces that: the body is kinematic, its velocity is produced by
the drive / jump / dodge / boost model below, and four downward probes emulate
the suspension springs for ground detection and surface alignment.
"""

from __future__ import annotations

import math

from Box2D import b2BodyDef, b2FixtureDef, b2PolygonShape, b2Vec2, b2_kinematicBody
from .arena_spec import ArenaSpec
from .curves import BRAKE_FORCE, NORMALIZED_DRIVE_FORCE
from .data import CFG, arena_spec
from .world import (
    category_bit,
    mask_for,
    raycast,
    to_m,
    vec_to_m,
)

D = CFG["vehicle"]["drive"]
J = CFG["vehicle"]["jump"]
DI = CFG["vehicle"]["dodge"]
AIR = CFG["vehicle"]["air"]
CAL = CFG["calibration"]
BOOST = CFG["boost"]
PHYS = CFG["vehicle"]["default_physics_data"]

ACCEL_UNIT = float(CAL["drive_accel_unit_cm_s2"])          # 100 cm/s^2 per scaler
IMPULSE_UNIT = float(CAL["jump_impulse_unit_cm_s"])        # 100 cm/s per scaler
AIR_TORQUE_ACCEL = float(CAL["air_torque_accel_rad_s2"])   # rad/s^2 per input
ROLL_RESIST = 900.0                                        # cm/s^2 when coasting
ALIGN_RATE = 18.0                                          # 1/s surface alignment
RIDE_HEIGHT = 5.0                                          # cm above surface

SUSPENSION_LENGTH = float(PHYS["suspension_length_cm"])
SUSP_X, SUSP_Y = PHYS["suspension_distance_from_origin_cm"]

GROUND_MASK = (
    category_bit("StaticLevel")
    | category_bit("StaticLevel_CarOnly")
    | category_bit("NonStickyStatic")
    | category_bit("Goal")
)


def _lerp_angle(a: float, b: float, t: float) -> float:
    d = (b - a + math.pi) % (2 * math.pi) - math.pi
    return a + d * t


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _move_toward(v: float, target: float, step: float) -> float:
    if v < target:
        return min(v + step, target)
    return max(v - step, target)


class Vehicle:
    def __init__(self, world, x_cm: float, y_cm: float, angle: float = 0.0,
                 team: str = "blue", arena: ArenaSpec | str | None = None):
        self.world = world
        self.team = team
        self.attack_dir = 1.0 if team == "blue" else -1.0
        # The arena spec drives the analytic clamp; it must be the *selected*
        # field, not a global default, or the car can pass through a wall.
        self.arena: ArenaSpec = arena_spec(arena)

        body_def = b2BodyDef(
            type=b2_kinematicBody,
            position=vec_to_m(x_cm, y_cm),
            angle=angle,
            bullet=True,
        )
        self.body = world.CreateBody(body_def)
        poly_cm = PHYS["body_polygon_cm"]
        shape = b2PolygonShape(vertices=[vec_to_m(x, y) for x, y in poly_cm])
        fd = b2FixtureDef(
            shape=shape,
            density=float(PHYS["fixture_density"]),
            friction=float(PHYS["fixture_friction"]),
            restitution=float(PHYS["fixture_restitution"]),
            categoryBits=category_bit("Car"),
            maskBits=mask_for("Car"),
        )
        self.body.CreateFixture(fd)

        xs = [v[0] for v in poly_cm]
        ys = [v[1] for v in poly_cm]
        self.half_len = max(abs(min(xs)), abs(max(xs)))
        self.bottom = -min(ys)
        self.top = max(ys)

        self.reset(x_cm, y_cm, angle)

    # ------------------------------------------------------------------
    def reset(self, x_cm: float, y_cm: float, angle: float = 0.0) -> None:
        self.body.transform = (vec_to_m(x_cm, y_cm), angle)
        self.body.linearVelocity = b2Vec2(0.0, 0.0)
        self.pos = [x_cm, y_cm]
        self.vel = [0.0, 0.0]
        self.angle = angle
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

    # ------------------------------------------------------------------
    @property
    def right(self) -> tuple[float, float]:
        return (math.cos(self.angle), math.sin(self.angle))

    @property
    def up(self) -> tuple[float, float]:
        return (-math.sin(self.angle), math.cos(self.angle))

    def _probe(self):
        """Raycast down from the two axle lines; distances are from the body centre."""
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
                dist = frac * length
                hits.append((dist, (point.x * 100.0, point.y * 100.0), (normal.x, normal.y)))
        return hits

    # ------------------------------------------------------------------
    def pre_step(self, dt: float, action: dict) -> None:
        pos = self.body.position
        self.pos = [pos.x * 100.0, pos.y * 100.0]
        self.angle = self.body.angle

        move = float(action.get("move", 0.0))
        jump = bool(action.get("jump", False))
        boost = bool(action.get("boost", False))
        roll = float(action.get("roll", 0.0))

        hits = self._probe()
        was_grounded = self.grounded
        if self.air_lock > 0.0:
            self.air_lock = max(0.0, self.air_lock - dt)
        if hits:
            nx0 = sum(h[2][0] for h in hits)
            ny0 = sum(h[2][1] for h in hits)
            ln0 = math.hypot(nx0, ny0) or 1.0
            n0 = (nx0 / ln0, ny0 / ln0)
        else:
            n0 = (0.0, 1.0)
        moving_away = (self.vel[0] * n0[0] + self.vel[1] * n0[1]) > 40.0
        self.grounded = bool(hits) and self.air_lock <= 0.0 and not moving_away

        if hits:
            closest = min(h[0] for h in hits)
            near = [h for h in hits if h[0] <= closest + 12.0]
            nx = sum(h[2][0] for h in near)
            ny = sum(h[2][1] for h in near)
            ln = math.hypot(nx, ny) or 1.0
            self.normal = (nx / ln, ny / ln)

        if self.grounded:
            self.air_time = 0.0
            self.jumps_used = 0
            n = self.normal
            t = (n[1], -n[0])
            # align the car with the surface
            target = math.atan2(n[1], n[0]) - math.pi / 2
            self.angle = _lerp_angle(self.angle, target, min(1.0, ALIGN_RATE * dt))
            self.angvel = 0.0

            vn = self.vel[0] * n[0] + self.vel[1] * n[1]
            vt = self.vel[0] * t[0] + self.vel[1] * t[1]
            # remove the component pushing into / away from the surface
            self.vel = [self.vel[0] - n[0] * vn, self.vel[1] - n[1] * vn]

            max_speed = float(D["max_drive_speed_cm_s"])
            boosting = boost and self.boost > 0.0
            limit = float(BOOST["speed_cap_cm_s"]) if boosting else max_speed

            if abs(vt) > limit:
                # above the current cap (e.g. boost just ended): bleed off smoothly
                vt = _move_toward(vt, math.copysign(limit, vt), 1500.0 * dt)
            elif abs(move) > 0.05:
                if move * vt < -1.0:
                    force = BRAKE_FORCE(min(abs(vt), 6000.0))
                    decel = float(D["brake_force_scaler"]) * ACCEL_UNIT * force * min(1.0, abs(move))
                    vt = _move_toward(vt, 0.0, decel * dt)
                else:
                    f = NORMALIZED_DRIVE_FORCE(min(abs(vt) / max_speed, 1.0))
                    accel = float(D["move_force_scaler"]) * ACCEL_UNIT * f
                    vt += accel * move * dt
                    vt = _clamp(vt, -limit, limit)
            else:
                vt = _move_toward(vt, 0.0, ROLL_RESIST * dt)

            # gravity along the tangent (matters on slopes / walls)
            vt += -980.0 * t[1] * dt

            self.vel = [t[0] * vt, t[1] * vt]

            if jump:
                self._jump(self.normal, move)
            elif boost and self.boost > 0.0:
                fwd = self.right
                if move < -0.05:
                    fwd = (-fwd[0], -fwd[1])
                self._apply_boost(fwd, dt)

            self.vel = self._cap_speed(self.vel, float(D["hard_velocity_cap_cm_s"]))
        else:
            self.air_time += dt
            if not was_grounded:
                self.jumps_used = max(self.jumps_used, 1)

            self.vel[1] -= 980.0 * dt

            # air control
            control = move if abs(move) > 0.05 else roll
            self.angvel += control * AIR_TORQUE_ACCEL * dt
            self.angvel -= self.angvel * float(AIR["air_damping"]) * dt
            max_ang = math.radians(3600.0)
            self.angvel = _clamp(self.angvel, -max_ang, max_ang)
            self.angle += self.angvel * dt

            if jump:
                self._air_jump(move)

            if boost and self.boost > 0.0:
                self._apply_boost(self.right, dt)

            self.vel = self._cap_speed(self.vel, float(D["hard_velocity_cap_cm_s"]))

        # sustained jump thrust (JumpForceTime)
        if self.jump_thrust > 0.0:
            step = min(dt, self.jump_thrust)
            self.vel[0] += self.jump_axis[0] * float(J["jump_force_scale"]) * IMPULSE_UNIT * step
            self.vel[1] += self.jump_axis[1] * float(J["jump_force_scale"]) * IMPULSE_UNIT * step
            self.jump_thrust -= step

        # ball hard cap for the car
        self.vel = self._cap_speed(self.vel, float(D["hard_velocity_cap_cm_s"]))

        self.body.transform = (vec_to_m(self.pos[0], self.pos[1]), self.angle)
        self.body.linearVelocity = b2Vec2(to_m(self.vel[0]), to_m(self.vel[1]))

    # ------------------------------------------------------------------
    def post_step(self, dt: float) -> None:
        pos = self.body.position
        self.pos = [pos.x * 100.0, pos.y * 100.0]
        hits = self._probe()
        if hits:
            nx = sum(h[2][0] for h in hits)
            ny = sum(h[2][1] for h in hits)
            ln = math.hypot(nx, ny) or 1.0
            n = (nx / ln, ny / ln)
            moving_away = (self.vel[0] * n[0] + self.vel[1] * n[1]) > 40.0
            if not moving_away:
                closest = min(h[0] for h in hits)
                near = [h for h in hits if h[0] <= closest + 12.0]
                avg_dist = sum(h[0] for h in near) / len(near)
                corr = avg_dist - (self.bottom + RIDE_HEIGHT)
                self.pos[0] -= n[0] * corr
                self.pos[1] -= n[1] * corr

        self._resolve_bounds()

        self.body.transform = (vec_to_m(self.pos[0], self.pos[1]), self.angle)
        v = self.vel
        self.body.linearVelocity = b2Vec2(to_m(v[0]), to_m(v[1]))

    # ------------------------------------------------------------------
    def _resolve_bounds(self) -> None:
        """Keep the kinematic car inside the arena.

        Box2D never solves contacts between kinematic and static bodies, so the
        car would otherwise drive straight through the level.  The arena is a
        rectangle with a goal notch at each end, which makes the clamp exact.
        """
        a = self.arena.half_width_cm
        d = self.arena.goal_depth_cm
        g = self.arena.goal_height_cm
        c = self.arena.ceiling_cm
        hl = self.half_len
        bottom, top = self.bottom, self.top

        x, y = self.pos
        vx, vy = self.vel

        if abs(x) <= a:
            ymin, ymax = bottom, c - top
        else:
            ymin, ymax = bottom, g - top
        if y < ymin:
            y, vy = ymin, max(vy, 0.0)
        elif y > ymax:
            y, vy = ymax, min(vy, 0.0)

        limit = a + d - hl
        if y + top > g:
            limit = a - hl
        if x > limit:
            x, vx = limit, min(vx, 0.0)
        elif x < -limit:
            x, vx = -limit, max(vx, 0.0)

        self.pos = [x, y]
        self.vel = [vx, vy]

    # ------------------------------------------------------------------
    def _jump(self, normal: tuple[float, float], move: float) -> None:
        self.jumps_used = 1
        speed = float(J["jump_impulse_scale"]) * IMPULSE_UNIT
        # cancel part of the velocity along the jump axis (JumpVelocityCancelScaler)
        cancel = float(J["jump_velocity_cancel_scaler"])
        vn = self.vel[0] * normal[0] + self.vel[1] * normal[1]
        if vn < 0:
            self.vel[0] -= normal[0] * vn * cancel
            self.vel[1] -= normal[1] * vn * cancel
        self.vel[0] += normal[0] * speed
        self.vel[1] += normal[1] * speed
        self.jump_axis = normal
        self.jump_thrust = float(J["jump_force_time_s"])
        self.air_lock = 0.14
        self.grounded = False

    def _air_jump(self, move: float) -> None:
        if self.jumps_used <= 1:
            self.jumps_used = 2
            speed = float(J["jump_impulse_scale"]) * IMPULSE_UNIT * float(CAL["double_jump_scale"])
            up = self.up
            self.vel[0] += up[0] * speed
            self.vel[1] += up[1] * speed
            self.jump_axis = up
            self.jump_thrust = float(J["jump_force_time_s"]) * 0.5
        elif self.jumps_used == 2:
            self.jumps_used = 3
            direction = self.right if move >= 0 else (-self.right[0], -self.right[1])
            if abs(move) < 0.05:
                direction = self.right
            speed = float(CAL["dodge_speed_cm_s"])
            cap = float(DI["di_speed_cap_cm_s"])
            speed = min(speed, cap)
            self.vel = [direction[0] * speed, direction[1] * speed]
            down = float(DI["di_free_fall_impulse_down"])
            self.vel[1] -= 980.0 * down
            self.angvel = -12.0 if move >= 0 else 12.0

    def _apply_boost(self, direction: tuple[float, float], dt: float) -> None:
        accel = float(BOOST["acceleration_cm_s2"])
        self.vel[0] += direction[0] * accel * dt
        self.vel[1] += direction[1] * accel * dt
        self.boost = max(0.0, self.boost - float(BOOST["consumption_per_second"]) * dt)
        speed_cap = float(BOOST["speed_cap_cm_s"])
        speed = math.hypot(self.vel[0], self.vel[1])
        if speed > speed_cap:
            k = speed_cap / speed
            self.vel[0] *= k
            self.vel[1] *= k

    @staticmethod
    def _cap_speed(vel, cap: float):
        s = math.hypot(vel[0], vel[1])
        if s > cap and s > 0:
            k = cap / s
            return [vel[0] * k, vel[1] * k]
        return vel

    # ------------------------------------------------------------------
    def to_cm(self) -> tuple[float, float, float]:
        p = self.body.position
        return p.x * 100.0, p.y * 100.0, self.body.angle

    def velocity_cm(self) -> tuple[float, float]:
        v = self.body.linearVelocity
        return v.x * 100.0, v.y * 100.0
