"""Run a ScreenEnv's physics in C++ (phase 3, milestone D).

``enable_fast_physics(env)``: after every reset the env's freshly built
pybox2d world is exported to a gsbsim.Sim (fast/gsbsim/world_export.py) and
the env's ``world``, ``ball``, ``cars`` and ``listener`` are replaced by thin
proxies backed by that Sim.  All the Python orchestration stays exactly as it
is (ActionV2Env._physics_step, the shot layer, the rewards, the school, the
opponents, the wrappers): only the physics underneath moves to C++.

The proxies expose the same attributes and methods the Python code uses, with
the same numbers (float32 body state, float64 car state), so the env is
bit-for-bit the env of before (fast/gsbsim/check_env.py).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import gsbsim  # noqa: E402
from car_bridge import EVENT_BITS, PARAMS, action_args, constants, state  # noqa: E402
from world_export import export_world  # noqa: E402

from mechanics.contact import CarBallContact  # noqa: E402

TEAMS = ("blue", "orange")
_EVENT_NAMES = {bit: name for name, bit in EVENT_BITS.items()}
_EVENT_VALUES = {"boost_rejected": "no_fuel", "jump_rejected": "no_jump_or_flip"}


class Vec:
    """A read-only b2Vec2 stand-in (float32 values as Python floats)."""

    __slots__ = ("x", "y")

    def __init__(self, x: float, y: float) -> None:
        self.x, self.y = x, y

    def __getitem__(self, i: int) -> float:
        return (self.x, self.y)[i]

    def __iter__(self):
        yield self.x
        yield self.y

    def __len__(self) -> int:
        return 2

    def __repr__(self) -> str:
        return f"Vec({self.x}, {self.y})"


def _xy(v: Any) -> tuple[float, float]:
    if hasattr(v, "x"):
        return float(v.x), float(v.y)
    return float(v[0]), float(v[1])


class BodyProxy:
    """A pybox2d body stand-in for the ball and the car bodies."""

    def __init__(self, sim: Any, index: int, user_data: Any = None) -> None:
        self._sim, self._i = sim, index
        self.userData = user_data

    @property
    def position(self) -> Vec:
        s = self._sim.state(self._i)
        return Vec(s[0], s[1])

    @position.setter
    def position(self, v: Any) -> None:   # pybox2d: SetTransform(position, angle)
        x, y = _xy(v)
        self._sim.set_transform(self._i, x, y, self._sim.state(self._i)[2])

    @property
    def angle(self) -> float:
        return self._sim.state(self._i)[2]

    @property
    def fixtures(self) -> list:
        return [_FixtureProxy(self._sim, self._i, k) for k in range(self._sim.fixture_count(self._i))]

    @property
    def linearVelocity(self) -> Vec:   # noqa: N802
        s = self._sim.state(self._i)
        return Vec(s[3], s[4])

    @linearVelocity.setter
    def linearVelocity(self, v: Any) -> None:   # noqa: N802
        x, y = _xy(v)
        self._sim.lin_vel(self._i, x, y)

    @property
    def angularVelocity(self) -> float:   # noqa: N802
        return self._sim.state(self._i)[5]

    @angularVelocity.setter
    def angularVelocity(self, w: float) -> None:   # noqa: N802
        self._sim.ang_vel(self._i, float(w))

    @property
    def awake(self) -> bool:
        return self._sim.state(self._i)[6]

    @awake.setter
    def awake(self, flag: bool) -> None:
        self._sim.set_awake(self._i, bool(flag))

    @property
    def transform(self) -> tuple:
        s = self._sim.state(self._i)
        return (Vec(s[0], s[1]), s[2])

    @transform.setter
    def transform(self, value: Any) -> None:
        x, y = _xy(value[0])
        self._sim.set_transform(self._i, x, y, float(value[1]))

    @property
    def gravityScale(self) -> float:   # noqa: N802
        return self._sim.gravity_scale(self._i)

    @gravityScale.setter
    def gravityScale(self, g: float) -> None:   # noqa: N802
        self._sim.gravity_scale(self._i, float(g))

    @property
    def mass(self) -> float:
        return self._sim.mass(self._i)[0]

    def ApplyLinearImpulse(self, impulse: Any, point: Any, wake: bool) -> None:   # noqa: N802
        ix, iy = _xy(impulse)
        px, py = _xy(point)
        self._sim.impulse(self._i, ix, iy, px, py, bool(wake))


class _Filter:
    def __init__(self, cat: int, mask: int, group: int) -> None:
        self.categoryBits, self.maskBits, self.groupIndex = cat, mask, group


class _FixtureProxy:
    def __init__(self, sim: Any, body: int, k: int) -> None:
        self._sim, self._b, self._k = sim, body, k

    @property
    def filterData(self) -> _Filter:   # noqa: N802
        return _Filter(*self._sim.filter(self._b, self._k))

    @filterData.setter
    def filterData(self, f: Any) -> None:   # noqa: N802
        self._sim.filter(self._b, self._k, int(f.categoryBits), int(f.maskBits), int(f.groupIndex))


class _LiveVec:
    """car.pos / car.vel: a list that writes through to the C++ car (shots do car.vel[0] -= ...)."""

    __slots__ = ("_c", "_i")

    def __init__(self, c: Any, i: int) -> None:
        self._c, self._i = c, i

    def __getitem__(self, k: int) -> float:
        return self._c.geti(self._i)[k]

    def __setitem__(self, k: int, v: float) -> None:
        self._c.setc(self._i, int(k), float(v))

    def __iter__(self):
        return iter(self._c.geti(self._i))

    def __len__(self) -> int:
        return 2

    def __repr__(self) -> str:
        return repr(list(self._c.geti(self._i)))


_FIELDS = gsbsim.Car.field_names()
_IDX = {n: i for i, n in enumerate(_FIELDS)}
#: Python attribute -> C++ field
_ALIAS = {
    "_team_facing": "team_facing", "_stick": "stick", "_stick_frames": "stick_frames", "_detach_v": "detach_v",
    "_draws": "draws", "_jump_prev": "jump_prev", "last_dodge_local_dir": "last_dodge_local",
    "last_dodge_world_dir": "last_dodge_world", "_air_roll_last_time": "air_roll_last_time",
    "_flip_reset_cooldown": "flip_reset_cooldown", "_was_airborne_for": "was_airborne_for",
    "_landing_count": "landing_count", "_grounded_at_pre": "grounded_at_pre", "_coyote_time": "coyote_time",
    "_tip_rest_s": "tip_rest_s",
}
_LIVE = {"pos", "vel"}


class CarProxy:
    """A MechanicsVehicle stand-in backed by gsbsim.Car."""

    def __init__(self, sim: Any, index: int, pycar: Any) -> None:
        c = gsbsim.Car(sim, index, constants(pycar))
        c.load(state(pycar))
        d = self.__dict__
        d["_c"] = c
        d["body"] = BodyProxy(sim, index, pycar.team)
        for k in ("team", "arena", "half_len", "bottom", "top", "_poly_local", "attack_dir"):
            if hasattr(pycar, k):
                d[k] = getattr(pycar, k)
        d["_params"] = pycar.params

    # -- the C++ fields -------------------------------------------------
    def __getattr__(self, name: str) -> Any:
        f = _ALIAS.get(name, name)
        i = _IDX.get(f)
        if i is None:
            raise AttributeError(name)
        if f in _LIVE:
            return _LiveVec(self._c, i)
        v = self._c.geti(i)
        return v

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "params":
            self.__dict__["_params"] = value
            self._c.set_params({k: float(getattr(value, k)) for k in PARAMS})
            return
        f = _ALIAS.get(name, name)
        i = _IDX.get(f)
        if i is None:
            self.__dict__[name] = value
            return
        if f in ("pos", "vel", "normal", "jump_axis", "stick", "last_dodge_local", "last_dodge_world"):
            value = (float(value[0]), float(value[1]))
        self._c.seti(i, value)

    @property
    def params(self) -> Any:
        return self.__dict__["_params"]

    @property
    def _tip_prev_pos(self) -> Any:
        return self._c.geti(_IDX["tip_prev"]) if self._c.geti(_IDX["has_tip_prev"]) else None

    @property
    def last_action_events(self) -> dict:
        ev = self._c.events()
        out = {}
        for bit in sorted(_EVENT_NAMES):
            if ev & (1 << bit):
                n = _EVENT_NAMES[bit]
                out[n] = _EVENT_VALUES.get(n, True)
        return out

    # -- frames ---------------------------------------------------------
    @property
    def _logical_offset(self) -> float:
        return 0.0 if self.facing > 0 else math.pi

    @property
    def _nose_sign(self) -> float:
        return self.facing

    @property
    def turn_progress(self) -> float:
        tt = self.turn_timer
        if tt <= 0.0 or self.params.turn_time <= 0.0:
            return 0.0
        return 1.0 - tt / self.params.turn_time

    @property
    def right(self) -> tuple[float, float]:
        a = self.angle
        return (math.cos(a), math.sin(a))

    @property
    def up(self) -> tuple[float, float]:
        a = self.angle
        return (-math.sin(a), math.cos(a))

    @property
    def forward(self) -> tuple[float, float]:
        a = self.angle + self._logical_offset
        return (math.cos(a), math.sin(a))

    @property
    def logical_angle(self) -> float:
        return self.angle + self._logical_offset

    def to_cm(self) -> tuple[float, float, float]:
        p = self.body.position
        return p.x * 100.0, p.y * 100.0, self.logical_angle

    def velocity_cm(self) -> tuple[float, float]:
        v = self.body.linearVelocity
        return v.x * 100.0, v.y * 100.0

    def wheel_points(self):
        from mechanics.vehicle import SUSP_X

        a = self.angle
        c, s = math.cos(a), math.sin(a)
        pos = tuple(self.pos)
        points = []
        for sx in (-SUSP_X, SUSP_X):
            lx, ly = sx, -self.bottom
            points.append((pos[0] + c * lx - s * ly, pos[1] + s * lx + c * ly))
        return points[0], points[1]

    def ball_surface_distance(self, ball_center, ball_radius: float) -> float:
        pos = tuple(self.pos)
        dx = ball_center[0] - pos[0]
        dy = ball_center[1] - pos[1]
        return max(0.0, math.hypot(dx, dy) - self.half_len - float(ball_radius))

    # -- the mechanics (C++) ----------------------------------------------
    def pre_step(self, dt: float, action: dict) -> None:
        self._c.pre_step(float(dt), *action_args(action))

    def post_step(self, dt: float) -> None:
        self._c.post_step(float(dt))

    def reset(self, x_cm: float, y_cm: float, angle: float = 0.0) -> None:
        self._c.reset(float(x_cm), float(y_cm), float(angle))

    def set_pose(self, x_cm: float, y_cm: float, angle: float = 0.0, vx_cm_s: float = 0.0, vy_cm_s: float = 0.0,
                 angular_velocity: float = 0.0, *, jumps_used: int = 1, boost: float | None = None,
                 grounded: bool = False) -> None:
        self._c.set_pose(float(x_cm), float(y_cm), float(angle), float(vx_cm_s), float(vy_cm_s),
                         float(angular_velocity), int(jumps_used), None if boost is None else float(boost),
                         bool(grounded))

    def observe_ball_contact(self, ball_center, ball_radius: float, contact_point, step: int):
        r = self._c.observe_ball_contact(float(ball_center[0]), float(ball_center[1]), float(ball_radius),
                                         contact_point is not None)
        return (None, "stall", "flip_reset")[r]


def _install_fields() -> None:
    names = {n: n for n in _IDX}
    names.update({alias: f for alias, f in _ALIAS.items()})
    for attr, f in names.items():
        if attr in ("params",) or attr in CarProxy.__dict__:
            continue
        i = _IDX[f]
        if f in _LIVE:
            setattr(CarProxy, attr, property(lambda self, i=i: _LiveVec(self._c, i),
                                             lambda self, v, a=attr: CarProxy.__setattr__(self, a, v)))
        else:
            setattr(CarProxy, attr, property(lambda self, i=i: self._c.geti(i),
                                             lambda self, v, a=attr: CarProxy.__setattr__(self, a, v)))


_install_fields()


class WorldProxy:
    def __init__(self, sim: Any) -> None:
        self._sim = sim
        self.contactListener = None

    def Step(self, dt: float, vel_iters: int, pos_iters: int) -> None:   # noqa: N802
        self._sim.step(float(dt), int(vel_iters), int(pos_iters))


class ListenerProxy:
    """mechanics.contact.MechanicsContactListener backed by the C++ listener."""

    def __init__(self, sim: Any, override: Any) -> None:
        self._sim = sim
        self._override = override

    @property
    def ball_static_restitution(self) -> Any:
        return self._override

    @ball_static_restitution.setter
    def ball_static_restitution(self, v: Any) -> None:
        # applied (mechanics/contact.py, fixed 2026-12-13)
        self._override = v
        self._sim.ball_static_override(v)

    @property
    def step(self) -> int:
        return self._sim.listener_step()

    _injected: Any = None   # a list assigned to new_contacts (tests), kept until the next clear

    def begin_step(self) -> None:
        self._injected = None
        self._sim.begin_step()

    def clear(self) -> None:
        self._injected = None
        self._sim.clear_new()

    def contacts_this_step(self, max_age_steps: int = 3) -> list:
        return [CarBallContact(*t) for t in self._sim.contacts(int(max_age_steps))]

    @property
    def new_contacts(self) -> list:
        if self._injected is not None:
            return self._injected
        return [CarBallContact(*t) for t in self._sim.new_contacts()]

    @new_contacts.setter
    def new_contacts(self, value: list) -> None:
        self._injected = value

    @property
    def active_teams(self) -> tuple:
        return self._sim.active_teams()


def _inner(env: Any) -> Any:
    from envs.screen_env import ScreenEnv

    e = env
    while not isinstance(e, ScreenEnv):
        e = e.env
    return e


def swap_to_cpp(e: Any) -> None:
    """Move a just-reset env's physics into a new gsbsim.Sim (proxies in place)."""
    sim, names = export_world(e)
    sim.listen(names["ball"], names["blue"], names["orange"], int(e.listener.step))
    override = getattr(e.listener, "ball_static_restitution", None)
    cars = {t: CarProxy(sim, names[t], e.cars[t]) for t in TEAMS}
    e._gsbsim = sim
    e.world = WorldProxy(sim)
    e.ball = BodyProxy(sim, names["ball"], "ball")
    e.cars = cars
    e.listener = ListenerProxy(sim, override)


def enable_fast_physics(env: Any) -> Any:
    """Switch one env (or a wrapper around it) to the C++ physics, from its next reset on."""
    e = _inner(env)
    if getattr(e, "_gsbsim_on", False):
        return env
    original_reset = e.reset

    def reset_fast(*args, **kwargs):
        out = original_reset(*args, **kwargs)
        swap_to_cpp(e)
        return out

    e.reset = reset_fast
    e._gsbsim_on = True
    return env
