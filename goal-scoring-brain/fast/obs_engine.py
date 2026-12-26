"""Plug the C++ observation engine (fast/gsbfast.cpp) into a ScreenEnv.

``enable_fast_obs(env)`` swaps the env's screen projector and its two live
observation bridges for thin proxies backed by one C++ ``ObsEngine``, and
replaces ``_obs`` / ``observation_for`` on that env instance.  Nothing else
changes: the physics, the action bridge, the wrappers, the random streams.
The class ScreenEnv and every file it uses stay as they are; an env without
the switch is exactly the env of before.

The C++ engine must reproduce the Python pipeline bit for bit
(fast/check_equivalence.py).  Call ``enable_fast_obs`` right after the env is
built and configured, before its first reset.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import gsbfast  # noqa: E402

from envs.screen_env import ScreenEnv  # noqa: E402
from observations.mirror import MIRROR_SIGN  # noqa: E402
from observations.screen import ScreenProjector  # noqa: E402
from observations.v3 import ObservationV3  # noqa: E402

_NAN = float("nan")


class _Shadow:
    """bridge.shadow: only note_action is used by the env."""

    def __init__(self, engine: Any, seat: int) -> None:
        self._engine, self._seat = engine, seat

    def note_action(self, action: Any, now_s: float, jump_held: bool, boost_held: bool) -> None:
        v = [int(x) for x in action]
        if len(v) != 4:
            raise ValueError("the fast engine takes Action V3 (4 values) only")
        self._engine.note_action(self._seat, v[0], v[1], v[2], v[3], float(now_s),
                                 bool(jump_held), bool(boost_held))


class _Calibration:
    """bridge.calibration: the env writes ground_override_px (the engine takes it itself)."""

    ground_override_px = None


class FastBridge:
    """Stands in for live.bridge.ObservationBridge inside the training env."""

    def __init__(self, engine: Any, seat: int, team: str, heading_mode: str, velocity_mode: str,
                 mirror: bool) -> None:
        self._engine, self._seat = engine, seat
        self.agent_team = team
        self._heading_mode, self._velocity_mode = heading_mode, velocity_mode
        self._default_heading = 0.0
        self.shadow = _Shadow(engine, seat)
        self.calibration = _Calibration()
        engine.seat_init(seat, int(team == "blue"), heading_mode == "window",
                         velocity_mode == "window", bool(mirror), _NAN)

    def _modes(self) -> None:
        self._engine.seat_modes(self._seat, self._heading_mode == "window",
                                self._velocity_mode == "window")

    @property
    def heading_mode(self) -> str:
        return self._heading_mode

    @heading_mode.setter
    def heading_mode(self, mode: str) -> None:
        self._heading_mode = mode
        self._modes()

    @property
    def velocity_mode(self) -> str:
        return self._velocity_mode

    @velocity_mode.setter
    def velocity_mode(self, mode: str) -> None:
        self._velocity_mode = mode
        self._modes()

    @property
    def default_heading(self) -> float:
        return self._default_heading

    @default_heading.setter
    def default_heading(self, value: float) -> None:
        self._default_heading = float(value)
        self._engine.set_default_heading(self._seat, float(value))

    def reset(self) -> None:
        self._engine.seat_reset(self._seat)


class FastProjector(ScreenProjector):
    """The projector's settings and random stream stay here; its state is in C++."""

    def __init__(self, base: ScreenProjector, engine: Any) -> None:
        super().__init__(base.camera, base.rng)
        self.position_noise_cm = base.position_noise_cm
        self.absolute_ground = base.absolute_ground
        self.ground_offset_sigma_px = base.ground_offset_sigma_px
        self.ground_jitter_px = base.ground_jitter_px
        self._engine = engine

    def reset(self) -> None:
        self._engine.projector_reset(self.rng.bit_generator.capsule, bool(self.absolute_ground),
                                     float(self.ground_offset_sigma_px))

    def project(self, snapshot: Any):  # noqa: ARG002
        raise RuntimeError("FastProjector: the C++ engine renders the screen (fast/obs_engine.py)")


def _inner(env: Any) -> ScreenEnv:
    e = env
    while not isinstance(e, ScreenEnv):
        e = e.env
    return e


def _camera_tuple(cam: Any) -> tuple:
    return tuple(float(v) for v in (
        cam.viewport_w, cam.viewport_h, cam.cm_per_px, cam.follow_gain, cam.origin_jitter_px,
        cam.vertical_gain_px_per_cm, cam.ground_y_px, cam.ball_size_bias, cam.ball_size_x_gain,
        cam.ball_size_y_gain, cam.jitter_px, cam.scale_drift_pct, cam.scale_drift_frames))


def enable_fast_obs(env: Any) -> Any:
    """Switch one env (or a wrapper around it) to the C++ observation engine."""
    e = _inner(env)
    if getattr(e, "_fast_engine", None) is not None:
        return env
    if e._opponent_observation_bridge is not None or e._screen_frames != 0:
        raise RuntimeError("enable_fast_obs: call it before the env's first reset")
    if not isinstance(e.observation_v3, ObservationV3):
        raise RuntimeError("enable_fast_obs: the env must use ObservationV3")
    geo = e.bridge._geometry
    gc = geo["goal_centres"]
    geometry = (float(geo["half_width_cm"]), float(geo["ceiling_cm"]),
                float(gc["blue"][0]), float(gc["blue"][1]), float(gc["orange"][0]), float(gc["orange"][1]))
    keep = tuple(int(i) for i in e.observation_v3.index_map)
    sign = tuple(float(s) for s in MIRROR_SIGN)
    engine = gsbfast.ObsEngine(_camera_tuple(e.camera), geometry, keep, sign)

    old = e.bridge
    bridge = FastBridge(engine, 0, e.agent_team, old.heading_mode, old.velocity_mode,
                        bool(e.mirror_blue and e.agent_team == "blue"))
    bridge.default_heading = float(old.default_heading)
    e.bridge = bridge
    e.projector = FastProjector(e.projector, engine)
    e._fast_engine = engine

    def _state(team: str, now_s: float) -> tuple:
        agent = e.cars[e.agent_team]
        opp = e.cars[e.opponent_team]
        own = e.cars[team]
        p = e.ball.position
        ax, ay, aa = agent.to_cm()
        ox, oy, oa = opp.to_cm()
        proj = e.projector
        nx, ny = proj.position_noise_cm
        other = e.opponent_team if team == e.agent_team else e.agent_team
        return (p.x * 100.0, p.y * 100.0,
                float(ax), float(ay), float(aa), float(getattr(agent, "turn_progress", 0.0)),
                float(ox), float(oy), float(oa), float(getattr(opp, "turn_progress", 0.0)),
                bool(own.flip_available), float(own.boost),
                float(nx), float(ny), bool(proj.absolute_ground), float(proj.ground_jitter_px),
                bool(e.absolute_ground), float(now_s),
                int(e.score[team]), int(e.score[other]), float(int(e.max_steps)))

    def _obs_fast() -> np.ndarray:
        e._screen_frames += 1
        obs, heading = engine.observe(0, e.projector.rng.bit_generator.capsule,
                                      _state(e.agent_team, e._screen_frames / 30.0))
        e._heading_rad = float(round(heading, 4))
        return obs

    def observation_for_fast(team: str) -> np.ndarray:
        if team == e.agent_team:
            return e._obs()
        if e._opponent_observation_bridge is None:
            ob = FastBridge(engine, 1, team, getattr(e, "heading_mode", "velocity"),
                            getattr(e, "velocity_mode", "frame"), bool(e.mirror_blue and team == "blue"))
            if e.mirror_blue and team == "blue":
                ob.default_heading = math.pi
                ob.reset()
            e._opponent_observation_bridge = ob
        obs, heading = engine.observe(1, e.projector.rng.bit_generator.capsule,
                                      _state(team, e._screen_frames / 30.0))
        e._opponent_heading_rad = float(round(heading, 4))
        return obs

    e._obs = _obs_fast
    e.observation_for = observation_for_fast
    opp = getattr(e, "_opponent_policy_v2", None)
    if opp is not None and type(opp).__name__ == "PolicyOpponent":
        enable_fast_policy(opp)
    return env


def _policy_net(policy: Any, normaliser: Any) -> Any:
    """One C++ copy of a (policy, normaliser) pair, kept on the policy object."""
    cached = getattr(policy, "_gsbfast_net", None)
    if cached is not None and cached[0] is normaliser:
        return cached[1]
    n = len(policy.hidden_sizes)
    net = gsbfast.PolicyNet([policy.params[f"W{i}"] for i in range(n)],
                            [policy.params[f"b{i}"] for i in range(n)],
                            policy.params["Wp"], policy.params["bp"], tuple(policy.action_dims),
                            normaliser.mean, normaliser.var, float(normaliser.clip))
    policy._gsbfast_net = (normaliser, net)
    return net


def enable_fast_policy(opp: Any) -> None:
    """training.opponents.PolicyOpponent.act with the C++ policy (same draws)."""
    net = _policy_net(opp.policy, opp.normaliser)

    def act(env: Any) -> np.ndarray:
        if opp._last is not None and opp._step % opp.decide_every != 0:
            opp._step += 1
            return opp._last
        opp._step += 1
        obs = env.observation_for(opp.team)
        x = opp.memory.build(obs) if opp.memory is not None else obs
        acts, _logits = net.act(np.asarray(x), opp.rng.bit_generator.capsule, bool(opp.greedy))
        action = np.asarray(acts, dtype=np.int64)
        if opp.memory is not None:
            opp.memory.commit(obs, action)
        opp._last = action
        return action

    opp.act = act
