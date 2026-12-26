"""Optional robustness switches for training (GSB-TRAINING-RESEARCH.md R1, R4).

Both are OFF by default; an env built without them is byte-identical to before.

* **Physics randomisation (R1)**: per episode, every parameter the in-game
  probes could only pin to a range (GSB-SIM-MATCH-GAME.md) is drawn inside
  that range and held for the episode, for BOTH cars and the ball.
  ``width`` scales the ranges (1.0 = the measured ranges, 0.5 = half width
  around the calibrated value, 0 = off).
* **Observation noise (R4)**: tracker-like Gaussian position noise on the
  car, opponent and ball, added BEFORE the live ObservationBridge, so its
  velocity estimate is computed from noisy positions exactly as live.  The
  per-episode sigma is ``scale x U[1, 2] x (5 cm, 13 cm)`` (the noise of the
  resting car in the four in-game probes).

Every draw comes from the episode's reset seed (exact replay; parallel
workers stay identical to serial runs).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

#: (low, high) multipliers of the calibrated value; GSB-SIM-MATCH-GAME.md
#: "remaining uncertainty" gives the source of every range.
PHYSICS_RANGES: dict[str, tuple[float, float]] = {
    # jumps: game heights within +-10 % of the sim after the camera calibration
    "jump_impulse": (0.90, 1.10),
    "jump_force": (0.90, 1.10),
    "double_jump_scale": (0.85, 1.15),
    # car gravity: consistent with 980 within the calibration (+-5 %)
    "gravity": (0.95, 1.05),
    # drive: the game top speed reads 1300-1450 (calibration +-5-8 %)
    "drive_accel_scale": (0.90, 1.10),
    "max_drive_speed": (0.90, 1.03),
    # coasting drag (share of the brake curve 1.0-1.6 fit about equally)
    "coast_decel": (0.75, 1.25),
    # boost: cap 1450-1850 cm/s (horizontal fit 1500-1600, wall climb ~1700-1850)
    "boost_accel": (0.80, 1.20),
    "boost_cap": (1450.0 / 1600.0, 1850.0 / 1600.0),
    # dodge: peak speed 950-1150 cm/s in the probes
    "dodge_speed": (0.90, 1.15),
    # air control: two stick-up trials only
    "air_control_rate": (0.85, 1.15),
    "air_control_accel": (0.70, 1.30),
    # sticky wheels: the ceiling hold (one sample, 0.7-0.8 s)
    "sticky_accel": (0.95, 1.03),
}
#: ball: gravity scale x (estimated 800-882 cm/s^2), level restitution (absolute)
BALL_GRAVITY_RANGE = (0.90, 1.05)
BALL_RESTITUTION_RANGE = (0.60, 0.90)
#: tracker noise of the resting car (cm, one sigma)
OBS_NOISE_CM = (5.0, 13.0)


def draw_physics(rng: np.random.Generator, width: float) -> dict[str, Any]:
    """One episode's parameter draw (multipliers, ``width`` in [0, 1])."""
    w = float(width)
    out: dict[str, Any] = {"vehicle": {}}
    for name, (lo, hi) in PHYSICS_RANGES.items():
        u = float(rng.uniform(lo, hi))
        out["vehicle"][name] = 1.0 + w * (u - 1.0)
    g = float(rng.uniform(*BALL_GRAVITY_RANGE))
    out["ball_gravity"] = 1.0 + w * (g - 1.0)
    r = float(rng.uniform(*BALL_RESTITUTION_RANGE))
    out["ball_restitution"] = 0.7 + w * (r - 0.7)
    return out


def apply_physics(env: Any, draw: dict[str, Any]) -> None:
    """Apply a draw to a reset ScreenEnv / ActionV2Env (both cars, the ball)."""
    from mechanics.vehicle import DEFAULT_PARAMS

    params = DEFAULT_PARAMS.scaled(**draw["vehicle"])
    for car in env.cars.values():
        car.params = params
    from envs.match_env import BALL

    env.ball.gravityScale = float(BALL["gravity_scale"]) * float(draw["ball_gravity"])
    if getattr(env, "listener", None) is not None:
        env.listener.ball_static_restitution = float(draw["ball_restitution"])


class SimRobustnessEnv:
    """Wraps a ScreenEnv; see the module docstring."""

    def __init__(self, env: Any, *, physics_randomization: float = 0.0, obs_noise: float = 0.0) -> None:
        if not 0.0 <= float(physics_randomization) <= 1.0:
            raise ValueError("physics_randomization must be in [0, 1]")
        if not 0.0 <= float(obs_noise) <= 5.0:
            raise ValueError("obs_noise must be in [0, 5]")
        self.env = env
        self.physics_randomization = float(physics_randomization)
        self.obs_noise = float(obs_noise)
        self.physics_draw: dict[str, Any] = {}
        self.obs_noise_cm = (0.0, 0.0)

    def __getattr__(self, name: str) -> Any:   # everything else is the wrapped env
        return getattr(self.env, name)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        rng = np.random.default_rng([0 if seed is None else int(seed), 104729])
        if self.obs_noise > 0.0:
            k = self.obs_noise * float(rng.uniform(1.0, 2.0))
            self.obs_noise_cm = (OBS_NOISE_CM[0] * k, OBS_NOISE_CM[1] * k)
            self.env.projector.position_noise_cm = self.obs_noise_cm
        obs, info = self.env.reset(seed=seed, options=options)
        if self.physics_randomization > 0.0:
            self.physics_draw = draw_physics(rng, self.physics_randomization)
            apply_physics(self.env, self.physics_draw)
            info["physics_draw"] = self.physics_draw
        if self.obs_noise > 0.0:
            info["obs_noise_cm"] = list(self.obs_noise_cm)
        return obs, info

    def step(self, action: Any):
        return self.env.step(action)


def wrap(env: Any, *, physics_randomization: float = 0.0, obs_noise: float = 0.0) -> Any:
    """The env unchanged when both switches are off (backward compatible)."""
    if float(physics_randomization) == 0.0 and float(obs_noise) == 0.0:
        return env
    return SimRobustnessEnv(env, physics_randomization=physics_randomization, obs_noise=obs_noise)
