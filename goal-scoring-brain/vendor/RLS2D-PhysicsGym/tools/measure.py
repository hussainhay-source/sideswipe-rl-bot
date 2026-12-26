"""Measure the simulator the same way you would measure the real game.

Record the same experiments in Sideswipe (Free Play only) and compare the
numbers, then adjust ``physics.json -> calibration`` until they match.

    python tools/measure.py
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
from Box2D import b2Vec2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sideswipe.data import CFG  # noqa: E402
from sideswipe.env import SideswipeEnv  # noqa: E402

DT = float(CFG["engine"]["fixed_timestep"])
ZERO = {
    "move": np.array([0.0], dtype=np.float32),
    "jump": 0,
    "boost": 0,
    "roll": np.array([0.0], dtype=np.float32),
}
FULL = {
    "move": np.array([1.0], dtype=np.float32),
    "jump": 0,
    "boost": 0,
    "roll": np.array([0.0], dtype=np.float32),
}
BOOST = {**FULL, "boost": 1}


def fresh():
    env = SideswipeEnv()
    env.reset(seed=0)
    env.car.reset(-1900.0, 30.0, 0.0)
    return env


def measure_acceleration():
    env = fresh()
    t = 0.0
    t90 = None
    top = 0.0
    for _ in range(180):
        env.step(FULL)
        t += DT
        vx, _ = env.car.velocity_cm()
        top = max(top, vx)
        if t90 is None and vx >= 0.9 * float(CFG["vehicle"]["drive"]["max_drive_speed_cm_s"]):
            t90 = t
        if env.car.to_cm()[0] > 1200.0:
            break
    return {"top_speed_cm_s": top, "time_to_90pct_s": t90 or float("nan")}


def measure_jump():
    env = fresh()
    for _ in range(10):
        env.step(ZERO)
    env.step({**ZERO, "jump": 1})
    apex = env.car.to_cm()[1]
    air = 0.0
    landed_at = None
    for i in range(180):
        env.step(ZERO)
        apex = max(apex, env.car.to_cm()[1])
        air += DT
        if env.car.grounded and i > 3:
            landed_at = air
            break
    rest = 30.0
    return {"apex_cm": apex - rest, "airtime_s": landed_at or float("nan")}


def measure_ball_bounce(drop_cm=1000.0):
    env = fresh()
    env.ball.transform = (b2Vec2(0.0, drop_cm / 100.0), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    hs, vy_prev, impact = [], 0.0, None
    for i in range(240):
        env.step(ZERO)
        hs.append(env.ball_cm()[1])
        vy = env.ball_velocity_cm()[1]
        if impact is None and vy_prev < -50 and vy > 50:
            impact = i
        vy_prev = vy
    if impact is None:
        return {"restitution": float("nan")}
    rebound = max(hs[impact:])
    e = math.sqrt(max(0.0, (rebound - 150.0) / (drop_cm - 150.0)))
    return {"restitution": e, "rebound_cm": rebound}


def measure_boost():
    env = fresh()
    env.car.reset(-0.9 * env.half_width, 30.0, 0.0)
    t = 0.0
    top = 0.0
    while env.car.boost > 0.0 and t < 20.0:
        env.step(BOOST)
        t += DT
        vx, _ = env.car.velocity_cm()
        top = max(top, vx)
    return {"boost_duration_s": t, "top_speed_cm_s": top}


def measure_ball_soft_cap():
    env = fresh()
    env.ball.transform = (b2Vec2(0.0, 10.0), 0.0)
    env.ball.linearVelocity = b2Vec2(28.0, 0.0)  # 2800 cm/s
    t = 0.0
    t_soft = None
    for _ in range(240):
        env.step(ZERO)
        t += DT
        vx, _ = env.ball_velocity_cm()
        if t_soft is None and vx <= 1450.0:
            t_soft = t
    return {"time_2800_to_1450_s": t_soft or float("nan")}


def main():
    rows = {
        "drive": measure_acceleration(),
        "jump": measure_jump(),
        "ball bounce (1000 cm drop)": measure_ball_bounce(),
        "boost": measure_boost(),
        "ball soft cap": measure_ball_soft_cap(),
    }
    print(f"Sideswipe {CFG['meta']['version']} simulator measurements\n")
    for name, values in rows.items():
        print(name)
        for k, v in values.items():
            print(f"   {k:24s} {v:.3f}")
    print("\nCompare against the same experiments recorded in Free Play and tune")
    print("physics.json -> calibration (see docs/CALIBRATION.md).")


if __name__ == "__main__":
    main()
