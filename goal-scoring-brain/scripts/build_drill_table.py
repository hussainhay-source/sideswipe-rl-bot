"""Build the S.C. Field drill table (GSB-DRILLS.md).

Every drill ball is CHECKED in the simulator before it is used: the ball is
placed with a candidate state, the two cars are parked at the far end of the
field, and only the world is stepped (no car input).  A ball is kept as

* a ``save_air`` ball when, untouched, it flies into the agent's OWN goal
  opening within ``[t_min, t_max]`` seconds without touching the corner;
* a ``save_ramp`` ball when it climbs the rounded corner UNDER the own goal and
  rises above the goal floor (in front of the opening) - a dangerous ball
  whether or not it drops in by itself (the 2D simulator lets few of them in
  untouched: ``scored`` records which do; an attacker following it does the
  rest);
* an ATTACK ball (``attack_high`` / ``attack_ramp``) when it is high (or
  climbing the corner) near the OPPONENT goal and, untouched, does NOT score
  within ``t_max``: the agent has to hit it in.

Positions are in the agent frame (u grows toward the goal the agent attacks;
the agent's own goal is at u = -a).  Numbers only; nothing is trained here.

    python scripts/build_drill_table.py --per-drill 600 --out training/drills/scfield_drills.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from project_paths import ensure_vendor_on_path  # noqa: E402

ensure_vendor_on_path()

from Box2D import b2Vec2  # noqa: E402
from sideswipe.world import to_m, vec_to_m  # noqa: E402

from envs.match_env import BALL_R, DT, _KICKOFF_Y  # noqa: E402
from envs.screen_env import ScreenEnv  # noqa: E402

SCHEMA = "gsb.drill_table.v1"


def _make_env() -> ScreenEnv:
    env = ScreenEnv(arena="scfield", team="blue", opponent="none", episode_seconds=60.0, max_goals=99)
    env.reset(seed=1)
    return env


def _simulate(env: ScreenEnv, u: float, y: float, vu: float, vy: float, t_max: float) -> dict:
    """Step only the world from a ball state (agent = blue, attack_dir = +1)."""
    a = float(env.spec.half_width_cm)
    park = -0.8 * a if u > 0.0 else 0.8 * a
    for k, team in enumerate(("blue", "orange")):
        env.cars[team].set_pose(park + (250.0 if k else -250.0), _KICKOFF_Y, 0.0, 0.0, 0.0, 0.0,
                                jumps_used=0, grounded=True)
    env.ball.transform = (vec_to_m(u, y), 0.0)
    env.ball.linearVelocity = b2Vec2(to_m(vu), to_m(vy))
    env.ball.angularVelocity = 0.0
    env.ball.awake = True
    ramp_x = a - float(env.spec.floor_corner_radius_cm)
    goal_floor = float(env.spec.goal_floor_cm)
    on_ramp = False
    max_h = y
    for step in range(1, int(round(t_max / DT)) + 1):
        env.world.Step(DT, 8, 3)
        env._apply_ball_limits()
        bx, by = env.ball_cm()
        max_h = max(max_h, by)
        if abs(bx) > ramp_x and by < goal_floor:
            on_ramp = True
        team = env.arena.ball_in_goal(bx, by)
        if team is not None:
            return {"goal": team, "t": step * DT, "ramp": on_ramp, "max_h": max_h,
                    "entry_h": by}
    return {"goal": None, "t": None, "ramp": on_ramp, "max_h": max_h, "entry_h": None}


def _candidate(rng, drill: str, a: float, top: float) -> tuple[float, float, float, float]:
    r = BALL_R
    if drill == "save_air":
        u = rng.uniform(-0.85, 0.15) * a
        y = rng.uniform(r + 50.0, 1650.0)
        vu = rng.uniform(-2800.0, -500.0)
        vy = rng.uniform(-700.0, 1500.0)
    elif drill == "save_ramp":
        # rolling / low into the own corner: the ball climbs the curve under the goal
        u = rng.uniform(-0.92, -0.35) * a
        y = rng.uniform(r + 2.0, 450.0)
        vu = rng.uniform(-3000.0, -1000.0)
        vy = rng.uniform(-300.0, 700.0)
    elif drill == "attack_high":
        u = rng.uniform(0.3, 0.88) * a
        y = rng.uniform(350.0, 1500.0)
        vu = rng.uniform(-700.0, 1000.0)
        vy = rng.uniform(-500.0, 900.0)
    elif drill == "attack_ramp":
        u = rng.uniform(0.45, 0.9) * a
        y = rng.uniform(r + 2.0, 400.0)
        vu = rng.uniform(600.0, 2400.0)
        vy = rng.uniform(-200.0, 600.0)
    else:
        raise ValueError(drill)
    return float(u), float(min(y, top)), float(vu), float(vy)


def _keep(drill: str, res: dict, t_min: float, t_max: float, goal_floor: float) -> bool:
    if drill == "save_air":
        return res["goal"] == "blue" and t_min <= res["t"] <= t_max and not res["ramp"]
    if drill == "save_ramp":
        if res["goal"] == "orange":
            return False
        if res["goal"] == "blue" and res["t"] < t_min:
            return False
        return res["ramp"] and res["max_h"] >= goal_floor + BALL_R
    if res["goal"] is not None:
        return False
    if drill == "attack_high":
        return True
    return res["ramp"]  # attack_ramp: it must actually climb the opponent corner


def build(per_drill: int, seed: int, t_min: float, t_max: float, max_tries: int) -> dict:
    env = _make_env()
    a = float(env.spec.half_width_cm)
    top = float(env.spec.ceiling_cm) - 250.0
    rng = np.random.default_rng(seed)
    out: dict = {"schema": SCHEMA, "seed": seed, "t_min_s": t_min, "t_max_s": t_max,
                 "frame": "agent (u toward the attacked goal; own goal at u = -a)",
                 "half_width_cm": a, "drills": {}, "stats": {}}
    for drill in ("save_air", "save_ramp", "attack_high", "attack_ramp"):
        rows, tries, t0 = [], 0, time.perf_counter()
        while len(rows) < per_drill and tries < max_tries:
            tries += 1
            u, y, vu, vy = _candidate(rng, drill, a, top)
            res = _simulate(env, u, y, vu, vy, t_max)
            if _keep(drill, res, t_min, t_max, float(env.spec.goal_floor_cm)):
                rows.append([round(u, 1), round(y, 1), round(vu, 1), round(vy, 1),
                             None if res["t"] is None else round(res["t"], 3),
                             None if res["entry_h"] is None else round(res["entry_h"], 1),
                             int(res["goal"] is not None), round(res["max_h"], 1)])
        out["drills"][drill] = rows
        ts = [r[4] for r in rows if r[4] is not None]
        hs = [r[5] for r in rows if r[5] is not None]
        out["stats"][drill] = {
            "kept": len(rows), "tried": tries, "accept_rate": round(len(rows) / max(1, tries), 4),
            "t_goal_s": [round(min(ts), 2), round(float(np.median(ts)), 2), round(max(ts), 2)] if ts else None,
            "entry_h_cm": [round(min(hs)), round(float(np.median(hs))), round(max(hs))] if hs else None,
            "scored_untouched": sum(r[6] for r in rows),
            "seconds": round(time.perf_counter() - t0, 1),
        }
        print(drill, out["stats"][drill], flush=True)
    columns = ["u_cm", "y_cm", "vu_cm_s", "vy_cm_s", "t_goal_s", "entry_h_cm", "scored", "max_h_cm"]
    out["columns"] = columns
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-drill", type=int, default=600)
    ap.add_argument("--seed", type=int, default=7070)
    ap.add_argument("--t-min", type=float, default=0.7)
    ap.add_argument("--t-max", type=float, default=3.2)
    ap.add_argument("--max-tries", type=int, default=60000)
    ap.add_argument("--out", default="training/drills/scfield_drills.json")
    args = ap.parse_args()
    table = build(args.per_drill, args.seed, args.t_min, args.t_max, args.max_tries)
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(table, indent=1)
    path.write_text(text, encoding="utf-8")
    print("written", path, "sha256", hashlib.sha256(text.encode("utf-8")).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
