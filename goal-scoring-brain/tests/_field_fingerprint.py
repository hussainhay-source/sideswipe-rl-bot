"""Behavioural fingerprint of the existing Basic / LongField environments.

Used by tests/test_scfield_env.py to prove the S.C. Field change leaves them
unchanged.  The baseline JSON was generated from the code *before* the change.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CASES = [
    ("ScreenEnv", "basic", "blue", "chaser"),
    ("ScreenEnv", "basic", "orange", "chaser_strong"),
    ("ScreenEnv", "longfield", "blue", "keeper"),
    ("ScreenEnv", "longfield", "orange", "scripted"),
    ("ActionV2Env", "basic", "orange", "chaser"),
    ("ActionV2Env", "longfield", "blue", "chaser_strong"),
    ("MatchEnv", "basic", "blue", "scripted"),
    ("MatchEnv", "longfield", "orange", "scripted"),
]
STEPS = 400


def fingerprint(kind: str, arena: str, team: str, opponent: str, steps: int = STEPS) -> dict:
    from envs.action_v2_env import ActionV2Env
    from envs.match_env import MatchEnv
    from envs.screen_env import ScreenEnv

    cls = {"ScreenEnv": ScreenEnv, "ActionV2Env": ActionV2Env, "MatchEnv": MatchEnv}[kind]
    env = cls(arena=arena, team=team, opponent=opponent, episode_seconds=20.0, max_goals=3)
    obs, _ = env.reset(seed=11)
    rng = np.random.default_rng(3)
    h = hashlib.sha256()
    h.update(np.asarray(obs, dtype=np.float32).tobytes())
    goals = 0
    for _ in range(steps):
        action = np.asarray([int(rng.integers(0, n)) for n in env.action_space.nvec], dtype=np.int64)
        obs, reward, term, trunc, info = env.step(action)
        h.update(np.asarray(obs, dtype=np.float32).tobytes())
        h.update(np.float64(reward).tobytes())
        bx, by = env.ball_cm()
        h.update(np.round(np.asarray([bx, by], dtype=np.float64), 6).tobytes())
        for t in ("blue", "orange"):
            h.update(np.round(np.asarray(env.cars[t].to_cm()[:2], dtype=np.float64), 6).tobytes())
        goals += int(bool(info.get("goal")))
        if term or trunc:
            obs, _ = env.reset(seed=12)
    return {"sha256": h.hexdigest(), "goals": goals, "score": dict(env.score)}


def all_fingerprints() -> dict:
    return {"|".join(c): fingerprint(*c) for c in CASES}


if __name__ == "__main__":
    import json

    out = all_fingerprints()
    print(json.dumps(out, indent=1))
