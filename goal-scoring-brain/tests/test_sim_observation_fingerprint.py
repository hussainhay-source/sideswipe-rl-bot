"""S0 baseline: simulator observation fingerprints.

Runs seeded ``ScreenEnv`` episodes entirely offline (no capture, no input,
no media) with actions drawn from a seeded random generator - never from a
checkpoint - and hashes the exact bytes the live bridge and the policy
projection produce.  The recorded baseline lives in
``tests/baselines/sim_observation_fingerprint.json``.

Any later change to the bridge, the calibration, the screen projector, the
observation builders or the action bridge that alters what the simulator
feeds the policy changes these hashes.  The comparison is exact: no
rounding, no tolerance.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASELINE = Path(__file__).resolve().parent / "baselines" / "sim_observation_fingerprint.json"

ARENAS = ("basic", "longfield")
TEAMS = ("blue", "orange")
OPPONENTS = ("none", "chaser")
EPISODE_SECONDS = 10.0
MAX_GOALS = 2
MAX_STEPS = 300
ACTION_SEED_BASE = 1000
ENV_SEED_BASE = 7
HEADINGS = (0.0, 0.5, 1.5707963267948966, 3.141592653589793, -2.0)
DIAG_KEYS = ("calibration_valid", "heading_rad", "grounded", "ref_identity_ok",
             "attack_dir", "goal_cos", "own_goal_cos")
CAL_KEYS = ("scale_source", "scale_cm_per_px", "origin_x_px", "ground_y_px", "status")


def _episode_fingerprint(index: int, arena: str, team: str, opponent: str) -> dict:
    from actions.v3 import N_VEC
    from envs.screen_env import ScreenEnv

    env = ScreenEnv(arena=arena, team=team, opponent=opponent,
                    episode_seconds=EPISODE_SECONDS, max_goals=MAX_GOALS)
    obs, _info = env.reset(seed=ENV_SEED_BASE + index)
    rng = np.random.default_rng(ACTION_SEED_BASE + index)

    h_obs = hashlib.sha256()
    h_bridge = hashlib.sha256()
    h_diag = hashlib.sha256()
    h_act = hashlib.sha256()

    def record(observation) -> None:
        h_obs.update(np.asarray(observation, dtype=np.float32).tobytes())
        h_bridge.update(np.asarray(env.last_bridge_observation, dtype=np.float32).tobytes())
        diag = env.last_diagnostics
        subset = {k: diag.get(k) for k in DIAG_KEYS}
        subset["calibration"] = {k: diag.get("calibration", {}).get(k) for k in CAL_KEYS}
        h_diag.update(json.dumps(subset, sort_keys=True).encode("utf-8"))

    record(obs)
    steps = 0
    end = "max_steps"
    for _ in range(MAX_STEPS):
        action = tuple(int(rng.integers(n)) for n in N_VEC)
        h_act.update(bytes(action))
        obs, _r, terminated, truncated, _info = env.step(action)
        steps += 1
        record(obs)
        if terminated or truncated:
            end = "terminated" if terminated else "truncated"
            break
    return {
        "arena": arena,
        "team": team,
        "opponent": opponent,
        "env_seed": ENV_SEED_BASE + index,
        "action_seed": ACTION_SEED_BASE + index,
        "steps": steps,
        "end": end,
        "obs_dim": int(np.asarray(obs).shape[-1]),
        "policy_observation_sha256": h_obs.hexdigest(),
        "bridge_observation_sha256": h_bridge.hexdigest(),
        "diagnostics_sha256": h_diag.hexdigest(),
        "actions_sha256": h_act.hexdigest(),
    }


def _action_bridge_fingerprint() -> dict:
    from actions.v3 import ACTION_MEANINGS
    from live.bridge import ActionBridge

    bridge = ActionBridge()
    h = hashlib.sha256()
    count = 0
    for action in ACTION_MEANINGS:
        for heading in HEADINGS:
            for jump_held in (False, True):
                intent, diag = bridge.to_intent(action, heading, jump_held, False)
                record = {
                    "a": list(action), "h": heading, "jh": jump_held,
                    "steer": float(intent.steer), "move_y": float(intent.move_y),
                    "jump": bool(intent.jump), "boost": bool(intent.boost),
                    "flip": bool(diag["stick_carries_flip"]),
                    "degraded": bool(diag["flip_degraded"]),
                }
                h.update(json.dumps(record, sort_keys=True).encode("utf-8"))
                count += 1
    return {"cases": count, "sha256": h.hexdigest()}


def compute_fingerprints() -> dict:
    episodes = []
    index = 0
    for arena in ARENAS:
        for team in TEAMS:
            for opponent in OPPONENTS:
                episodes.append(_episode_fingerprint(index, arena, team, opponent))
                index += 1
    return {"episodes": episodes, "action_bridge": _action_bridge_fingerprint()}


def test_simulator_observation_fingerprint_matches_the_s0_baseline():
    assert BASELINE.is_file(), f"baseline missing: {BASELINE}"
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    current = compute_fingerprints()
    assert current["action_bridge"] == baseline["fingerprints"]["action_bridge"]
    assert len(current["episodes"]) == len(baseline["fingerprints"]["episodes"])
    for got, want in zip(current["episodes"], baseline["fingerprints"]["episodes"]):
        assert got == want, f"fingerprint changed for {want['arena']}/{want['team']}/{want['opponent']}"
