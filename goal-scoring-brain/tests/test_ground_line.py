"""GSB-GROUND-LINE.md: the simulator's ground line can match the live S.C. Field calibration."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.screen_env import ScreenEnv  # noqa: E402
from training.config import load_config  # noqa: E402

NEUTRAL = np.array([1, 0, 0, 0])


def _in_goal_start(absolute: bool, seed: int) -> ScreenEnv:
    env = ScreenEnv(arena="scfield", team="orange", opponent="none", episode_seconds=4.0, max_goals=99)
    env.set_random_start(1.0)
    env.set_start_scenarios({"save_air": 1.0})
    env.set_absolute_ground(absolute)
    env.reset(seed=seed)
    return env


def _first_in_goal_seed() -> int:
    for seed in range(40):
        env = _in_goal_start(False, seed)
        if abs(env.cars[env.agent_team].pos[0]) > env.half_width:
            return seed
    raise AssertionError("no in-goal start found")


def test_a_car_in_the_elevated_goal_is_seen_at_its_height():
    seed = _first_in_goal_seed()
    fixed = _in_goal_start(True, seed)
    legacy = _in_goal_start(False, seed)
    for env in (fixed, legacy):
        for _ in range(3):
            env.step(NEUTRAL)
    true_y = fixed.cars[fixed.agent_team].pos[1]
    assert true_y > 700.0
    assert abs(fixed.last_diagnostics["car_cm"][1] - true_y) < 60.0
    ball_err = abs(fixed.last_diagnostics["ball_cm"][1] - fixed.ball_cm()[1])
    assert ball_err < 60.0
    # the old car-edge mode reads the goal floor as the ground
    assert legacy.last_diagnostics["car_cm"][1] < 200.0


def test_off_by_default_and_the_default_stream_is_unchanged():
    a = ScreenEnv(arena="scfield", team="blue", opponent="chaser")
    b = ScreenEnv(arena="scfield", team="blue", opponent="chaser")
    assert a.absolute_ground is False and a.projector.absolute_ground is False
    b.set_absolute_ground(False)
    oa, _ = a.reset(seed=3)
    ob, _ = b.reset(seed=3)
    for _ in range(20):
        oa = a.step(NEUTRAL)[0]
        ob = b.step(NEUTRAL)[0]
    assert np.array_equal(oa, ob)


def test_configs_keep_their_sha256_and_v7_turns_it_on():
    v6 = load_config(ROOT / "training" / "configs" / "live_v6.json")
    assert "absolute_ground" not in v6.to_dict()["env"]
    v7 = load_config(ROOT / "training" / "configs" / "live_v7.json")
    assert v7.env.absolute_ground is True
