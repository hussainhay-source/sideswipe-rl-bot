"""Colour mirror (GSB-TRAINING-V5.md): the sim-blue seat sees the orange game."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.screen_env import ScreenEnv  # noqa: E402
from observations.mirror import MIRROR_SIGN, mirror_action, mirror_observation  # noqa: E402
from observations.v3 import KEEP_FIELDS  # noqa: E402


def _env(team, mirror):
    env = ScreenEnv(arena="scfield", team=team, opponent="idle", episode_seconds=3.0, max_goals=2)
    env.set_heading_mode("window")
    env.mirror_blue = mirror
    return env


def test_mirror_is_an_involution_and_leaves_the_live_seat_alone():
    x = np.random.default_rng(0).normal(size=52).astype(np.float32)
    assert np.allclose(mirror_observation(mirror_observation(x)), x)
    assert mirror_action([2, 1, 0, 2]) == [2, 1, 0, 4] and mirror_action([0, 0, 1, 3]) == [0, 0, 1, 3]
    assert MIRROR_SIGN[KEEP_FIELDS.index("attack_dir")] == -1 and MIRROR_SIGN[KEEP_FIELDS.index("car_y")] == 1
    o_on, o_off = _env("orange", True), _env("orange", False)
    assert np.array_equal(o_on.reset(seed=4)[0], o_off.reset(seed=4)[0])   # orange is never changed


def test_mirrored_blue_kickoff_looks_like_the_orange_kickoff():
    for seed in (1, 2, 3):
        oo, _ = _env("orange", True).reset(seed=seed)
        ob, _ = _env("blue", True).reset(seed=seed)
        assert np.max(np.abs(oo - ob)) < 0.05
        assert ob[KEEP_FIELDS.index("attack_dir")] == -1.0


def test_without_the_mirror_blue_is_unchanged():
    a, _ = _env("blue", False).reset(seed=2)
    b, _ = ScreenEnv(arena="scfield", team="blue", opponent="idle", episode_seconds=3.0, max_goals=2).reset(seed=2)
    assert a[KEEP_FIELDS.index("attack_dir")] == 1.0
