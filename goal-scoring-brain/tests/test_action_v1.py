from __future__ import annotations

import numpy as np
import pytest
from gymnasium import spaces

from actions.v1 import ACTION_MEANINGS, MOVE_VALUES, ActionV1
from envs.match_env import MatchEnv


def test_action_space_is_exact_multidiscrete():
    env = MatchEnv(episode_seconds=1.0, opponent="none")
    assert isinstance(env.action_space, spaces.MultiDiscrete)
    assert env.action_space.nvec.tolist() == [3, 2, 2]
    assert int(np.prod(env.action_space.nvec)) == 12
    assert len(ACTION_MEANINGS) == 12


def test_all_twelve_actions_map_to_documented_controls():
    expected = {
        (0, 0, 0): (-1.0, False, False),
        (0, 0, 1): (-1.0, False, True),
        (0, 1, 0): (-1.0, True, False),
        (0, 1, 1): (-1.0, True, True),
        (1, 0, 0): (0.0, False, False),
        (1, 0, 1): (0.0, False, True),
        (1, 1, 0): (0.0, True, False),
        (1, 1, 1): (0.0, True, True),
        (2, 0, 0): (1.0, False, False),
        (2, 0, 1): (1.0, False, True),
        (2, 1, 0): (1.0, True, False),
        (2, 1, 1): (1.0, True, True),
    }
    for meaning, (move, jump, boost) in expected.items():
        control = ActionV1.to_control(meaning)
        assert control["move"] == move
        assert control["jump"] is jump
        assert control["boost"] is boost
        assert control["roll"] == 0.0
        assert ActionV1.describe(meaning)["move"] in MOVE_VALUES


def test_invalid_action_is_rejected():
    with pytest.raises(ValueError):
        ActionV1.to_control([3, 0, 0])
    with pytest.raises(ValueError):
        ActionV1.to_control([1, 2, 0])
    with pytest.raises(ValueError):
        ActionV1.to_control([1, 0])
    with pytest.raises(ValueError):
        ActionV1.to_control([1.5, 0, 0])


def test_all_twelve_actions_are_accepted_by_the_connected_environment():
    for action in ACTION_MEANINGS:
        env = MatchEnv(arena="basic", team="blue", opponent="none", episode_seconds=2.0)
        obs, _ = env.reset(seed=11)
        assert env.observation_space.contains(obs)
        for _ in range(2):
            obs, reward, terminated, truncated, info = env.step(action)
            assert env.observation_space.contains(obs)
            assert np.isfinite(reward)
            assert "reward_breakdown" in info
            if terminated or truncated:
                break


def test_forward_and_backward_actions_follow_team_orientation():
    for team, direction in (("blue", 1.0), ("orange", -1.0)):
        env = MatchEnv(arena="basic", team=team, opponent="none", episode_seconds=3.0)
        env.reset(seed=3)
        env.cars[team].reset(0.0, 40.0, 0.0 if team == "blue" else np.pi)
        x0 = env.cars[team].to_cm()[0]
        for _ in range(20):
            env.step([2, 0, 0])
        x1 = env.cars[team].to_cm()[0]
        assert np.sign(x1 - x0) == np.sign(direction), (team, x0, x1)

        env.reset(seed=3)
        env.cars[team].reset(0.0, 40.0, 0.0 if team == "blue" else np.pi)
        x2 = env.cars[team].to_cm()[0]
        for _ in range(20):
            env.step([0, 0, 0])
        x3 = env.cars[team].to_cm()[0]
        assert np.sign(x3 - x2) == -np.sign(direction), (team, x2, x3)


def test_jump_action_causes_a_real_jump():
    env = MatchEnv(arena="basic", team="blue", opponent="none", episode_seconds=3.0)
    env.reset(seed=5)
    for _ in range(12):
        env.step([1, 0, 0])
    y0 = env.agent_car.to_cm()[1]
    env.step([1, 1, 0])
    apex = y0
    for _ in range(40):
        env.step([1, 0, 0])
        apex = max(apex, env.agent_car.to_cm()[1])
        if env.agent_car.grounded and apex > y0 + 100.0:
            break
    assert apex > y0 + 150.0, (y0, apex)


def test_boost_action_consumes_fuel_and_increases_speed():
    boosted = MatchEnv(arena="basic", team="blue", opponent="none", episode_seconds=3.0)
    normal = MatchEnv(arena="basic", team="blue", opponent="none", episode_seconds=3.0)
    boosted.reset(seed=7)
    normal.reset(seed=7)
    for _ in range(20):
        boosted.step([2, 0, 1])
        normal.step([2, 0, 0])
    speed_boosted = np.hypot(*boosted.agent_car.velocity_cm())
    speed_normal = np.hypot(*normal.agent_car.velocity_cm())
    assert boosted.agent_car.boost < 100.0
    assert normal.agent_car.boost == pytest.approx(100.0)
    assert speed_boosted > speed_normal


def test_scripted_box_action_quantizer():
    assert ActionV1.from_box_action([1.0, 0.0, 0.0, 0.0]).tolist() == [2, 0, 0]
    assert ActionV1.from_box_action([-1.0, 0.0, 1.0, 1.0]).tolist() == [0, 1, 1]
    assert ActionV1.from_box_action({"move": 0.0, "jump": 0, "boost": 0}).tolist() == [1, 0, 0]
