from __future__ import annotations

import numpy as np
import pytest
from Box2D import b2Vec2

from envs.match_env import MatchEnv
from observations.v1 import FEATURE_NAMES, OBS_DIM, ObservationV1


def test_observation_has_at_least_42_unique_values():
    assert OBS_DIM >= 42
    assert len(FEATURE_NAMES) == OBS_DIM
    assert len(set(FEATURE_NAMES)) == OBS_DIM


@pytest.mark.parametrize("arena", ["basic", "longfield"])
@pytest.mark.parametrize("team", ["blue", "orange"])
def test_observation_is_finite_in_space_and_team_aware(arena, team):
    env = MatchEnv(arena=arena, team=team, opponent="scripted", episode_seconds=2.0)
    obs, _ = env.reset(seed=17)
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert np.isfinite(obs).all()
    assert env.observation_space.contains(obs)

    values = ObservationV1.as_dict(env.snapshot())
    assert len(values) == OBS_DIM
    assert values["agent_is_orange"] == (1.0 if team == "orange" else 0.0)
    assert values["attack_direction"] == (1.0 if team == "blue" else -1.0)


def test_observation_stays_finite_across_random_actions():
    env = MatchEnv(arena="longfield", team="orange", opponent="scripted", episode_seconds=3.0)
    env.reset(seed=19)
    rng = np.random.default_rng(19)
    for _ in range(60):
        action = rng.integers(0, [3, 2, 2])
        obs, reward, terminated, truncated, info = env.step(action)
        assert np.isfinite(obs).all()
        assert np.isfinite(reward)
        assert env.observation_space.contains(obs)
        assert info["reward_breakdown"]["total"] == pytest.approx(reward)
        if terminated or truncated:
            break


def test_observation_reflects_goal_outcomes():
    env = MatchEnv(arena="basic", team="blue", opponent="none", episode_seconds=3.0)
    env.reset(seed=23)
    goal_x = env.arena.goal_centres["orange"][0]
    env.ball.transform = (b2Vec2(goal_x / 100.0, 1.5), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.step([1, 0, 0])
    values = ObservationV1.as_dict(env.snapshot())
    assert values["outcome_win"] == 1.0
    assert values["outcome_loss"] == 0.0
    assert values["score_agent"] == 1.0

    env.reset(seed=23)
    own_x = env.arena.goal_centres["blue"][0]
    env.ball.transform = (b2Vec2(own_x / 100.0, 1.5), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.step([1, 0, 0])
    values = ObservationV1.as_dict(env.snapshot())
    assert values["outcome_loss"] == 1.0
    assert values["outcome_win"] == 0.0


def test_zero_ball_velocity_has_documented_zero_angle_encoding():
    env = MatchEnv(arena="basic", team="blue", opponent="none", episode_seconds=2.0)
    env.reset(seed=29)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    values = ObservationV1.as_dict(env.snapshot())
    assert values["ball_attack_goal_angle_sin"] == 0.0
    assert values["ball_attack_goal_angle_cos"] == 0.0


def test_unavailable_values_are_documented_not_filled_with_fake_features():
    assert ObservationV1.availability()["unavailable_values"]
    assert "boost_pad_locations_and_state" in ObservationV1.availability()["unavailable_values"]
    # Unavailable names are documentation keys, not observation feature names.
    assert "boost_pad_locations_and_state" not in FEATURE_NAMES
