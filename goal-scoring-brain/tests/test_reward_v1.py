from __future__ import annotations

import pytest
from Box2D import b2Vec2

from envs.match_env import MatchEnv
from rewards.v1 import CONCEDED_REWARD, GOAL_REWARD


def _neutral(env: MatchEnv):
    return {
        "move": 0.0,
        "roll": 0.0,
        "jump": False,
        "boost": False,
    }


def test_goal_and_conceded_components_are_exact():
    env = MatchEnv(arena="basic", team="blue", opponent="none", episode_seconds=2.0)
    env.reset(seed=73)
    goal = env.reward_fn.compute(
        env,
        touches=(),
        goal_team=env.opponent_team,
        ball_velocity_before=(0.0, 0.0),
        control=_neutral(env),
        jump_pressed=False,
    )
    assert goal.goal == GOAL_REWARD
    assert goal.total == GOAL_REWARD

    env.reward_fn.reset("blue", "orange", 1.0, env.half_width)
    conceded = env.reward_fn.compute(
        env,
        touches=(),
        goal_team=env.agent_team,
        ball_velocity_before=(0.0, 0.0),
        control=_neutral(env),
        jump_pressed=False,
    )
    assert conceded.conceded == CONCEDED_REWARD
    assert conceded.own_goal is False
    assert conceded.total == CONCEDED_REWARD


def test_own_goal_is_flagged_from_agent_last_touch():
    env = MatchEnv(arena="basic", team="orange", opponent="none", episode_seconds=2.0)
    env.reset(seed=79)
    result = env.reward_fn.compute(
        env,
        touches=("orange",),
        goal_team="orange",
        ball_velocity_before=(0.0, 0.0),
        control=_neutral(env),
        jump_pressed=False,
    )
    assert result.own_goal is True
    assert result.conceded == CONCEDED_REWARD
    assert result.total == CONCEDED_REWARD


def test_no_proximity_or_unattributed_shaping():
    env = MatchEnv(arena="basic", team="blue", opponent="none", episode_seconds=2.0)
    env.reset(seed=83)
    # A ball moving toward the goal, but no agent touch.
    env.ball.transform = (b2Vec2(0.0, 2.0), 0.0)
    env.ball.linearVelocity = b2Vec2(10.0, 0.0)
    env.ball.awake = True
    result = env.reward_fn.compute(
        env,
        touches=(),
        goal_team=None,
        ball_velocity_before=(1000.0, 0.0),
        control=_neutral(env),
        jump_pressed=False,
    )
    assert result.shot == 0.0
    assert result.progress == 0.0
    assert result.total == 0.0


def test_shot_bonus_requires_agent_touch_and_forward_velocity_delta():
    env = MatchEnv(arena="basic", team="blue", opponent="none", episode_seconds=2.0)
    env.reset(seed=89)
    env.ball.transform = (b2Vec2(0.0, 2.0), 0.0)
    env.ball.linearVelocity = b2Vec2(10.0, 0.0)
    env.ball.awake = True
    no_touch = env.reward_fn.compute(
        env,
        touches=(),
        goal_team=None,
        ball_velocity_before=(0.0, 0.0),
        control=_neutral(env),
        jump_pressed=False,
    )
    assert no_touch.shot == 0.0

    env.reward_fn.reset("blue", "orange", 1.0, env.half_width)
    with_touch = env.reward_fn.compute(
        env,
        touches=("blue",),
        goal_team=None,
        ball_velocity_before=(0.0, 0.0),
        control=_neutral(env),
        jump_pressed=False,
    )
    assert with_touch.shot > 0.0
    assert with_touch.shot <= 0.4


def test_repeated_agent_touches_do_not_rearm_shot_or_reset_progress():
    env = MatchEnv(arena="basic", team="blue", opponent="none", episode_seconds=2.0)
    env.reset(seed=97)
    env.ball.transform = (b2Vec2(0.0, 2.0), 0.0)
    env.ball.linearVelocity = b2Vec2(10.0, 0.0)
    env.ball.awake = True
    first = env.reward_fn.compute(
        env,
        touches=("blue",),
        goal_team=None,
        ball_velocity_before=(0.0, 0.0),
        control=_neutral(env),
        jump_pressed=False,
    )
    assert first.shot > 0.0

    env.ball.transform = (b2Vec2(5.0, 2.0), 0.0)
    env.ball.linearVelocity = b2Vec2(10.0, 0.0)
    progress = env.reward_fn.compute(
        env,
        touches=(),
        goal_team=None,
        ball_velocity_before=(10.0, 0.0),
        control=_neutral(env),
        jump_pressed=False,
    )
    assert progress.progress > 0.0

    env.ball.transform = (b2Vec2(6.0, 2.0), 0.0)
    env.ball.linearVelocity = b2Vec2(10.0, 0.0)
    repeat = env.reward_fn.compute(
        env,
        touches=("blue",),
        goal_team=None,
        ball_velocity_before=(10.0, 0.0),
        control=_neutral(env),
        jump_pressed=False,
    )
    assert repeat.shot == 0.0
    # The progress cap is never exceeded by repeated taps.
    assert first.progress + progress.progress + repeat.progress <= 0.6 + 1e-9


def test_action_costs_are_non_positive_and_breakdown_sums():
    env = MatchEnv(arena="basic", team="blue", opponent="none", episode_seconds=2.0)
    env.reset(seed=101)
    env.agent_car.boost = 100.0
    result = env.reward_fn.compute(
        env,
        touches=(),
        goal_team=None,
        ball_velocity_before=(0.0, 0.0),
        control={"move": 1.0, "roll": 0.0, "jump": True, "boost": True},
        jump_pressed=True,
    )
    assert result.boost_cost <= 0.0
    assert result.jump_cost <= 0.0
    components = (
        result.goal
        + result.conceded
        + result.shot
        + result.progress
        + result.boost_cost
        + result.jump_cost
        + result.spin_cost
    )
    assert result.total == pytest.approx(components)


def test_grounded_spin_penalty_is_negative_and_not_a_reward():
    env = MatchEnv(arena="basic", team="blue", opponent="none", episode_seconds=2.0)
    env.reset(seed=103)
    env.agent_car.grounded = True
    env.agent_car.angvel = 8.0
    result = env.reward_fn.compute(
        env,
        touches=(),
        goal_team=None,
        ball_velocity_before=(0.0, 0.0),
        control=_neutral(env),
        jump_pressed=False,
    )
    assert result.spin_cost < 0.0
    assert result.total < 0.0
