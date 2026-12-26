from __future__ import annotations

import math
import numpy as np
import pytest
from Box2D import b2Vec2

from envs.match_env import MatchEnv


def _force_ball_into_goal(env: MatchEnv, team: str) -> tuple:
    gx, gy = env.arena.goal_centres[team]
    env.ball.transform = (b2Vec2(gx / 100.0, 1.5), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.ball.awake = True
    return env.step([1, 0, 0])


def test_orange_team_is_actually_on_the_orange_side():
    env = MatchEnv(arena="basic", team="orange", opponent="scripted", episode_seconds=3.0)
    env.reset(seed=31)
    assert env.agent_team == "orange"
    assert env.opponent_team == "blue"
    assert env.attack_dir == -1.0
    assert env.agent_car.team == "orange"
    assert env.agent_car.to_cm()[0] > 0.0
    assert math.isclose(abs(env.agent_car.to_cm()[2]), math.pi, rel_tol=0.0, abs_tol=1e-5)
    assert env.opponent_car.team == "blue"
    assert env.opponent_car.to_cm()[0] < 0.0
    assert env.car is env.agent_car
    assert env.opponent is env.opponent_car
    assert env.observation_space.shape == (88,)


@pytest.mark.parametrize("arena", ["basic", "longfield"])
@pytest.mark.parametrize("team", ["blue", "orange"])
def test_goals_and_own_goals_follow_requested_team(arena, team):
    env = MatchEnv(arena=arena, team=team, opponent="none", episode_seconds=3.0)
    env.reset(seed=37)
    opponent_team = "orange" if team == "blue" else "blue"

    obs, reward, terminated, truncated, info = _force_ball_into_goal(env, opponent_team)
    assert terminated and not truncated
    assert info["goal"] is True
    assert info["scorer"] == team
    assert info["score"][team] == 1
    assert info["outcome"] == "win"
    assert reward == pytest.approx(10.0)
    assert info["reward_breakdown"]["goal"] == 10.0

    env.reset(seed=38)
    obs, reward, terminated, truncated, info = _force_ball_into_goal(env, team)
    assert terminated and not truncated
    assert info["goal"] is True
    assert info["scorer"] == opponent_team
    assert info["score"][opponent_team] == 1
    assert info["outcome"] == "loss"
    assert reward == pytest.approx(-10.0)
    assert info["reward_breakdown"]["conceded"] == -10.0


@pytest.mark.parametrize("arena", ["basic", "longfield"])
@pytest.mark.parametrize("team", ["blue", "orange"])
def test_physical_own_goal_is_flagged_when_agent_pushes_it(arena, team):
    env = MatchEnv(arena=arena, team=team, opponent="none", episode_seconds=4.0)
    env.reset(seed=41)
    half = env.half_width
    side = 1.0 if team == "blue" else -1.0
    # Put the car on the field side of the ball, facing its own goal.
    ball_x = -half + side * 120.0 if team == "blue" else half - 120.0
    car_x = -half + side * 520.0 if team == "blue" else half - 520.0
    angle = math.pi if team == "blue" else 0.0
    env.cars[team].reset(car_x, 40.0, angle)
    env.ball.transform = (b2Vec2(ball_x / 100.0, 1.5), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.ball.awake = True

    final = None
    for _ in range(150):
        # Backward is toward the agent's own goal in team-local Action V1.
        obs, reward, terminated, truncated, info = env.step([0, 0, 0])
        if terminated or truncated:
            final = (reward, info)
            break
    assert final is not None, (arena, team, env.ball_cm())
    reward, info = final
    assert info["own_goal"] is True
    assert info["outcome"] == "loss"
    assert reward == pytest.approx(-10.0)
    assert info["score"][team] == 0


def test_team_vehicle_keeps_the_body_upright_and_heading_logical():
    env = MatchEnv(arena="basic", team="orange", opponent="none", episode_seconds=2.0)
    env.reset(seed=42)
    car = env.agent_car
    assert car.to_cm()[2] == pytest.approx(math.pi)
    assert car.body.angle == pytest.approx(0.0)
    for _ in range(20):
        env.step([2, 0, 0])
    assert car.body.angle == pytest.approx(0.0)
    assert car.to_cm()[2] == pytest.approx(math.pi)
    assert car.to_cm()[1] > 0.0


def test_reset_clears_match_state():
    env = MatchEnv(arena="basic", team="orange", opponent="none", episode_seconds=3.0)
    env.reset(seed=43)
    _force_ball_into_goal(env, "blue")
    assert env.score["orange"] == 1
    assert env.steps > 0

    obs, info = env.reset(seed=44)
    assert env.score == {"blue": 0, "orange": 0}
    assert env.steps == 0
    assert env.outcome == "ongoing"
    assert not env.terminated and not env.truncated
    assert env.agent_car.team == "orange"
    assert env.agent_car.to_cm()[0] > 0.0
    assert env.opponent_car.to_cm()[0] < 0.0
    assert info["agent_team"] == "orange"
    assert env.observation_space.contains(obs)


def test_timeout_is_a_draw_when_score_is_level():
    env = MatchEnv(arena="basic", team="blue", opponent="none", episode_seconds=0.2)
    env.reset(seed=47)
    result = None
    for _ in range(20):
        obs, reward, terminated, truncated, info = env.step([1, 0, 0])
        if terminated or truncated:
            result = (reward, terminated, truncated, info)
            break
    assert result is not None
    reward, terminated, truncated, info = result
    assert not terminated
    assert truncated
    assert info["outcome"] == "draw"
    assert reward == 0.0


def test_scripted_opponent_runs_and_teams_are_correct():
    env = MatchEnv(arena="basic", team="orange", opponent="scripted", episode_seconds=3.0)
    env.reset(seed=53)
    seen_opponent_touch = False
    for _ in range(90):
        obs, reward, terminated, truncated, info = env.step([1, 0, 0])
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)
        if info["last_touch"] == "blue":
            seen_opponent_touch = True
        if terminated or truncated:
            break
    assert env.opponent_car.team == "blue"
    assert env.agent_car.team == "orange"
    assert seen_opponent_touch or env.steps > 0


def test_contact_listener_records_the_agent_touching_the_ball():
    env = MatchEnv(arena="basic", team="blue", opponent="none", episode_seconds=4.0)
    env.reset(seed=59)
    touched = False
    rewards_before_touch = []
    for _ in range(120):
        obs, reward, terminated, truncated, info = env.step([2, 0, 0])
        if info["last_touch"] == "blue":
            touched = True
            break
        rewards_before_touch.append(reward)
        if terminated or truncated:
            break
    assert touched, (env.ball_cm(), env.agent_car.to_cm())
    assert all(r <= 0.0 for r in rewards_before_touch), rewards_before_touch


def test_ball_progress_without_touch_earns_no_shaping():
    env = MatchEnv(arena="basic", team="blue", opponent="none", episode_seconds=2.0)
    env.reset(seed=61)
    env.ball.transform = (b2Vec2(0.0, 2.0), 0.0)
    env.ball.linearVelocity = b2Vec2(10.0, 0.0)  # 1000 cm/s toward orange
    env.ball.awake = True
    obs, reward, terminated, truncated, info = env.step([1, 0, 0])
    assert not terminated
    assert info["last_touch"] is None
    assert reward == 0.0
    assert info["reward_breakdown"]["progress"] == 0.0
    assert info["reward_breakdown"]["shot"] == 0.0


def test_multi_goal_match_restarts_kickoff_and_can_reach_a_winner():
    env = MatchEnv(arena="basic", team="blue", opponent="none", episode_seconds=10.0, max_goals=2)
    env.reset(seed=67)
    _force_ball_into_goal(env, "orange")
    assert not env.terminated
    assert env.score["blue"] == 1
    assert abs(env.agent_car.to_cm()[0]) > env.half_width * 0.4
    _force_ball_into_goal(env, "orange")
    assert env.terminated
    assert env.score["blue"] == 2
    assert env.outcome == "win"


def test_same_seed_and_actions_are_deterministic():
    a = MatchEnv(arena="basic", team="blue", opponent="none", episode_seconds=2.0)
    b = MatchEnv(arena="basic", team="blue", opponent="none", episode_seconds=2.0)
    a.reset(seed=71)
    b.reset(seed=71)
    for action in ([2, 0, 0], [2, 0, 1], [1, 1, 0], [0, 0, 0]) * 5:
        a.step(action)
        b.step(action)
    sa, sb = a.snapshot().as_dict(), b.snapshot().as_dict()
    assert sa["ball"] == sb["ball"]
    assert sa["cars"] == sb["cars"]
    assert sa["score"] == sb["score"]
    assert sa["step"] == sb["step"]
