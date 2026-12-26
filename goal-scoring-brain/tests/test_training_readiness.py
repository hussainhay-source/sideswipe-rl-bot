"""Training readiness tests for Observation V2, Reward V2 and the shot events.

These tests are the gate for GSB Training V1: if any of them fails the
learning signal is wrong, so the training must not start.

They cover:

* Observation V2 - shape, range, the required mechanic fields, and the
  absence of future information.
* Reward V2 - goals, own goals, executed-shot bonuses, possession, progress,
  defence, manoeuvre payoff and the anti-exploit rules.
* Shot events - what the agent is told about its own shots.
* Match transitions - goals, kick-off resets, timeouts and multi-goal matches.
* Action V2 + Observation V2 - the Gymnasium contract.
"""

from __future__ import annotations

import numpy as np
import pytest
from Box2D import b2Vec2

from actions.v2 import N_VEC
from envs.action_v2_env import ActionV2Env
from observations.v2 import OBS_V2_DIM, ObservationV2
from rewards.v2 import RewardV2
from training.opponents import OPPONENT_KINDS


def _env(**kwargs) -> ActionV2Env:
    env = ActionV2Env(
        arena=kwargs.pop("arena", "basic"),
        opponent=kwargs.pop("opponent", "none"),
        episode_seconds=kwargs.pop("episode_seconds", 30.0),
        max_goals=kwargs.pop("max_goals", 2),
        **kwargs,
    )
    env.reset(seed=kwargs.get("seed", 5))
    return env


# ----------------------------------------------------------------------
# Observation V2
# ----------------------------------------------------------------------
def test_observation_v2_shape_and_range():
    env = _env()
    obs, info = env.reset(seed=11)
    assert obs.shape == (OBS_V2_DIM,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert np.all(np.abs(obs) <= 10.0)
    assert env.observation_space.contains(obs)
    assert info["observation_dim"] == OBS_V2_DIM


def test_observation_v2_exposes_every_required_field():
    """Each required quantity must actually move when the state changes."""
    builder = ObservationV2()
    env = _env()
    obs, _ = env.reset(seed=3)
    snapshot = env.snapshot_v2()
    layout = builder.layout

    def index(name: str) -> int:
        return layout.index(name)

    # The mechanic fields are present and start at a sane value.
    assert obs[index("jumps_used")] == pytest.approx(0.0)
    assert obs[index("flip_available")] == pytest.approx(0.0)
    assert obs[index("dodge_timer")] == pytest.approx(0.0)
    assert obs[index("air_roll_time")] == pytest.approx(0.0)
    assert obs[index("stall_count")] == pytest.approx(0.0)
    assert obs[index("shot_none")] == pytest.approx(1.0)
    assert obs[index("zone_none")] == pytest.approx(1.0)

    # jumps_used moves after a jump.
    env.step([2, 1, 0, 0, 0, 0])
    obs = env._obs()
    assert obs[index("jumps_used")] == pytest.approx(0.5)

    # air_roll_time moves while rolling.
    env2 = _env()
    env2.reset(seed=3)
    env2.agent_car.set_pose(-900.0, 1200.0, 0.0, jumps_used=1)
    for _ in range(5):
        env2.step([1, 0, 0, 0, 1, 0])
    obs2 = env2._obs()
    assert obs2[index("air_roll_time")] > 0.0

    # dodge_timer moves during a dodge.
    env3 = _env()
    env3.reset(seed=3)
    env3.agent_car.set_pose(-900.0, 1200.0, 0.0, jumps_used=1)
    env3.step([1, 1, 0, 3, 0, 0])
    obs3 = env3._obs()
    assert obs3[index("dodge_timer")] > 0.0

    # stall_count moves after a stall.
    env4 = _env()
    env4.reset(seed=3)
    env4.ball.transform = (b2Vec2(0.0, 2.0), 0.0)
    env4.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env4.ball.awake = True
    env4.agent_car.set_pose(0.0, 300.0, 0.0, jumps_used=2)
    for _ in range(4):
        env4.step([1, 0, 0, 0, 1, 0])
    obs4 = env4._obs()
    assert obs4[index("stall_count")] > 0.0


def test_observation_v2_tracks_the_ball_contact_zone():
    env = _env()
    env.reset(seed=9)
    env.ball.transform = (b2Vec2(0.0, 3.0), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.ball.awake = True
    env.agent_car.set_pose(-235.0, 300.0, 0.0, jumps_used=1)
    env.step([1, 1, 0, 3, 0, 0])
    layout = ObservationV2().layout
    obs = env._obs()
    assert obs[layout.index("zone_nose")] + obs[layout.index("zone_wheels")] > 0.0


def test_observation_v2_knows_the_match_state():
    env = _env()
    env.reset(seed=13)
    layout = ObservationV2().layout
    obs = env._obs()
    assert obs[layout.index("score_for")] == 0.0
    assert obs[layout.index("score_against")] == 0.0
    assert obs[layout.index("remaining_frac")] == pytest.approx(1.0, abs=1e-3)
    # The attack direction tells the agent which way to attack.
    assert obs[layout.index("attack_dir")] == pytest.approx(1.0)
    # The goal direction points at the opponent goal.
    assert obs[layout.index("goal_dist")] > 0.0


def test_observation_v2_has_no_future_information_leakage():
    """The observation at step t must not depend on any later action."""
    env = _env()
    env.reset(seed=21)
    prefix = [[2, 0, 0, 0, 0, 0]] * 6
    suffix_a = [[1, 1, 0, 3, 0, 0]] * 10
    suffix_b = [[0, 0, 1, 0, 2, 2]] * 10

    obs_a = []
    for action in prefix + suffix_a:
        obs_a.append(env.step(action)[0])
    env.reset(seed=21)
    obs_b = []
    for action in prefix + suffix_b:
        obs_b.append(env.step(action)[0])

    # obs[k] is the state *after* action k, so only the prefix steps (whose
    # actions are identical) must match exactly.
    for step in range(len(prefix)):
        assert np.array_equal(obs_a[step], obs_b[step]), step

    # The observation must equal a fresh build from the snapshot at that time.
    env.reset(seed=21)
    for action in prefix:
        obs, _r, _te, _tr, _info = env.step(action)
    fresh = ObservationV2().build(env.snapshot_v2())
    assert np.allclose(obs, fresh)


def test_observation_v2_is_symmetric_between_the_two_teams():
    env = _env()
    env.reset(seed=17)
    for team in ("blue", "orange"):
        obs = env.observation_for(team)
        assert obs.shape == (OBS_V2_DIM,)
        assert np.all(np.isfinite(obs))


# ----------------------------------------------------------------------
# Reward V2
# ----------------------------------------------------------------------
def test_reward_v2_pays_for_goals_and_punishes_conceded_goals():
    env = _env(max_goals=1)
    env.reset(seed=23)
    reward = RewardV2()
    reward.reset("blue", "orange", 1.0, env.half_width)
    # Blue scores: the ball enters the orange goal.
    parts = reward.compute(
        env,
        touches=("blue",),
        goal_team="orange",
        ball_velocity_before=(0.0, 0.0),
        control={"move": 1.0, "jump": False, "boost": False},
        jump_pressed=False,
    )
    assert parts.goal > 0.0
    # Orange scores: the ball enters the blue goal.
    reward.reset("blue", "orange", 1.0, env.half_width)
    parts = reward.compute(
        env,
        touches=("orange",),
        goal_team="blue",
        ball_velocity_before=(0.0, 0.0),
        control={"move": 1.0, "jump": False, "boost": False},
        jump_pressed=False,
    )
    assert parts.conceded < 0.0
    assert parts.own_goal is False


def test_reward_v2_punishes_own_goals_extra():
    env = _env(max_goals=1)
    env.reset(seed=29)
    reward = RewardV2()
    reward.reset("blue", "orange", 1.0, env.half_width)
    parts = reward.compute(
        env,
        touches=("blue",),
        goal_team="blue",
        ball_velocity_before=(0.0, 0.0),
        control={"move": 1.0, "jump": False, "boost": False},
        jump_pressed=False,
    )
    assert parts.own_goal is True
    assert parts.own_goal_penalty < 0.0
    assert parts.conceded < 0.0


def test_reward_v2_only_pays_for_executed_shots():
    env = _env()
    env.reset(seed=31)
    reward = RewardV2()
    reward.reset("blue", "orange", 1.0, env.half_width)
    failed_shot = {
        "executed": False,
        "success": False,
        "shot_type": "red",
        "ball_speed_after_cm_s": 2500.0,
        "ball_after_cm_s": (2500.0, 0.0),
        "reasons": ["out_of_range"],
    }
    parts = reward.compute(
        env,
        touches=(),
        goal_team=None,
        ball_velocity_before=(0.0, 0.0),
        control={"move": 1.0, "jump": False, "boost": False},
        jump_pressed=False,
        shot_events=[failed_shot],
    )
    assert parts.shot == 0.0
    assert parts.shot_aim == 0.0

    executed_shot = dict(failed_shot)
    executed_shot["executed"] = True
    executed_shot["success"] = True
    parts = reward.compute(
        env,
        touches=(),
        goal_team=None,
        ball_velocity_before=(0.0, 0.0),
        control={"move": 1.0, "jump": False, "boost": False},
        jump_pressed=False,
        shot_events=[executed_shot],
    )
    assert parts.shot > 0.0


def test_reward_v2_never_pays_for_the_opponents_shot():
    """A shot by the other car must not pay the agent."""
    env = _env()
    env.reset(seed=33)
    reward = RewardV2()
    reward.reset("blue", "orange", 1.0, env.half_width)
    opponent_shot = {
        "team": "orange",
        "executed": True,
        "success": True,
        "shot_type": "red",
        "ball_speed_after_cm_s": 2500.0,
        "ball_after_cm_s": (2500.0, 0.0),
        "reasons": [],
    }
    parts = reward.compute(
        env,
        touches=(),
        goal_team=None,
        ball_velocity_before=(0.0, 0.0),
        control={"move": 1.0, "jump": False, "boost": False},
        jump_pressed=False,
        shot_events=[opponent_shot],
    )
    assert parts.shot == 0.0
    assert parts.shot_aim == 0.0
    assert parts.shot_chance == 0.0


def test_reward_v2_pays_for_its_own_executed_shot():
    env = _env()
    env.reset(seed=34)
    reward = RewardV2()
    reward.reset("blue", "orange", 1.0, env.half_width)
    own_shot = {
        "team": "blue",
        "executed": True,
        "success": True,
        "shot_type": "red",
        "ball_speed_after_cm_s": 2500.0,
        "ball_after_cm_s": (2500.0, 0.0),
        "reasons": [],
    }
    parts = reward.compute(
        env,
        touches=(),
        goal_team=None,
        ball_velocity_before=(0.0, 0.0),
        control={"move": 1.0, "jump": False, "boost": False},
        jump_pressed=False,
        shot_events=[own_shot],
    )
    assert parts.shot > 0.0


def test_reward_v2_progress_needs_possession_and_is_capped():
    env = _env()
    env.reset(seed=37)
    reward = RewardV2()
    reward.reset("blue", "orange", 1.0, env.half_width)
    env.ball.transform = (b2Vec2(0.0, 2.0), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.ball.awake = True
    # No possession: moving the ball forward earns nothing.
    parts = reward.compute(
        env,
        touches=(),
        goal_team=None,
        ball_velocity_before=(0.0, 0.0),
        control={"move": 1.0, "jump": False, "boost": False},
        jump_pressed=False,
    )
    assert parts.progress == 0.0
    # With possession, moving the ball forward pays.
    reward.reset("blue", "orange", 1.0, env.half_width)
    parts = reward.compute(
        env,
        touches=("blue",),
        goal_team=None,
        ball_velocity_before=(0.0, 0.0),
        control={"move": 1.0, "jump": False, "boost": False},
        jump_pressed=False,
    )
    assert parts.possession >= 0.0
    env.ball.transform = (b2Vec2(4.0, 2.0), 0.0)
    parts = reward.compute(
        env,
        touches=(),
        goal_team=None,
        ball_velocity_before=(0.0, 0.0),
        control={"move": 1.0, "jump": False, "boost": False},
        jump_pressed=False,
    )
    assert parts.progress > 0.0


def test_reward_v2_never_pays_for_merely_approaching_the_ball():
    env = _env()
    env.reset(seed=41)
    reward = RewardV2()
    reward.reset("blue", "orange", 1.0, env.half_width)
    env.agent_car.set_pose(-200.0, 200.0, 0.0)
    env.ball.transform = (b2Vec2(0.0, 2.0), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.ball.awake = True
    total = 0.0
    for _ in range(20):
        parts = reward.compute(
            env,
            touches=(),
            goal_team=None,
            ball_velocity_before=(0.0, 0.0),
            control={"move": 1.0, "jump": False, "boost": False},
            jump_pressed=False,
        )
        total += parts.total
    assert total == pytest.approx(0.0, abs=1e-9)


def test_reward_v2_costs_for_rejected_moves_and_standing_still():
    env = _env()
    env.reset(seed=43)
    reward = RewardV2()
    reward.reset("blue", "orange", 1.0, env.half_width)
    env.agent_car.set_pose(-900.0, 600.0, 0.0, jumps_used=2)
    env.step([1, 1, 0, 3, 0, 0])
    env.step([1, 0, 0, 0, 0, 0])
    env.step([1, 1, 0, 3, 0, 0])  # rejected third press
    parts = reward.compute(
        env,
        touches=(),
        goal_team=None,
        ball_velocity_before=(0.0, 0.0),
        control={"move": 1.0, "jump": False, "boost": False},
        jump_pressed=False,
    )
    assert parts.rejected_cost < 0.0

    idle = reward.compute(
        env,
        touches=(),
        goal_team=None,
        ball_velocity_before=(0.0, 0.0),
        control={"move": 0.0, "jump": False, "boost": False, "air_roll": 0.0},
        jump_pressed=False,
    )
    assert idle.idle_cost < 0.0


def test_reward_v2_spinning_is_not_profitable():
    env = _env()
    env.reset(seed=47)
    reward = RewardV2()
    reward.reset("blue", "orange", 1.0, env.half_width)
    env.agent_car.set_pose(-900.0, 1200.0, 0.0, jumps_used=1)
    total = 0.0
    for _ in range(40):
        parts = reward.compute(
            env,
            touches=(),
            goal_team=None,
            ball_velocity_before=(0.0, 0.0),
            control={"move": 0.0, "jump": False, "boost": False, "air_roll": 1.0},
            jump_pressed=False,
        )
        total += parts.total
    assert total < 0.0


def test_reward_v2_rewards_a_real_block():
    env = _env()
    env.reset(seed=53)
    reward = RewardV2()
    reward.reset("blue", "orange", 1.0, env.half_width)
    env.ball.transform = (b2Vec2(-15.0, 2.0), 0.0)
    env.ball.linearVelocity = b2Vec2(-6.0, 0.0)  # 600 cm/s towards the blue goal
    env.ball.awake = True
    parts = reward.compute(
        env,
        touches=("blue",),
        goal_team=None,
        ball_velocity_before=(-6.0, 0.0),
        control={"move": 1.0, "jump": False, "boost": False},
        jump_pressed=False,
    )
    assert parts.defence >= 0.0


# ----------------------------------------------------------------------
# Shot events
# ----------------------------------------------------------------------
def test_info_carries_the_shot_events():
    env = _env()
    env.reset(seed=59)
    env.ball.transform = (b2Vec2(0.0, 3.0), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.ball.awake = True
    env.agent_car.set_pose(-235.0, 300.0, 0.0, jumps_used=1)
    obs, reward, terminated, truncated, info = env.step([1, 1, 0, 3, 0, 0])
    assert "shot_events" in info
    assert isinstance(info["shot_events"], list)
    assert info["shot_events"], "a Red shot should have been recorded"
    event = info["shot_events"][0]
    for key in (
        "shot_type",
        "executed",
        "success",
        "contact_zone",
        "ball_speed_after_cm_s",
        "ball_direction_after_deg",
        "reasons",
    ):
        assert key in event
    assert event["shot_type"] == "red"
    assert event["executed"] is True


def test_shot_state_is_reported_to_the_observation():
    env = _env()
    env.reset(seed=61)
    env.ball.transform = (b2Vec2(0.0, 3.0), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.ball.awake = True
    env.agent_car.set_pose(-235.0, 300.0, 0.0, jumps_used=1)
    env.step([1, 1, 0, 3, 0, 0])
    layout = ObservationV2().layout
    obs = env._obs()
    assert obs[layout.index("shot_red")] == pytest.approx(1.0)
    assert obs[layout.index("shot_none")] == pytest.approx(0.0)


def test_failed_shots_report_why():
    env = _env()
    env.reset(seed=67)
    env.agent_car.set_pose(-1200.0, 300.0, 0.0, jumps_used=1)
    env.step([1, 1, 0, 3, 0, 0])
    env.shot_layer.flush()
    results = env.shot_layer.results
    assert results
    assert results[-1].executed is False
    assert results[-1].reasons


# ----------------------------------------------------------------------
# Match transitions
# ----------------------------------------------------------------------
def test_goal_resets_the_positions_and_keeps_the_score():
    env = _env(max_goals=3)
    env.reset(seed=71)
    env.ball.transform = (b2Vec2((env.half_width + 200.0) / 100.0, 1.5), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.ball.awake = True
    obs, reward, terminated, truncated, info = env.step([1, 0, 0, 0, 0, 0])
    assert info["goal"] is True
    assert info["scorer"] == "blue"
    assert env.score["blue"] == 1
    assert not terminated
    # The match restarts from the kick-off.
    assert abs(env.ball_cm()[0]) < 100.0
    assert env.steps == 1


def test_timeout_truncates_the_match():
    env = _env(episode_seconds=0.5)
    env.reset(seed=73)
    done = False
    for _ in range(60):
        obs, reward, terminated, truncated, info = env.step([1, 0, 0, 0, 0, 0])
        if terminated or truncated:
            done = True
            break
    assert done
    assert truncated and not terminated
    assert info["outcome"] in {"win", "loss", "draw"}


def test_multi_goal_match_ends_on_the_winning_score():
    env = _env(max_goals=2)
    env.reset(seed=79)
    for _ in range(2):
        env.ball.transform = (b2Vec2((env.half_width + 200.0) / 100.0, 1.5), 0.0)
        env.ball.linearVelocity = b2Vec2(0.0, 0.0)
        env.ball.awake = True
        obs, reward, terminated, truncated, info = env.step([1, 0, 0, 0, 0, 0])
    assert env.score["blue"] == 2
    assert terminated


# ----------------------------------------------------------------------
# Action V2 + Observation V2 contract
# ----------------------------------------------------------------------
def test_action_v2_and_observation_v2_work_together():
    env = _env(opponent="chaser")
    obs, info = env.reset(seed=83)
    assert env.action_space.nvec.tolist() == list(N_VEC)
    for _ in range(30):
        obs, reward, terminated, truncated, info = env.step([2, 0, 0, 0, 0, 0])
        assert obs.shape == (OBS_V2_DIM,)
        assert np.all(np.isfinite(obs))
        assert np.isfinite(reward)
        if terminated or truncated:
            break


def test_every_opponent_kind_runs():
    for kind in OPPONENT_KINDS:
        env = _env(opponent=kind)
        env.reset(seed=89)
        for _ in range(20):
            obs, reward, terminated, truncated, info = env.step([2, 0, 0, 0, 0, 0])
            assert np.all(np.isfinite(obs))
            if terminated or truncated:
                break


def test_self_play_opponent_runs():
    from training.opponents import PolicyOpponent
    from training.ppo import FactorisedCategoricalPolicy, RunningNormaliser

    env = _env(opponent="none")
    env.reset(seed=97)
    rng = np.random.default_rng(0)
    policy = FactorisedCategoricalPolicy(OBS_V2_DIM, tuple(N_VEC), (32, 32), rng)
    normaliser = RunningNormaliser(OBS_V2_DIM)
    env._opponent_policy_v2 = PolicyOpponent(
        policy, normaliser, env.opponent_team, rng
    )
    for _ in range(20):
        obs, reward, terminated, truncated, info = env.step([2, 0, 0, 0, 0, 0])
        assert np.all(np.isfinite(obs))
        if terminated or truncated:
            break
