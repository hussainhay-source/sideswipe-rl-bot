"""Training V3 environment options (GSB-TRAINING-V3.md): random start states
and live-style control stops."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.live_conditions import LiveConditionsEnv, wrap  # noqa: E402
from envs.screen_env import ScreenEnv  # noqa: E402


def _env(team="orange", prob=0.0):
    env = ScreenEnv(arena="scfield", team=team, opponent="chaser", episode_seconds=2.0, max_goals=2)
    env.set_random_start(prob)
    return env


def _state(env):
    s = env.snapshot_v2()
    return (s.ball.x_cm, s.ball.y_cm, s.ball.vx_cm_s, s.cars["blue"].x_cm, s.cars["orange"].x_cm)


def test_random_start_is_off_by_default_and_unchanged():
    a, b = _env(), ScreenEnv(arena="scfield", team="orange", opponent="chaser", episode_seconds=2.0, max_goals=2)
    oa, ia = a.reset(seed=3)
    ob, ib = b.reset(seed=3)
    assert ia["start_scenario"] == "kickoff" and np.array_equal(oa, ob) and _state(a) == _state(b)


def test_random_starts_are_deterministic_per_seed():
    a, b = _env(prob=1.0), _env(prob=1.0)
    oa, ia = a.reset(seed=11)
    ob, ib = b.reset(seed=11)
    assert ia["start_scenario"] == ib["start_scenario"] != "kickoff"
    assert np.array_equal(oa, ob) and _state(a) == _state(b)


@pytest.mark.parametrize("team", ["orange", "blue"])
def test_defence_starts_put_the_ball_in_the_agent_half_with_the_opponent_behind_it(team):
    seen = 0
    for seed in range(60):
        env = _env(team, 1.0)
        env.reset(seed=seed)
        if env.random_start_scenario != "defence":
            continue
        seen += 1
        s = env.snapshot_v2()
        a = env.attack_dir
        ball_u = a * s.ball.x_cm
        opp_u = a * s.cars[env.opponent_team].x_cm
        assert ball_u < 0                      # the agent's own half
        assert opp_u > ball_u                   # the opponent attacks from behind the ball
    assert seen >= 15


def test_scenario_mix_and_finite_episodes():
    counts = Counter()
    for seed in range(40):
        env = _env("orange", 1.0)
        obs, info = env.reset(seed=seed)
        counts[info["start_scenario"]] += 1
        done = False
        while not done:
            obs, _r, term, trunc, _i = env.step(np.array([2, 0, 0, 0]))
            done = term or trunc
            assert np.all(np.isfinite(obs))
    assert set(counts) == {"defence", "open", "aerial"}


def test_random_start_prob_is_validated():
    with pytest.raises(ValueError):
        _env().set_random_start(1.5)


def test_stops_send_the_neutral_action_for_about_the_drawn_share():
    env = _env()
    sent = []
    original = env.step

    def spy(action):
        sent.append(tuple(int(v) for v in np.asarray(action).reshape(-1)))
        return original(action)

    env.step = spy
    w = LiveConditionsEnv(env, action_repeat=3, stop_frac_max=0.6)
    w.reset(seed=5)
    assert 0.0 < w.stop_frac <= 0.6
    done = False
    while not done:
        _o, _r, term, trunc, _i = w.step(np.array([2, 1, 1, 2]))
        done = term or trunc
    neutral = sum(1 for a in sent if a == LiveConditionsEnv.NEUTRAL_ACTION)
    assert neutral == w.stopped_steps > 0
    assert all(a in {(2, 1, 1, 2), LiveConditionsEnv.NEUTRAL_ACTION} for a in sent)


def test_stops_off_keeps_the_wrapper_off():
    env = _env()
    assert wrap(env) is env
    assert isinstance(wrap(env, stop_frac_max=0.3), LiveConditionsEnv)
    with pytest.raises(ValueError):
        LiveConditionsEnv(env, stop_frac_max=0.95)


def test_training_config_carries_the_new_options():
    from training.config import EnvConfig

    cfg = EnvConfig()
    assert cfg.stop_frac_max == 0.0 and cfg.random_start_prob == 0.0


def test_random_restart_after_goal_places_a_situation():
    env = _env("orange", 1.0)
    env.random_restart_after_goal = True
    env.reset(seed=4)
    env.random_start_scenario = "kickoff"
    env._reset_positions()
    assert env.random_start_scenario in {"defence", "open", "aerial"}
    off = _env("orange", 1.0)
    off.reset(seed=4)
    off.random_start_scenario = "kickoff"
    off._reset_positions()
    assert off.random_start_scenario == "kickoff"   # default: kickoff after goals, as before
