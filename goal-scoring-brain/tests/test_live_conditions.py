"""envs/live_conditions.py: action repeat, observation delay, lost frames -
deterministic per episode seed, and exact trainer resume with them on."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from envs.live_conditions import LiveConditionsEnv, wrap


class CounterEnv:
    """obs = [step count]; reward 1 per step; ends after ``length`` steps."""

    def __init__(self, length=100):
        self.length, self.n = length, 0
        self.listener = SimpleNamespace(new_contacts=[])
        self.agent_team = "orange"

    def reset(self, *, seed=None, options=None):
        self.n = 0
        return np.array([0.0]), {}

    def step(self, action):
        self.n += 1
        self.listener = SimpleNamespace(new_contacts=[SimpleNamespace(team="orange")] if self.n % 2 else [])
        return np.array([float(self.n)]), 1.0, False, self.n >= self.length, {}


def test_all_off_returns_the_env_itself():
    e = CounterEnv()
    assert wrap(e) is e


def test_action_repeat_steps_k_times_sums_rewards_and_collects_contacts():
    w = LiveConditionsEnv(CounterEnv(), action_repeat=3)
    w.reset(seed=1)
    obs, r, term, trunc, _ = w.step(0)
    assert obs[0] == 3.0 and r == 3.0 and len(w.listener.new_contacts) == 2      # steps 1 and 3 touched
    assert w.agent_team == "orange"                                              # proxied


def test_action_repeat_stops_when_the_episode_ends():
    w = LiveConditionsEnv(CounterEnv(length=4), action_repeat=3)
    w.reset(seed=1)
    w.step(0)
    obs, r, _t, trunc, _ = w.step(0)
    assert trunc and r == 1.0 and obs[0] == 4.0


def test_the_observation_is_delayed_by_the_episode_delay():
    for seed in range(20):
        w = LiveConditionsEnv(CounterEnv(), obs_delay_max_steps=3)
        w.reset(seed=seed)
        d = w.delay_steps
        assert 0 <= d <= 3
        seen = [w.step(0)[0][0] for _ in range(8)]
        assert seen == [max(0.0, float(i + 1 - d)) for i in range(8)]


def test_delay_counts_simulator_steps_inside_a_repeat():
    w = LiveConditionsEnv(CounterEnv(), action_repeat=3, obs_delay_max_steps=2)
    for seed in range(50):
        w.reset(seed=seed)
        if w.delay_steps == 2:
            break
    assert w.delay_steps == 2
    assert [w.step(0)[0][0] for _ in range(3)] == [1.0, 4.0, 7.0]                # 3, 6, 9 minus 2


def test_lost_frames_repeat_the_previous_observation_and_are_deterministic():
    def run(seed):
        w = LiveConditionsEnv(CounterEnv(), obs_drop_max=0.9)
        w.reset(seed=seed)
        return w.drop_p, [w.step(0)[0][0] for _ in range(40)]

    p, seq = run(5)
    assert run(5) == (p, seq)                                                    # same seed, same episode
    repeats = sum(1 for a, b in zip(seq, seq[1:]) if a == b)
    assert 0 < p < 0.9 and (repeats > 0 or p < 0.05)
    assert all(b >= a for a, b in zip(seq, seq[1:]))                            # never shows the future


def test_out_of_range_values_are_refused():
    with pytest.raises(ValueError):
        LiveConditionsEnv(CounterEnv(), action_repeat=0)
    with pytest.raises(ValueError):
        LiveConditionsEnv(CounterEnv(), obs_drop_max=1.0)


@pytest.mark.slow
def test_trainer_resume_is_exact_with_live_conditions_on(tmp_path: Path):
    from scripts.train_league import LeagueTrainer
    from test_training_checkpoints import tiny_config

    quiet = lambda *_: None  # noqa: E731
    base = tiny_config(iterations=4)
    cfg = replace(base, env=replace(base.env, action_repeat=3, obs_delay_max_steps=2, obs_drop_max=0.3))
    a = LeagueTrainer.new_run(cfg, tmp_path / "a", stamp="x", log=quiet)
    a.run()
    b = LeagueTrainer.new_run(cfg, tmp_path / "b", stamp="x", log=quiet)
    b.run(max_iterations=2)
    run_b = b.run_dir
    del b
    resumed = LeagueTrainer.resume(run_b, log=quiet)
    resumed.run()
    assert np.array_equal(a.policy.get_flat(), resumed.policy.get_flat())
    assert a.total_steps == resumed.total_steps


def test_the_evaluator_applies_the_protocol_live_conditions():
    from evaluation.deterministic_eval import EvalProtocol, build_env

    env = build_env(EvalProtocol(action_repeat=3, obs_delay_max_steps=2), "idle", "orange", 1000)
    assert isinstance(env, LiveConditionsEnv) and env.action_repeat == 3
    assert not isinstance(build_env(EvalProtocol(), "idle", "orange", 1000), LiveConditionsEnv)
