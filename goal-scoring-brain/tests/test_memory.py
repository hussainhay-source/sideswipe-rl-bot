"""Memory input (GSB-TRAINING-V5.md)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from observations.memory import MEMORY_DIM, MemoryEnv, MemoryFeatures, action_onehot, widen_policy  # noqa: E402
from training.ppo import FactorisedCategoricalPolicy, RunningNormaliser  # noqa: E402


def test_features_layout():
    m = MemoryFeatures()
    a = np.arange(52, dtype=np.float32)
    x0 = m.build(a)
    assert x0.shape == (MEMORY_DIM,) and np.all(x0[52:] == 0)
    m.commit(a, [2, 1, 0, 4])
    x1 = m.build(a + 1)
    assert np.allclose(x1[52:104], 1.0)
    assert np.array_equal(x1[104:], action_onehot([2, 1, 0, 4])) and x1[104:].sum() == 4


def test_the_env_wrapper_and_an_agent_build_the_same_input():
    from envs.live_conditions import wrap
    from envs.screen_env import ScreenEnv

    env = MemoryEnv(wrap(ScreenEnv(arena="scfield", team="orange", opponent="chaser", episode_seconds=2.0,
                                   max_goals=2), action_repeat=3, obs_delay_max_steps=2))
    agent = MemoryFeatures()
    x, _ = env.reset(seed=3)
    rng = np.random.default_rng(0)
    for _ in range(12):
        a = [int(rng.integers(0, n)) for n in (3, 2, 2, 5)]
        assert np.allclose(x, agent.build(x[:52]))
        agent.commit(x[:52], a)
        x, *_ = env.step(np.array(a))
    assert x.shape == (MEMORY_DIM,)


def test_widening_keeps_every_output():
    rng = np.random.default_rng(1)
    pol = FactorisedCategoricalPolicy(52, (3, 2, 2, 5), (32, 32), rng)
    norm = RunningNormaliser(52)
    norm.mean[:] = rng.normal(size=52)
    w, n = widen_policy(pol, norm, rng)
    obs = rng.normal(size=(6, 52))
    wide_in = np.concatenate([obs, rng.normal(size=(6, MEMORY_DIM - 52))], axis=1)
    a, b = pol.forward(norm.normalise(obs)), w.forward(n.normalise(wide_in))
    assert all(np.allclose(p, q) for p, q in zip(a[0], b[0])) and np.allclose(a[1], b[1])


def test_a_memory_opponent_decides_at_its_own_rate():
    from training.opponents import PolicyOpponent

    class Env:
        calls = 0

        def observation_for(self, team):
            Env.calls += 1
            return np.zeros(52, dtype=np.float32)

    rng = np.random.default_rng(0)
    pol = FactorisedCategoricalPolicy(MEMORY_DIM, (3, 2, 2, 5), (8,), rng)
    opp = PolicyOpponent(pol, RunningNormaliser(MEMORY_DIM), "blue", rng, decide_every=3)
    for _ in range(9):
        opp.act(Env())
    assert Env.calls == 3 and opp.memory is not None
