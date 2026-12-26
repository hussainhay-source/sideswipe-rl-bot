"""Finite-difference gradient check for the NumPy PPO implementation.

A wrong gradient silently ruins a training run, so the check is part of the
test suite: the analytic gradients of the PPO-Clip policy and value losses are
compared with a central finite difference of the same scalar objective.
"""

from __future__ import annotations

import numpy as np

from training.ppo import FactorisedCategoricalPolicy


def _objective(
    policy: FactorisedCategoricalPolicy,
    obs: np.ndarray,
    actions: np.ndarray,
    logp_old: np.ndarray,
    advantages: np.ndarray,
    returns: np.ndarray,
    old_values: np.ndarray,
    clip_ratio: float,
    value_clip: float,
    value_coef: float,
) -> float:
    logits, value = policy.forward(obs)
    logp, _entropy = policy.log_prob_entropy(logits, value, actions)
    ratio = np.exp(np.clip(logp - logp_old, -20.0, 20.0))
    pg1 = -advantages * ratio
    pg2 = -advantages * np.clip(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio)
    pg = np.maximum(pg1, pg2)
    v_clipped = old_values + np.clip(value - old_values, -value_clip, value_clip)
    loss1 = (value - returns) ** 2
    loss2 = (v_clipped - returns) ** 2
    value_loss = 0.5 * np.maximum(loss1, loss2)
    return float(np.mean(pg) + value_coef * np.mean(value_loss))


def test_ppo_gradients_match_finite_differences():
    rng = np.random.default_rng(3)
    obs_dim, batch = 7, 24
    policy = FactorisedCategoricalPolicy(obs_dim, (3, 2, 9), (12, 10), rng)
    obs = rng.standard_normal((batch, obs_dim))
    actions = np.stack(
        [
            rng.integers(0, 3, size=batch),
            rng.integers(0, 2, size=batch),
            rng.integers(0, 9, size=batch),
        ],
        axis=1,
    )
    logp_old = policy.act(obs, rng)[1]
    advantages = rng.standard_normal(batch)
    returns = rng.standard_normal(batch)
    old_values = policy.forward(obs)[1]
    clip_ratio, value_clip, value_coef = 0.2, 0.2, 0.5

    grads, _metrics = policy.evaluate_actions(
        obs,
        actions,
        logp_old,
        advantages,
        returns,
        old_values,
        clip_ratio,
        value_clip,
        0.0,
        value_coef,
    )

    base = policy.get_flat()
    eps = 1e-6
    checked = 0
    for key in sorted(policy.params):
        size = policy.params[key].size
        offset = 0
        for other in sorted(policy.params):
            if other == key:
                break
            offset += policy.params[other].size
        for _ in range(4):
            j = int(rng.integers(0, size))
            flat = base.copy()
            flat[offset + j] += eps
            policy.set_flat(flat)
            plus = _objective(
                policy, obs, actions, logp_old, advantages, returns, old_values,
                clip_ratio, value_clip, value_coef,
            )
            flat = base.copy()
            flat[offset + j] -= eps
            policy.set_flat(flat)
            minus = _objective(
                policy, obs, actions, logp_old, advantages, returns, old_values,
                clip_ratio, value_clip, value_coef,
            )
            numeric = (plus - minus) / (2.0 * eps)
            analytic = grads[key].ravel()[j]
            assert abs(numeric - analytic) < 1e-3 * max(1.0, abs(numeric)), (
                key,
                j,
                analytic,
                numeric,
            )
            checked += 1
    policy.set_flat(base)
    assert checked >= 20


def test_policy_act_sampling_is_distributed_like_the_policy():
    rng = np.random.default_rng(5)
    policy = FactorisedCategoricalPolicy(4, (3, 2), (8,), rng)
    obs = rng.standard_normal((20000, 4))
    actions, logp, entropy, value = policy.act(obs, rng)
    assert actions.shape == (20000, 2)
    assert value.shape == (20000,)
    counts = np.bincount(actions[:, 0], minlength=3) / 20000.0
    # The head starts close to uniform (small random init).
    assert counts.min() > 0.25
    assert counts.max() < 0.45
    assert entropy.mean() > 0.5


def test_entropy_gradient_matches_finite_differences():
    """The entropy bonus must push the policy towards a wider distribution."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.run_training_v1 import _entropy_gradients

    rng = np.random.default_rng(11)
    obs_dim, batch = 5, 16
    policy = FactorisedCategoricalPolicy(obs_dim, (4, 3), (9,), rng)
    obs = rng.standard_normal((batch, obs_dim))
    actions = np.stack(
        [rng.integers(0, 4, batch), rng.integers(0, 3, batch)], axis=1
    )
    coef = 0.05
    grads = _entropy_gradients(policy, obs, actions, coef, batch)

    def entropy(flat) -> float:
        policy.set_flat(flat)
        logits, _value = policy.forward(obs)
        logp, entropy = policy.log_prob_entropy(logits, _value, actions)
        return float(coef * entropy.mean())

    base = policy.get_flat()
    eps = 1e-6
    for key in sorted(policy.params):
        size = policy.params[key].size
        offset = 0
        for other in sorted(policy.params):
            if other == key:
                break
            offset += policy.params[other].size
        for _ in range(3):
            j = int(rng.integers(0, size))
            flat = base.copy()
            flat[offset + j] += eps
            plus = entropy(flat)
            flat = base.copy()
            flat[offset + j] -= eps
            minus = entropy(flat)
            numeric = (plus - minus) / (2.0 * eps)
            analytic = grads[key].ravel()[j]
            assert abs(numeric - analytic) < 1e-3 * max(1.0, abs(numeric)), (
                key,
                j,
                analytic,
                numeric,
            )
    policy.set_flat(base)


def test_optimizer_reduces_a_simple_quadratic():
    from training.ppo import Adam

    params = {"w": np.zeros((3, 3))}
    opt = Adam(params, 0.1)
    for _ in range(200):
        grads = {"w": 2.0 * params["w"]}
        opt.step(params, grads, 0.1, 0.0)
    assert np.all(np.abs(params["w"]) < 1e-3)
