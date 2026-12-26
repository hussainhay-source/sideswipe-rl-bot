"""Short memory for the policy (GSB-TRAINING-V5.md).

The policy decides 10 times a second from one observation.  The memory
features add what a single frame cannot show: how every observed value
changed since the previous decision, and which action the policy chose then.

    x = [obs_t (52), obs_t - obs_{t-1} (52), one-hot(action_{t-1}) (12)]  = 116

Built the same way in training (``MemoryEnv``, around the live-conditions
wrapper), by evaluation agents and self-play opponents, and by the live
runner at every decision.  A 52-input checkpoint is widened to 116 inputs
with zero weights on the new inputs (``widen_policy``), so it starts out
exactly as it was and only then learns to use the memory.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from observations.v3 import OBS_V3_DIM

ACTION_NVEC = (3, 2, 2, 5)
ACTION_ONEHOT_DIM = int(sum(ACTION_NVEC))
MEMORY_DIM = 2 * OBS_V3_DIM + ACTION_ONEHOT_DIM


def action_onehot(action: Optional[Any]) -> np.ndarray:
    out = np.zeros(ACTION_ONEHOT_DIM, dtype=np.float32)
    if action is None:
        return out
    off = 0
    for n, a in zip(ACTION_NVEC, np.asarray(action).reshape(-1)[:4]):
        out[off + int(a)] = 1.0
        off += n
    return out


class MemoryFeatures:
    """Per-player memory: ``build(obs)`` before a decision, ``commit(obs, action)`` after."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.prev_obs: Optional[np.ndarray] = None
        self.prev_action: Optional[np.ndarray] = None

    def build(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32).reshape(-1)
        delta = np.zeros_like(obs) if self.prev_obs is None else obs - self.prev_obs
        return np.concatenate([obs, delta, action_onehot(self.prev_action)]).astype(np.float32)

    def commit(self, obs: np.ndarray, action: Any) -> None:
        self.prev_obs = np.asarray(obs, dtype=np.float32).reshape(-1).copy()
        self.prev_action = np.asarray(action, dtype=np.int64).reshape(-1)[:4].copy()


class MemoryEnv:
    """Wraps one episode env (after the live conditions): observations become
    the 116-value memory input; everything else is the wrapped env."""

    def __init__(self, env: Any) -> None:
        self.env = env
        self.memory = MemoryFeatures()
        self._last_obs: Optional[np.ndarray] = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.memory.reset()
        self._last_obs = np.asarray(obs, dtype=np.float32)
        return self.memory.build(self._last_obs), info

    def step(self, action: Any):
        self.memory.commit(self._last_obs, action)
        obs, r, term, trunc, info = self.env.step(action)
        self._last_obs = np.asarray(obs, dtype=np.float32)
        return self.memory.build(self._last_obs), r, term, trunc, info


def widen_policy(policy: Any, normaliser: Any, rng: np.random.Generator) -> tuple[Any, Any]:
    """A 52-input policy + normaliser as a 116-input pair with identical outputs."""
    from training.ppo import FactorisedCategoricalPolicy, RunningNormaliser

    if int(policy.obs_dim) == MEMORY_DIM:
        return policy, normaliser
    if int(policy.obs_dim) != OBS_V3_DIM:
        raise ValueError(f"cannot widen a {policy.obs_dim}-input policy")
    wide = FactorisedCategoricalPolicy(MEMORY_DIM, tuple(policy.action_dims), tuple(policy.hidden_sizes), rng)
    for k, v in policy.params.items():
        wide.params[k] = np.array(v, dtype=np.float64, copy=True)
    w0 = np.zeros((MEMORY_DIM, policy.params["W0"].shape[1]), dtype=np.float64)
    w0[:OBS_V3_DIM] = policy.params["W0"]
    wide.params["W0"] = w0
    norm = RunningNormaliser(MEMORY_DIM)
    norm.mean[:OBS_V3_DIM] = np.asarray(normaliser.mean, dtype=np.float64)
    norm.var[:OBS_V3_DIM] = np.asarray(normaliser.var, dtype=np.float64)
    norm.count = float(getattr(normaliser, "count", 1.0))
    return wide, norm
