"""A small synchronous vectorised environment for the Action V2 match env.

The environments live in the training process.  The simulator is cheap enough
(~0.5 ms per step) that the bottleneck is the policy, and batching the policy
forward pass over all environments is what matters.  A process pool would add
pickling overhead and Windows-spawn fragility for no benefit at this speed.
"""

from __future__ import annotations

from typing import Any, Callable, Iterator

import numpy as np


class VecEnv:
    """Runs ``n`` environments and batches their observations."""

    def __init__(self, env_fns: list[Callable[[], Any]], seed: int = 0):
        if not env_fns:
            raise ValueError("VecEnv needs at least one environment")
        self.envs = [fn() for fn in env_fns]
        self.n = len(self.envs)
        self._rng = np.random.default_rng(seed)
        self._episode_returns = np.zeros(self.n, dtype=np.float64)
        self._episode_lengths = np.zeros(self.n, dtype=np.float64)
        self.last_infos: list[dict[str, Any]] = [{} for _ in range(self.n)]
        self.obs_dim = 0

    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> np.ndarray:
        obs = []
        for i, env in enumerate(self.envs):
            o, _info = env.reset(seed=None if seed is None else seed + i)
            obs.append(o)
            self._episode_returns[i] = 0.0
            self._episode_lengths[i] = 0.0
        batch = np.asarray(obs, dtype=np.float32)
        self.obs_dim = batch.shape[1]
        return batch

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        obs = []
        rewards = np.zeros(self.n, dtype=np.float64)
        dones = np.zeros(self.n, dtype=bool)
        infos: list[dict[str, Any]] = []
        for i, env in enumerate(self.envs):
            o, r, terminated, truncated, info = env.step(actions[i])
            done = bool(terminated or truncated)
            self._episode_returns[i] += float(r)
            self._episode_lengths[i] += 1.0
            if done:
                # The episode statistics are only reported when the episode
                # actually ends.
                info["episode_return"] = float(self._episode_returns[i])
                info["episode_length"] = float(self._episode_lengths[i])
                info["final_observation"] = o
                o, _ = env.reset()
                self._episode_returns[i] = 0.0
                self._episode_lengths[i] = 0.0
            obs.append(o)
            rewards[i] = float(r)
            dones[i] = done
            infos.append(info)
        self.last_infos = infos
        return (
            np.asarray(obs, dtype=np.float32),
            rewards,
            dones,
            infos,
        )

    def close(self) -> None:
        for env in self.envs:
            try:
                env.close()
            except Exception:  # pragma: no cover - best effort
                pass


def iter_finite(minimum: float, maximum: float, count: int) -> Iterator[float]:
    if count <= 1:
        yield maximum
        return
    step = (maximum - minimum) / (count - 1)
    for i in range(count):
        yield minimum + step * i
