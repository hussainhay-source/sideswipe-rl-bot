"""Minimal numpy policy / value networks (no torch required).

The environment itself does not depend on this module — it only exists so the
bundled demo trainer works out of the box.  If you have Stable-Baselines3 or
PyTorch available, feel free to ignore it and train with your own stack.
"""

from __future__ import annotations

import numpy as np


class Adam:
    def __init__(self, shape, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = np.zeros(shape, dtype=np.float64)
        self.v = np.zeros(shape, dtype=np.float64)
        self.t = 0

    def step(self, p, g):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        return p + self.lr * mh / (np.sqrt(vh) + self.eps)


class Policy:
    """obs -> 64 -> 64 -> act_dim Gaussian means, tanh squashed to [-1, 1]."""

    def __init__(self, obs_dim: int, act_dim: int = 4, hidden: int = 64, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0, 1 / np.sqrt(obs_dim), (obs_dim, hidden)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0, 1 / np.sqrt(hidden), (hidden, hidden)),
            "b2": np.zeros(hidden),
            "W3": rng.normal(0, 1 / np.sqrt(hidden), (hidden, act_dim)) * 0.1,
            "b3": np.zeros(act_dim),
            "log_std": np.full(act_dim, -0.7),
        }
        self.opt = {k: Adam(v.shape) for k, v in self.params.items()}
        self.act_dim = act_dim

    def forward(self, x):
        p = self.params
        h1 = np.tanh(x @ p["W1"] + p["b1"])
        h2 = np.tanh(h1 @ p["W2"] + p["b2"])
        mu = np.tanh(h2 @ p["W3"] + p["b3"])
        return mu, (h1, h2)

    def act(self, obs, deterministic=False):
        mu, _ = self.forward(np.atleast_2d(obs))
        mu = mu[0]
        if deterministic:
            return np.clip(mu, -1, 1)
        std = np.exp(np.clip(self.params["log_std"], -2.5, 0.4))
        return np.clip(mu + std * np.random.randn(self.act_dim), -1, 1)

    def update(self, obs, act, adv):
        n = obs.shape[0]
        p = self.params
        std = np.exp(np.clip(p["log_std"], -2.5, 0.4))

        mu, (h1, h2) = self.forward(obs)
        diff = (act - mu) / std
        dmu = (diff / std) * adv[:, None] * (1.0 - mu ** 2)

        grads = {"W3": h2.T @ dmu / n, "b3": dmu.mean(axis=0)}
        dh2 = (dmu @ p["W3"].T) * (1.0 - h2 ** 2)
        grads["W2"] = h1.T @ dh2 / n
        grads["b2"] = dh2.mean(axis=0)
        dh1 = (dh2 @ p["W2"].T) * (1.0 - h1 ** 2)
        grads["W1"] = obs.T @ dh1 / n
        grads["b1"] = dh1.mean(axis=0)
        grads["log_std"] = (adv[:, None] * (diff ** 2 - 1.0)).mean(axis=0)

        for k in p:
            p[k] = self.opt[k].step(p[k], grads[k])
        p["log_std"] = np.clip(p["log_std"], -2.5, 0.4)

    def save(self, path):
        np.savez(path, **self.params)

    def load(self, path):
        data = np.load(path)
        for k in self.params:
            if k in data:
                self.params[k] = data[k]
        return self

    def regress(self, obs, target):
        """One supervised MSE step towards ``target`` actions; returns the loss."""
        n = obs.shape[0]
        p = self.params
        mu, (h1, h2) = self.forward(obs)
        err = mu - target
        loss = float((err ** 2).mean())
        dmu = (-2.0 * err / n) * (1.0 - mu ** 2)  # negative: Adam ascends

        grads = {"W3": h2.T @ dmu, "b3": dmu.mean(axis=0)}
        dh2 = (dmu @ p["W3"].T) * (1.0 - h2 ** 2)
        grads["W2"] = h1.T @ dh2
        grads["b2"] = dh2.mean(axis=0)
        dh1 = (dh2 @ p["W2"].T) * (1.0 - h1 ** 2)
        grads["W1"] = obs.T @ dh1
        grads["b1"] = dh1.mean(axis=0)
        for k in ("W1", "b1", "W2", "b2", "W3", "b3"):
            p[k] = self.opt[k].step(p[k], grads[k])
        return loss


class ValueNet:
    """obs -> 64 -> 64 -> 1 state-value baseline."""

    def __init__(self, obs_dim: int, hidden: int = 64, seed: int = 1):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0, 1 / np.sqrt(obs_dim), (obs_dim, hidden)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0, 1 / np.sqrt(hidden), (hidden, hidden)),
            "b2": np.zeros(hidden),
            "W3": rng.normal(0, 1 / np.sqrt(hidden), (hidden, 1)) * 0.1,
            "b3": np.zeros(1),
        }
        self.opt = {k: Adam(v.shape) for k, v in self.params.items()}

    def forward(self, x):
        p = self.params
        h1 = np.tanh(x @ p["W1"] + p["b1"])
        h2 = np.tanh(h1 @ p["W2"] + p["b2"])
        v = (h2 @ p["W3"] + p["b3"])[:, 0]
        return v, (h1, h2)

    def predict(self, x):
        return self.forward(np.atleast_2d(x))[0]

    def update(self, obs, target):
        n = obs.shape[0]
        p = self.params
        v, (h1, h2) = self.forward(obs)
        dv = ((v - target) / n)[:, None]
        grads = {"W3": h2.T @ dv, "b3": dv.mean(axis=0)}
        dh2 = (dv @ p["W3"].T) * (1.0 - h2 ** 2)
        grads["W2"] = h1.T @ dh2
        grads["b2"] = dh2.mean(axis=0)
        dh1 = (dh2 @ p["W2"].T) * (1.0 - h1 ** 2)
        grads["W1"] = obs.T @ dh1
        grads["b1"] = dh1.mean(axis=0)
        for k in p:
            p[k] = self.opt[k].step(p[k], grads[k])


def discounted_returns(rewards, gamma=0.99):
    out = np.zeros(len(rewards))
    acc = 0.0
    for i in reversed(range(len(rewards))):
        acc = rewards[i] + gamma * acc
        out[i] = acc
    return out
