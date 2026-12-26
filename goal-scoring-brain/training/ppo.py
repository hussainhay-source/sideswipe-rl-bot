"""A dependency-free PPO implementation in NumPy.

Why PPO
-------
The action space is a *factorised* ``MultiDiscrete([3,2,2,9,3,3])``: six
independent discrete axes (drive, jump hold, boost, flip direction, air roll,
air control).  PPO is the right choice here because

* it is **on-policy** and stable with a small network, which matters when the
  simulator is the bottleneck and every sample is expensive;
* it handles discrete action spaces natively - the policy is a set of six
  categorical heads, so the 972 combinations never need an exponential output
  layer and the agent can learn each axis separately before combining them;
* it is robust to a *changing curriculum* (the opponent pool changes during
  training) because it never re-uses stale samples;
* clipped updates keep the policy from collapsing when a rare shot finally
  pays off.

There is no PyTorch / TensorFlow in this environment and installing packages
needs approval, so the network, the Adam optimiser and the GAE/PPO update are
implemented directly on NumPy arrays.  The implementation follows the standard
PPO-Clip formulation (Schulman et al. 2017) with a clipped value loss.

Everything is deterministic given a seed: the seeds of the environment, the
policy and the opponent pool are derived from one master seed and stored in the
checkpoint.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


# ----------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------
@dataclass
class PPOConfig:
    n_envs: int = 8
    rollout_steps: int = 256
    hidden_sizes: tuple[int, ...] = (256, 256)
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_ratio: float = 0.20
    value_clip: float = 0.20
    entropy_coef: float = 0.010
    value_coef: float = 0.50
    learning_rate: float = 3e-4
    final_learning_rate: float = 1e-4
    max_grad_norm: float = 0.50
    update_epochs: int = 4
    minibatch_size: int = 256
    normalise_observations: bool = True
    seed: int = 0
    log_interval: int = 1

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["hidden_sizes"] = list(self.hidden_sizes)
        return d


@dataclass
class TrainingStats:
    iteration: int = 0
    total_steps: int = 0
    episode_reward: float = 0.0
    episode_length: float = 0.0
    episodes_finished: int = 0
    mean_reward: float = 0.0
    mean_episode_reward: float = 0.0
    mean_episode_length: float = 0.0
    policy_loss: float = 0.0
    value_loss: float = 0.0
    entropy: float = 0.0
    approx_kl: float = 0.0
    clip_fraction: float = 0.0
    explained_variance: float = 0.0
    learning_rate: float = 0.0
    goal_rate: float = 0.0
    own_goal_rate: float = 0.0
    shot_rate: float = 0.0
    rejected_rate: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# ----------------------------------------------------------------------
# network
# ----------------------------------------------------------------------
class FactorisedCategoricalPolicy:
    """MLP with one categorical head per action axis."""

    def __init__(
        self,
        obs_dim: int,
        action_dims: tuple[int, ...],
        hidden_sizes: tuple[int, ...],
        rng: np.random.Generator,
        critic_hidden_sizes: tuple[int, ...] = (),
    ):
        self.obs_dim = int(obs_dim)
        self.action_dims = tuple(int(d) for d in action_dims)
        self.hidden_sizes = tuple(int(h) for h in hidden_sizes)
        # V10 (2026-12-16): () = the value head reads the shared trunk (before);
        # otherwise a separate critic trunk C0.. with the value head on top
        self.critic_hidden_sizes = tuple(int(h) for h in critic_hidden_sizes)
        self.rng = rng

        sizes = [self.obs_dim] + list(self.hidden_sizes)
        self.params: dict[str, np.ndarray] = {}
        for i in range(len(self.hidden_sizes)):
            w = rng.standard_normal((sizes[i], sizes[i + 1])) * math.sqrt(2.0 / sizes[i])
            b = np.zeros(sizes[i + 1], dtype=np.float64)
            self.params[f"W{i}"] = w
            self.params[f"b{i}"] = b
        total_out = int(sum(self.action_dims))
        self.params["Wp"] = (
            rng.standard_normal((self.hidden_sizes[-1], total_out)) * 0.01
        )
        self.params["bp"] = np.zeros(total_out, dtype=np.float64)
        if self.critic_hidden_sizes:
            cs = [self.obs_dim] + list(self.critic_hidden_sizes)
            for i in range(len(self.critic_hidden_sizes)):
                self.params[f"C{i}"] = rng.standard_normal((cs[i], cs[i + 1])) * math.sqrt(2.0 / cs[i])
                self.params[f"c{i}"] = np.zeros(cs[i + 1], dtype=np.float64)
        v_in = self.critic_hidden_sizes[-1] if self.critic_hidden_sizes else self.hidden_sizes[-1]
        self.params["Wv"] = (
            rng.standard_normal((v_in, 1)) * 0.01
        )
        self.params["bv"] = np.zeros(1, dtype=np.float64)
        self._splits = np.cumsum(self.action_dims)[:-1]

    # -- parameter helpers ---------------------------------------------
    def get_flat(self) -> np.ndarray:
        return np.concatenate([self.params[k].ravel() for k in sorted(self.params)])

    def set_flat(self, flat: np.ndarray) -> None:
        i = 0
        for k in sorted(self.params):
            n = self.params[k].size
            self.params[k] = flat[i : i + n].reshape(self.params[k].shape)
            i += n

    # -- forward --------------------------------------------------------
    def forward(self, obs: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        x = np.asarray(obs, dtype=np.float64)
        activations = [x]
        h = x
        for i in range(len(self.hidden_sizes)):
            h = np.tanh(h @ self.params[f"W{i}"] + self.params[f"b{i}"])
            activations.append(h)
        feat = activations[-1]
        logits_all = feat @ self.params["Wp"] + self.params["bp"]
        if self.critic_hidden_sizes:
            hc = x
            for i in range(len(self.critic_hidden_sizes)):
                hc = np.tanh(hc @ self.params[f"C{i}"] + self.params[f"c{i}"])
            value = (hc @ self.params["Wv"] + self.params["bv"]).ravel()
        else:
            value = (feat @ self.params["Wv"] + self.params["bv"]).ravel()
        logits = np.split(logits_all, self._splits, axis=1)
        return logits, value

    # -- distribution helpers --------------------------------------------
    @staticmethod
    def _log_softmax(logits: np.ndarray) -> np.ndarray:
        m = logits.max(axis=1, keepdims=True)
        z = logits - m
        return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

    def log_prob_entropy(
        self, logits: list[np.ndarray], value: np.ndarray, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        logp = np.zeros(value.shape[0], dtype=np.float64)
        entropy = np.zeros(value.shape[0], dtype=np.float64)
        for k, head in enumerate(logits):
            logsm = self._log_softmax(head)
            a = actions[:, k].astype(np.int64)
            logp += logsm[np.arange(head.shape[0]), a]
            probs = np.exp(logsm)
            entropy -= np.sum(probs * logsm, axis=1)
        return logp, entropy

    def act(
        self, obs: np.ndarray, rng: np.random.Generator, greedy: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        logits, value = self.forward(obs)
        actions = np.zeros((obs.shape[0], len(self.action_dims)), dtype=np.int64)
        logp = np.zeros(obs.shape[0], dtype=np.float64)
        entropy = np.zeros(obs.shape[0], dtype=np.float64)
        for k, head in enumerate(logits):
            logsm = self._log_softmax(head)
            probs = np.exp(logsm)
            if greedy:
                a = np.argmax(head, axis=1)
            else:
                cdf = np.cumsum(probs, axis=1)
                u = rng.random((probs.shape[0], 1))
                a = (u > cdf).sum(axis=1)
                a = np.clip(a, 0, head.shape[1] - 1)
            actions[:, k] = a
            logp += logsm[np.arange(head.shape[0]), a]
            entropy -= np.sum(probs * logsm, axis=1)
        return actions, logp, entropy, value

    # -- gradients --------------------------------------------------------
    def evaluate_actions(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        old_logp: np.ndarray,
        advantages: np.ndarray,
        returns: np.ndarray,
        old_values: np.ndarray,
        clip_ratio: float,
        value_clip: float,
        entropy_coef: float,
        value_coef: float,
    ) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        if self.critic_hidden_sizes:
            raise NotImplementedError("a separate critic is trained by fast/gpu_update.py only")
        logits, value = self.forward(obs)
        logp, entropy = self.log_prob_entropy(logits, value, actions)
        ratio = np.exp(np.clip(logp - old_logp, -20.0, 20.0))

        batch = obs.shape[0]
        adv = advantages
        pg1 = -adv * ratio
        pg2 = -adv * np.clip(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio)
        pg = np.maximum(pg1, pg2)
        # d(pg)/d(logp):
        #   * from pg1 the chain rule gives -adv * ratio,
        #   * from pg2 the clipped branch gives -adv inside the clip range and
        #     zero outside it (the clamp kills the gradient).
        use_pg1 = pg1 >= pg2
        inside = (ratio >= 1.0 - clip_ratio) & (ratio <= 1.0 + clip_ratio)
        d_logp = np.where(use_pg1, -adv * ratio, -adv * inside.astype(np.float64)) / batch

        # value loss with clipping
        v_clipped = old_values + np.clip(value - old_values, -value_clip, value_clip)
        loss1 = (value - returns) ** 2
        loss2 = (v_clipped - returns) ** 2
        use_unclipped = loss1 >= loss2
        # The clipped branch has a zero gradient when the value is outside the
        # clip window.
        value_inside = np.abs(value - old_values) <= value_clip
        d_value = np.where(
            use_unclipped,
            value - returns,
            np.where(value_inside, v_clipped - returns, 0.0),
        )
        d_value = d_value * value_coef / batch

        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        d_logits_all = np.zeros((batch, int(sum(self.action_dims))), dtype=np.float64)

        offset = 0
        for k, head in enumerate(logits):
            n = head.shape[1]
            logsm = self._log_softmax(head)
            probs = np.exp(logsm)
            a = actions[:, k].astype(np.int64)
            # d(-adv*ratio)/d(logits) = d_logp * d(logp)/d(logits)
            onehot = np.zeros_like(probs)
            onehot[np.arange(batch), a] = 1.0
            d_logsm = (onehot - probs) * d_logp[:, None]
            d_logits_all[:, offset : offset + n] = d_logsm
            offset += n

        # backprop through the trunk
        h = obs
        activations = [h]
        for i in range(len(self.hidden_sizes)):
            h = np.tanh(h @ self.params[f"W{i}"] + self.params[f"b{i}"])
            activations.append(h)
        feat = activations[-1]

        grads["Wp"] = feat.T @ d_logits_all
        grads["bp"] = d_logits_all.sum(axis=0)
        d_feat = d_logits_all @ self.params["Wp"].T
        d_feat += d_value[:, None] @ self.params["Wv"].T
        grads["Wv"] = feat.T @ d_value[:, None]
        grads["bv"] = np.array([d_value.sum()])

        for i in range(len(self.hidden_sizes) - 1, -1, -1):
            h_cur = activations[i + 1]
            d_pre = d_feat * (1.0 - h_cur**2)
            grads[f"W{i}"] = activations[i].T @ d_pre
            grads[f"b{i}"] = d_pre.sum(axis=0)
            if i > 0:
                d_feat = d_pre @ self.params[f"W{i}"].T

        metrics = {
            "policy_loss": float(np.mean(pg)),
            "value_loss": float(np.mean(0.5 * np.maximum(loss1, loss2))),
            "entropy": float(np.mean(entropy)),
            "approx_kl": float(np.mean(old_logp - logp)),
            "clip_fraction": float(np.mean((pg2 > pg1).astype(np.float64))),
        }
        return grads, metrics


# ----------------------------------------------------------------------
# optimiser
# ----------------------------------------------------------------------
class Adam:
    def __init__(self, params: dict[str, np.ndarray], lr: float, betas=(0.9, 0.999), eps=1e-8):
        self.betas = betas
        self.eps = eps
        self.lr = lr
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(
        self,
        params: dict[str, np.ndarray],
        grads: dict[str, np.ndarray],
        lr: float,
        max_grad_norm: float,
    ) -> float:
        total = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        scale = 1.0
        if max_grad_norm > 0 and total > max_grad_norm:
            scale = max_grad_norm / (total + 1e-8)
        self.t += 1
        b1, b2 = self.betas
        bias1 = 1.0 - b1**self.t
        bias2 = 1.0 - b2**self.t
        for k, g in grads.items():
            g = g * scale
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * (g * g)
            m_hat = self.m[k] / bias1
            v_hat = self.v[k] / bias2
            params[k] -= lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return total


# ----------------------------------------------------------------------
# observation normalisation
# ----------------------------------------------------------------------
class RunningNormaliser:
    def __init__(self, dim: int, clip: float = 10.0, eps: float = 1e-8):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = eps
        self.clip = clip

    def update(self, batch: np.ndarray) -> None:
        batch_mean = batch.mean(axis=0)
        batch_var = batch.var(axis=0)
        batch_count = batch.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / total
        self.mean = new_mean
        self.var = m2 / total
        self.count = total

    def normalise(self, batch: np.ndarray) -> np.ndarray:
        out = (batch - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(out, -self.clip, self.clip)

    def state_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "var": self.var.tolist(), "count": self.count}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state["count"])


# ----------------------------------------------------------------------
# checkpointing
# ----------------------------------------------------------------------
def save_checkpoint(
    path: Path,
    policy: FactorisedCategoricalPolicy,
    optimiser: Adam,
    normaliser: RunningNormaliser,
    config: PPOConfig,
    meta: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        params=np.concatenate([policy.params[k].ravel() for k in sorted(policy.params)]),
        obs_dim=policy.obs_dim,
        action_dims=np.asarray(policy.action_dims),
        hidden_sizes=np.asarray(policy.hidden_sizes),
        **({"critic_hidden_sizes": np.asarray(policy.critic_hidden_sizes)}
           if getattr(policy, "critic_hidden_sizes", ()) else {}),
        opt_m=np.concatenate([optimiser.m[k].ravel() for k in sorted(optimiser.m)]),
        opt_v=np.concatenate([optimiser.v[k].ravel() for k in sorted(optimiser.v)]),
        opt_t=optimiser.t,
        norm_mean=normaliser.mean,
        norm_var=normaliser.var,
        norm_count=normaliser.count,
    )
    path.with_suffix(".json").write_text(
        json.dumps({"config": config.as_dict(), "meta": meta}, indent=2),
        encoding="utf-8",
    )


def load_checkpoint(
    path: Path, rng: np.random.Generator
) -> tuple[FactorisedCategoricalPolicy, Adam, RunningNormaliser, dict[str, Any]]:
    data = np.load(path, allow_pickle=False)
    obs_dim = int(data["obs_dim"])
    action_dims = tuple(int(d) for d in data["action_dims"])
    hidden_sizes = tuple(int(h) for h in data["hidden_sizes"])
    critic = tuple(int(h) for h in data["critic_hidden_sizes"]) if "critic_hidden_sizes" in data.files else ()
    policy = FactorisedCategoricalPolicy(obs_dim, action_dims, hidden_sizes, rng, critic_hidden_sizes=critic)
    policy.set_flat(data["params"])
    optimiser = Adam(policy.params, lr=3e-4)
    keys = sorted(policy.params)
    m = data["opt_m"]
    v = data["opt_v"]
    i = 0
    for k in keys:
        n = policy.params[k].size
        optimiser.m[k] = m[i : i + n].reshape(policy.params[k].shape)
        optimiser.v[k] = v[i : i + n].reshape(policy.params[k].shape)
        i += n
    optimiser.t = int(data["opt_t"])
    normaliser = RunningNormaliser(obs_dim)
    normaliser.mean = data["norm_mean"]
    normaliser.var = data["norm_var"]
    normaliser.count = float(data["norm_count"])
    meta_path = path.with_suffix(".json")
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        meta = payload.get("meta", payload)
    return policy, optimiser, normaliser, meta


def load_policy_only(path: Path, rng: np.random.Generator, drop_critic: bool = True):
    """(policy, normaliser) of a checkpoint without the Adam moments (never read
    from the npz) and, by default, without a separate critic: for league
    opponents, which only act (2026-12-16; a 3x1024+critic checkpoint is
    ~107 MB, two thirds of it Adam moments)."""
    data = np.load(path, allow_pickle=False)
    obs_dim = int(data["obs_dim"])
    action_dims = tuple(int(d) for d in data["action_dims"])
    hidden_sizes = tuple(int(h) for h in data["hidden_sizes"])
    critic = tuple(int(h) for h in data["critic_hidden_sizes"]) if "critic_hidden_sizes" in data.files else ()
    policy = FactorisedCategoricalPolicy(obs_dim, action_dims, hidden_sizes, rng, critic_hidden_sizes=critic)
    policy.set_flat(np.array(data["params"]))
    if drop_critic and critic:
        for k in [k for k in policy.params if k[0] in "Cc"]:
            del policy.params[k]
        policy.params["Wv"] = np.zeros((hidden_sizes[-1], 1))
        policy.params["bv"] = np.zeros(1)
        policy.critic_hidden_sizes = ()
    normaliser = RunningNormaliser(obs_dim)
    normaliser.mean = data["norm_mean"]
    normaliser.var = data["norm_var"]
    normaliser.count = float(data["norm_count"])
    return policy, normaliser
