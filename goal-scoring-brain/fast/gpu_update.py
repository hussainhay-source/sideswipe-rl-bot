"""The PPO update on the GPU (GSB phase 2), as a drop-in for the numpy one.

The same hand-written equations as training/ppo.py
(FactorisedCategoricalPolicy.evaluate_actions, Adam.step) and
scripts/run_training_v2.py (_entropy_gradients), in float64 with PyTorch on
CUDA.  The parameters and the Adam moments stay numpy arrays owned by the
trainer (so checkpoints and resumes are unchanged): each call uploads what it
needs and every Adam step writes its results back into those arrays.

The GPU sums the matrix products in another order than numpy's BLAS, so the
results differ in the last bits (about 1e-15 relative), as two BLAS libraries
would; fast/check_gpu_update.py measures it.

``install()`` patches the three functions in THIS process (the trainer's main
process); nothing else changes.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# GSB_GPU_F32=1 (2026-12-15, for bigger networks): the update in float32 (the
# laptop GPU does float64 at 1/32 speed). Parameters and Adam moments stay
# float64 numpy arrays; only the GPU arithmetic changes. Unset = float64 as before.
import os as _os
F64 = torch.float32 if _os.environ.get("GSB_GPU_F32") == "1" else torch.float64
# GSB_LR_SCALE="W2=0.1,Wp=0.5" (2026-12-15): per-parameter learning-rate factors
# (e.g. a slower new layer after deepening). Unset = every factor 1, as before.
_LR_SCALE = {kv.split("=")[0]: float(kv.split("=")[1])
             for kv in _os.environ.get("GSB_LR_SCALE", "").split(",") if "=" in kv}


def _t(a: Any) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(a), dtype=F64, device=DEV)


# GPU copies of the parameters and the Adam moments, reused while the numpy
# arrays are unchanged (same object, same first / last value); one entry per
# (role, name), so the cache never grows
_MIRROR: dict[tuple, tuple] = {}


def _sig(a: np.ndarray) -> tuple:
    f = a.reshape(-1)
    return (id(a), float(f[0]), float(f[-1]), a.shape)


def _params(policy: Any) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in policy.params.items():
        out[k] = _cached(("p", k), v)
    return out


def _cached(key: tuple, arr: np.ndarray) -> torch.Tensor:
    hit = _MIRROR.get(key)
    if hit is not None and hit[0] == _sig(arr):
        return hit[1]
    g = _t(arr)
    _MIRROR[key] = (_sig(arr), g)
    return g


# the last forward pass (evaluate_actions -> entropy_gradients on the same minibatch)
_LAST: dict[str, Any] = {}


def _forward(policy: Any, P: dict[str, torch.Tensor], x: torch.Tensor):
    acts = [x]
    h = x
    for i in range(len(policy.hidden_sizes)):
        h = torch.tanh(h @ P[f"W{i}"] + P[f"b{i}"])
        acts.append(h)
    feat = acts[-1]
    logits_all = feat @ P["Wp"] + P["bp"]
    crit = getattr(policy, "critic_hidden_sizes", ())
    if crit:   # V10: separate critic trunk; its activations ride along in acts.critic
        cacts = [x]
        hc = x
        for i in range(len(crit)):
            hc = torch.tanh(hc @ P[f"C{i}"] + P[f"c{i}"])
            cacts.append(hc)
        value = (hc @ P["Wv"] + P["bv"]).reshape(-1)
        acts = _Acts(acts); acts.critic = cacts
    else:
        value = (feat @ P["Wv"] + P["bv"]).reshape(-1)
    return acts, logits_all, value


class _Acts(list):
    """The actor activations (a list) plus, with a separate critic, .critic."""
    critic: list = None


def _log_softmax(z: torch.Tensor) -> torch.Tensor:
    m = z.max(dim=1, keepdim=True).values
    z = z - m
    return z - torch.log(torch.exp(z).sum(dim=1, keepdim=True))


def _backprop(policy: Any, P: dict[str, torch.Tensor], acts: list, d_logits: torch.Tensor,
              d_value: torch.Tensor | None) -> dict[str, torch.Tensor]:
    grads = {k: torch.zeros_like(v) for k, v in P.items()}
    feat = acts[-1]
    grads["Wp"] = feat.T @ d_logits
    grads["bp"] = d_logits.sum(dim=0)
    d_feat = d_logits @ P["Wp"].T
    crit = getattr(policy, "critic_hidden_sizes", ())
    if crit:
        # V10: the value loss trains the critic trunk only (never the actor)
        if d_value is not None:
            cacts = acts.critic
            hc = cacts[-1]
            grads["Wv"] = hc.T @ d_value[:, None]
            grads["bv"] = d_value.sum().reshape(1)
            d_c = d_value[:, None] @ P["Wv"].T
            for i in range(len(crit) - 1, -1, -1):
                d_pre = d_c * (1.0 - cacts[i + 1] ** 2)
                grads[f"C{i}"] = cacts[i].T @ d_pre
                grads[f"c{i}"] = d_pre.sum(dim=0)
                if i > 0:
                    d_c = d_pre @ P[f"C{i}"].T
        d_value = None
    if d_value is not None:
        d_feat = d_feat + d_value[:, None] @ P["Wv"].T
        grads["Wv"] = feat.T @ d_value[:, None]
        grads["bv"] = d_value.sum().reshape(1)
    for i in range(len(policy.hidden_sizes) - 1, -1, -1):
        h_cur = acts[i + 1]
        d_pre = d_feat * (1.0 - h_cur ** 2)
        grads[f"W{i}"] = acts[i].T @ d_pre
        grads[f"b{i}"] = d_pre.sum(dim=0)
        if i > 0:
            d_feat = d_pre @ P[f"W{i}"].T
    return grads


def evaluate_actions(self: Any, obs, actions, old_logp, advantages, returns, old_values,
                     clip_ratio: float, value_clip: float, entropy_coef: float, value_coef: float):
    """FactorisedCategoricalPolicy.evaluate_actions on the GPU (grads stay on the GPU)."""
    P = _params(self)
    x = _t(obs)
    act = torch.as_tensor(np.asarray(actions), dtype=torch.int64, device=DEV)
    old_logp, adv, ret, old_v = _t(old_logp), _t(advantages), _t(returns), _t(old_values)
    acts, logits_all, value = _forward(self, P, x)
    _LAST.clear()
    _LAST.update(key=(obs.shape, float(obs[0, 0]), float(obs[-1, -1]), float(obs[obs.shape[0] // 2, 1])),
                 params=tuple(id(v) for v in P.values()), acts=acts, logits=logits_all, x=x)
    batch = x.shape[0]
    rows = torch.arange(batch, device=DEV)
    logp = torch.zeros(batch, dtype=F64, device=DEV)
    entropy = torch.zeros(batch, dtype=F64, device=DEV)
    heads = []
    off = 0
    for k, n in enumerate(self.action_dims):
        head = logits_all[:, off:off + n]
        logsm = _log_softmax(head)
        logp = logp + logsm[rows, act[:, k]]
        probs = torch.exp(logsm)
        entropy = entropy - torch.sum(probs * logsm, dim=1)
        heads.append((off, n, logsm, probs))
        off += n
    ratio = torch.exp(torch.clamp(logp - old_logp, -20.0, 20.0))
    pg1 = -adv * ratio
    pg2 = -adv * torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio)
    pg = torch.maximum(pg1, pg2)
    use_pg1 = pg1 >= pg2
    inside = (ratio >= 1.0 - clip_ratio) & (ratio <= 1.0 + clip_ratio)
    d_logp = torch.where(use_pg1, -adv * ratio, -adv * inside.to(F64)) / batch
    v_clipped = old_v + torch.clamp(value - old_v, -value_clip, value_clip)
    loss1 = (value - ret) ** 2
    loss2 = (v_clipped - ret) ** 2
    use_unclipped = loss1 >= loss2
    value_inside = torch.abs(value - old_v) <= value_clip
    d_value = torch.where(use_unclipped, value - ret,
                          torch.where(value_inside, v_clipped - ret, torch.zeros_like(value)))
    d_value = d_value * value_coef / batch
    d_logits = torch.zeros((batch, int(sum(self.action_dims))), dtype=F64, device=DEV)
    for k, (off, n, logsm, probs) in enumerate(heads):
        onehot = torch.zeros_like(probs)
        onehot[rows, act[:, k]] = 1.0
        d_logits[:, off:off + n] = (onehot - probs) * d_logp[:, None]
    grads = _backprop(self, P, acts, d_logits, d_value)
    m = torch.stack([pg.mean(), (0.5 * torch.maximum(loss1, loss2)).mean(), entropy.mean(),
                     (old_logp - logp).mean(), (pg2 > pg1).to(F64).mean()]).cpu().numpy()
    metrics = {"policy_loss": float(m[0]), "value_loss": float(m[1]), "entropy": float(m[2]),
               "approx_kl": float(m[3]), "clip_fraction": float(m[4])}
    return grads, metrics


def entropy_gradients(policy: Any, obs, actions, coef: float, batch: int) -> dict[str, torch.Tensor]:
    """scripts/run_training_v2._entropy_gradients on the GPU."""
    P = _params(policy)
    key = (obs.shape, float(obs[0, 0]), float(obs[-1, -1]), float(obs[obs.shape[0] // 2, 1]))
    if _LAST.get("key") == key and _LAST.get("params") == tuple(id(v) for v in P.values()):
        acts, logits_all, x = _LAST["acts"], _LAST["logits"], _LAST["x"]
    else:
        x = _t(obs)
        acts, logits_all, _value = _forward(policy, P, x)
    d_logits = torch.zeros((x.shape[0], int(sum(policy.action_dims))), dtype=F64, device=DEV)
    off = 0
    for n in policy.action_dims:
        logsm = _log_softmax(logits_all[:, off:off + n])
        probs = torch.exp(logsm)
        ent = -torch.sum(probs * logsm, dim=1, keepdim=True)
        d_logits[:, off:off + n] = probs * (logsm + ent) * (coef / batch)
        off += n
    return _backprop(policy, P, acts, d_logits, None)


def adam_step(self: Any, params: dict, grads: dict, lr: float, max_grad_norm: float) -> float:
    """training.ppo.Adam.step on the GPU; params / m / v are written back (numpy)."""
    gs = {k: (g if isinstance(g, torch.Tensor) else _t(g)) for k, g in grads.items()}
    keys = list(gs)
    sq = torch.stack([torch.sum(g * g) for g in gs.values()]).cpu().numpy()
    sqd = dict(zip(keys, (float(v) for v in sq)))
    # V10: with a separate critic the actor and the critic are clipped apart, so
    # large value gradients never shrink the policy step
    if any(k.startswith("C") for k in keys):
        crit_keys = {k for k in keys if k[0] in "Cc" or k in ("Wv", "bv")}
        groups = [[k for k in keys if k not in crit_keys], [k for k in keys if k in crit_keys]]
    else:
        groups = [keys]
    gscale = {}
    total = 0.0
    for grp in groups:
        norm = math.sqrt(sum(sqd[k] for k in grp))
        total = max(total, norm) if len(groups) > 1 else norm
        f = max_grad_norm / (norm + 1e-8) if (max_grad_norm > 0 and norm > max_grad_norm) else 1.0
        for k in grp:
            gscale[k] = f
    scale = 1.0
    self.t += 1
    b1, b2 = self.betas
    bias1 = 1.0 - b1 ** self.t
    bias2 = 1.0 - b2 ** self.t
    P = {k: _cached(("p", k), params[k]) for k in gs}
    new = {}
    lr_all = lr
    for k, g in gs.items():
        lr = lr_all * _LR_SCALE.get(k, 1.0)
        g = g * (scale * gscale[k])
        m = b1 * _cached(("m", k), self.m[k]) + (1 - b1) * g
        v = b2 * _cached(("v", k), self.v[k]) + (1 - b2) * (g * g)
        m_hat = m / bias1
        v_hat = v / bias2
        p = P[k] - lr * m_hat / (torch.sqrt(v_hat) + self.eps)
        new[k] = (m, v, p)
    _LAST.clear()
    if _DEFER:
        # GSB_GPU_DEFER=1 (2026-12-15): keep the new values on the GPU only. The
        # numpy arrays stay unchanged until flush(), so their signatures map to
        # the newest GPU tensors in _MIRROR; flush() writes them back once.
        for k, (m, v, p) in new.items():
            _MIRROR[("m", k)] = (_sig(self.m[k]), m)
            _MIRROR[("v", k)] = (_sig(self.v[k]), v)
            _MIRROR[("p", k)] = (_sig(params[k]), p)
            _PENDING[k] = (m, v, p)
        _PENDING_OWNER[:] = [self, params]
        return total
    _write_back(self, params, new)
    return total


_DEFER = _os.environ.get("GSB_GPU_DEFER") == "1"
_PENDING: dict = {}
_PENDING_OWNER: list = []


def flush(self: Any, params: dict) -> None:
    """Write the deferred Adam results back into the numpy arrays (once per update)."""
    if not _PENDING:
        return
    assert _PENDING_OWNER and _PENDING_OWNER[0] is self and _PENDING_OWNER[1] is params
    new = dict(_PENDING)
    _PENDING.clear()
    _PENDING_OWNER.clear()
    _write_back(self, params, new)


def _write_back(self: Any, params: dict, new: dict) -> None:
    # write back (one transfer) and keep the GPU copies for the next minibatch
    flat = torch.cat([torch.cat([m.reshape(-1), v.reshape(-1), p.reshape(-1)]) for m, v, p in new.values()]).cpu().numpy().astype(np.float64, copy=False)
    i = 0
    for k, (m, v, p) in new.items():
        n = p.numel()
        mk = flat[i:i + n].reshape(p.shape); i += n
        vk = flat[i:i + n].reshape(p.shape); i += n
        pk = flat[i:i + n].reshape(p.shape); i += n
        self.m[k] = mk.copy()
        self.v[k] = vk.copy()
        params[k][...] = pk
        _MIRROR[("m", k)] = (_sig(self.m[k]), m)
        _MIRROR[("v", k)] = (_sig(self.v[k]), v)
        _MIRROR[("p", k)] = (_sig(params[k]), p)


def act(self: Any, obs: np.ndarray, rng: np.random.Generator, greedy: bool = False):
    """FactorisedCategoricalPolicy.act with the forward pass on the GPU (GSB_GPU_ACT=1).

    Same sampling code and the same rng draws as training/ppo.py; only the
    logits / value come from the GPU (in the update's dtype). For the trainer's
    batched rollout in the main process (2026-12-15, the 3x1024 network made
    the numpy forward the bottleneck).
    """
    P = _params(self)
    with torch.no_grad():
        _acts, logits_all, value = _forward(self, P, _t(obs))
        la = logits_all.double().cpu().numpy()
        value = value.double().cpu().numpy()
    logits = np.split(la, self._splits, axis=1)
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


def install(train_league_module: Any) -> None:
    """Patch the update of this process (call after importing scripts/train_league)."""
    if not torch.cuda.is_available():
        raise RuntimeError("gpu_update: CUDA is not available")
    from training import ppo

    ppo.FactorisedCategoricalPolicy.evaluate_actions = evaluate_actions
    ppo.Adam.step = adam_step
    ppo.Adam.flush = flush
    if _os.environ.get("GSB_GPU_ACT") == "1":
        ppo.FactorisedCategoricalPolicy.act = act
    train_league_module._entropy_gradients = entropy_gradients
