"""Compare one full PPO update (3 epochs x 32 minibatches of 1024): numpy vs GPU.

Same start (a real checkpoint, its optimiser state), same data, same shuffles.
Reports the largest relative difference of the parameters and Adam moments
after the update, the metrics, and the time of each.

    python fast/check_gpu_update.py
"""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import fast.gpu_update as G  # noqa: E402
from scripts.run_training_v2 import _entropy_gradients  # noqa: E402
from training import ppo  # noqa: E402
from training.rollout import normalise_advantages  # noqa: E402

CKPT = sorted((ROOT / "training_runs/live_v9f_20261212-204054/checkpoints").glob("iter_*.npz"))[-1]


def update(policy, opt, data, use_gpu: bool, seed: int = 5):
    obs, act, logp, val, adv, ret = data
    rng = np.random.default_rng(seed)
    idx = np.arange(obs.shape[0])
    evaluate = G.evaluate_actions if use_gpu else ppo.FactorisedCategoricalPolicy.evaluate_actions
    ent_fn = G.entropy_gradients if use_gpu else _entropy_gradients
    step = G.adam_step if use_gpu else ppo.Adam.step
    metrics = []
    for _epoch in range(3):
        rng.shuffle(idx)
        for s in range(0, obs.shape[0], 1024):
            mb = idx[s:s + 1024]
            mb_adv = normalise_advantages(adv[mb])
            grads, m = evaluate(policy, obs[mb], act[mb], logp[mb], mb_adv, ret[mb], val[mb],
                                0.2, 1e9, 0.0, 0.5)
            eg = ent_fn(policy, obs[mb], act[mb], 0.01, mb.size)
            for k, g in eg.items():
                grads[k] = grads[k] + g
            step(opt, policy.params, grads, 1.5e-4, 0.5)
            metrics.append(m)
    return metrics


def main() -> int:
    policy, opt, norm, _meta = ppo.load_checkpoint(CKPT, np.random.default_rng(0))
    print("checkpoint", CKPT.name, "| optimiser t", opt.t)
    rng = np.random.default_rng(1)
    n = 32768
    obs = np.clip(rng.normal(0, 1, (n, policy.obs_dim)), -10, 10)
    act = np.stack([rng.integers(0, d, n) for d in policy.action_dims], axis=1)
    logits, val = policy.forward(obs)
    logp = np.zeros(n)
    for k, head in enumerate(logits):
        ls = policy._log_softmax(head)
        logp += ls[np.arange(n), act[:, k]]
    logp += rng.normal(0, 0.05, n)
    adv = rng.normal(0, 1, n)
    ret = val + rng.normal(0, 0.5, n)
    data = (obs, act, logp, val, adv, ret)

    p_np, o_np = copy.deepcopy(policy), copy.deepcopy(opt)
    p_gpu, o_gpu = copy.deepcopy(policy), copy.deepcopy(opt)
    G.evaluate_actions(p_gpu, obs[:64], act[:64], logp[:64], adv[:64], ret[:64], val[:64], 0.2, 1e9, 0.0, 0.5)  # warm-up
    t = time.perf_counter(); m1 = update(p_np, o_np, data, False); t_np = time.perf_counter() - t
    t = time.perf_counter(); m2 = update(p_gpu, o_gpu, data, True); t_gpu = time.perf_counter() - t

    def rel(a, b):
        return float(np.max(np.abs(a - b)) / max(1e-300, np.max(np.abs(a))))
    worst_p = max(rel(p_np.params[k], p_gpu.params[k]) for k in p_np.params)
    worst_m = max(rel(o_np.m[k], o_gpu.m[k]) for k in o_np.m)
    worst_v = max(rel(o_np.v[k], o_gpu.v[k]) for k in o_np.v)
    moved = max(rel(policy.params[k], p_np.params[k]) for k in policy.params)
    worst_metric = max(abs(a[k] - b[k]) for a, b in zip(m1, m2) for k in a)
    print(f"after one full update (96 minibatches): parameter change {moved:.2e} (relative)")
    print(f"numpy vs GPU: params {worst_p:.2e}, adam m {worst_m:.2e}, adam v {worst_v:.2e} (max relative difference)")
    print(f"metrics max |difference| {worst_metric:.2e};  optimiser t {o_np.t} / {o_gpu.t}")
    print(f"time: numpy {t_np:.2f}s, GPU {t_gpu:.2f}s  ->  x{t_np / t_gpu:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
