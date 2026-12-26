"""Grow the policy network without starting over (2026-12-15).

Step 1 ``collect``: the teacher checkpoint plays (sampled actions, like
training) in matches and school drills under the live conditions + game
rules. Each decision records the raw policy input, the teacher's logits and
value.

Step 2 ``train``: a bigger student (same inputs, outputs and normaliser) is
fitted on the GPU to the teacher's action distributions (KL per head) and
value (MSE).

Step 3 ``write``: the student becomes a normal checkpoint npz/json, for
``train_league.py --init-from``.

Nothing in the training code changes. Only files under --out are written.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DRILLS = ("school_attack", "school_recover", "school_save", "school_save_counter", "school_air_run",
          "school_keep_up", "school_dribble", "school_real", "school_kickoff", "school_real_attack",
          "school_dodge", "school_aerial_touch", "school_aerial_shot", "school_power_shot",
          "school_shadow", "school_clear_shot")


def _job(args):
    teacher, opp, drill, level, seed, team, out = args
    os.environ.setdefault("GSB_GAME_RULES", "1")
    from evaluation.deterministic_eval import EvalProtocol, build_env
    from evaluation.strength_suite import LIVE
    from observations.memory import MEMORY_DIM, MemoryFeatures
    from training.ppo import load_checkpoint

    pol, _o, norm, _m = load_checkpoint(Path(teacher), np.random.default_rng(0))
    mem = MemoryFeatures() if pol.obs_dim == MEMORY_DIM else None
    if drill is None:
        proto = EvalProtocol(**dict(LIVE, episode_seconds=60.0, max_goals=99), opponents=(opp,),
                             episodes_per_opponent=1, base_seed=seed, random_start_prob=0.3)
    else:
        proto = EvalProtocol(**dict(LIVE, episode_seconds=30.0, max_goals=99), opponents=(opp,),
                             episodes_per_opponent=1, base_seed=seed, random_start_prob=0.0,
                             school={"drill_prob": 1.0, "weights": {drill: 1.0}, "levels": {drill: level}})
    env = build_env(proto, opp, team, seed)
    obs, _ = env.reset(seed=seed)
    if mem is not None:
        mem.reset()
    rng = np.random.default_rng([seed, 31337])
    X, L, V = [], [], []
    done = False
    while not done:
        x = mem.build(obs) if mem is not None else obs
        x = np.asarray(x, dtype=np.float64)
        logits, value = pol.forward(norm.normalise(x[None, :]))
        a = []
        for head in logits:
            z = head[0] - head[0].max()
            p = np.exp(z) / np.exp(z).sum()
            a.append(int(min(len(p) - 1, (rng.random() > np.cumsum(p)).sum())))
        action = np.asarray(a, dtype=np.int64)
        if mem is not None:
            mem.commit(obs, action)
        X.append(x.astype(np.float32))
        L.append(np.concatenate([h[0] for h in logits]).astype(np.float32))
        V.append(np.float32(value[0]))
        obs, _r, te, tr, _i = env.step(action)
        done = bool(te or tr)
    tag = f"{seed}_{(drill or 'match')}_{opp.split(':')[0]}"
    np.savez_compressed(Path(out) / f"shard_{tag}.npz", x=np.stack(X), logits=np.stack(L), value=np.asarray(V))
    return len(X)


def collect(a):
    out = Path(a.out) / "data"
    out.mkdir(parents=True, exist_ok=True)
    opps = ["expert", "chaser_strong", "keeper"] + [f"ckpt:{c}" for c in a.ckpt_opponents]
    rng = np.random.default_rng(a.seed)
    jobs = []
    seed = a.seed * 100000
    for i in range(a.episodes):
        seed += 1
        team = "orange" if rng.random() < 0.5 else "blue"
        if rng.random() < a.match_frac:
            jobs.append((a.teacher, opps[i % len(opps)], None, 0, seed, team, str(out)))
        else:
            d = DRILLS[i % len(DRILLS)]
            jobs.append((a.teacher, ["expert", "chaser_strong", "keeper"][i % 3], d,
                         int(rng.integers(1, 4)), seed, team, str(out)))
    t0 = time.time(); n = 0; k = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for c in ex.map(_job, jobs, chunksize=2):
            n += c; k += 1
            if k % 50 == 0:
                print(f"{k}/{len(jobs)} episodes, {n} samples, {n / (time.time() - t0):.0f}/s", flush=True)
    print(f"done: {k} episodes, {n} samples in {time.time() - t0:.0f}s", flush=True)


def _load_data(out: Path):
    xs, ls, vs = [], [], []
    for f in sorted((out / "data").glob("shard_*.npz")):
        d = np.load(f)
        xs.append(d["x"]); ls.append(d["logits"]); vs.append(d["value"])
    return np.concatenate(xs), np.concatenate(ls), np.concatenate(vs)


def train(a):
    import torch
    from actions.v3 import N_VEC
    from training.ppo import FactorisedCategoricalPolicy, load_checkpoint

    out = Path(a.out)
    X, Lt, Vt = _load_data(out)
    tpol, _o, norm, _m = load_checkpoint(Path(a.teacher), np.random.default_rng(0))
    Xn = norm.normalise(X.astype(np.float64)).astype(np.float32)
    hs = tuple(int(h) for h in a.hidden.split(","))
    student = FactorisedCategoricalPolicy(tpol.obs_dim, tuple(N_VEC), hs, np.random.default_rng(a.seed))
    dev = torch.device("cuda")
    P = {k: torch.tensor(v, dtype=torch.float32, device=dev, requires_grad=True) for k, v in student.params.items()}
    opt = torch.optim.Adam(P.values(), lr=a.lr)
    N = len(Xn)
    perm = np.random.default_rng(a.seed).permutation(N)
    n_val = min(50000, N // 20)
    val, tr = perm[:n_val], perm[n_val:]
    Xg = torch.tensor(Xn, device=dev); Lg = torch.tensor(Lt, device=dev); Vg = torch.tensor(Vt, device=dev)
    splits = np.cumsum(N_VEC)[:-1].tolist()
    vscale = float(Vt.std() + 1e-6)

    def fwd(x):
        h = x
        for i in range(len(hs)):
            h = torch.tanh(h @ P[f"W{i}"] + P[f"b{i}"])
        return h @ P["Wp"] + P["bp"], (h @ P["Wv"] + P["bv"]).reshape(-1)

    def losses(idx):
        lo, v = fwd(Xg[idx])
        kl = 0.0; agree = []
        for s, t in zip(torch.tensor_split(lo, splits, dim=1), torch.tensor_split(Lg[idx], splits, dim=1)):
            lt = torch.log_softmax(t, 1); ls = torch.log_softmax(s, 1)
            kl = kl + (lt.exp() * (lt - ls)).sum(1).mean()
            agree.append((s.argmax(1) == t.argmax(1)).float().mean())
        vl = (((v - Vg[idx]) / vscale) ** 2).mean()
        return kl, vl, torch.stack(agree)

    steps = 0; t0 = time.time()
    bs = a.batch
    for ep in range(a.epochs):
        np.random.default_rng(a.seed + ep).shuffle(tr)
        for g in opt.param_groups:
            g["lr"] = a.lr * (0.5 * (1 + np.cos(np.pi * ep / a.epochs)))
        for i in range(0, len(tr) - bs + 1, bs):
            idx = torch.tensor(tr[i:i + bs], device=dev)
            kl, vl, _ = losses(idx)
            loss = kl + 0.5 * vl
            opt.zero_grad(); loss.backward(); opt.step(); steps += 1
        with torch.no_grad():
            kv, vv, ag = losses(torch.tensor(val, device=dev))
        print(f"epoch {ep + 1}/{a.epochs}: val KL {kv.item():.4f} (sum of 4 heads), value mse/var {vv.item():.4f}, "
              f"greedy agreement {[round(float(z), 3) for z in ag]} ({time.time() - t0:.0f}s)", flush=True)
    for k in student.params:
        student.params[k] = P[k].detach().double().cpu().numpy()
    np.savez(out / "student_params.npz", **student.params)
    (out / "student_meta.json").write_text(json.dumps({
        "teacher": str(a.teacher), "hidden_sizes": list(hs), "samples": int(N),
        "val_kl_sum": float(kv), "val_value_mse_over_var": float(vv),
        "val_greedy_agreement": [float(z) for z in ag]}, indent=2), encoding="utf-8")


def write(a):
    from training.ppo import Adam, FactorisedCategoricalPolicy, load_checkpoint, save_checkpoint

    out = Path(a.out)
    tpol, topt, norm, tmeta = load_checkpoint(Path(a.teacher), np.random.default_rng(0))
    p = np.load(out / "student_params.npz")
    hs = tuple(int(h) for h in a.hidden.split(","))
    student = FactorisedCategoricalPolicy(tpol.obs_dim, tpol.action_dims, hs, np.random.default_rng(0))
    for k in student.params:
        assert student.params[k].shape == p[k].shape, k
        student.params[k] = np.array(p[k], dtype=np.float64)
    opt = Adam(student.params, lr=1e-4)
    payload = json.loads(Path(a.teacher).with_suffix(".json").read_text(encoding="utf-8"))
    from training.ppo import PPOConfig
    cfg = PPOConfig(**{k: v for k, v in payload["config"].items() if k in PPOConfig.__dataclass_fields__})
    cfg.hidden_sizes = hs
    meta = dict(payload.get("meta", {}))
    meta["distilled_from"] = str(a.teacher)
    meta["distill"] = json.loads((out / "student_meta.json").read_text(encoding="utf-8"))
    dst = out / f"student_{'x'.join(map(str, hs))}.npz"
    save_checkpoint(dst, student, opt, norm, cfg, meta)
    print("wrote", dst)


def widen(a):
    """Function-preserving widening (net2wider with zero outgoing weights).

    Old units keep their weights. New units get small random incoming weights
    and ZERO weights into every old unit and into the heads, so the widened
    network computes exactly the teacher's logits and value. Gradients still
    reach the new units (their outgoing weights get gradients), so PPO can use
    the extra capacity from the first update.
    """
    from training.ppo import Adam, FactorisedCategoricalPolicy, PPOConfig, load_checkpoint, save_checkpoint

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t, _o, norm, _m = load_checkpoint(Path(a.teacher), np.random.default_rng(0))
    hs = tuple(int(h) for h in a.hidden.split(","))
    assert len(hs) == len(t.hidden_sizes) and all(n >= o for n, o in zip(hs, t.hidden_sizes))
    rng = np.random.default_rng(a.seed)
    s = FactorisedCategoricalPolicy(t.obs_dim, t.action_dims, hs, rng)
    sizes_t = [t.obs_dim] + list(t.hidden_sizes)
    sizes_s = [t.obs_dim] + list(hs)
    for i in range(len(hs)):
        W = rng.standard_normal((sizes_s[i], sizes_s[i + 1])) * math.sqrt(1.0 / sizes_s[i]) * a.new_scale
        W[:, :sizes_t[i + 1]] = 0.0                       # nothing new flows into old units ...
        W[:sizes_t[i], :sizes_t[i + 1]] = t.params[f"W{i}"]  # ... except the old weights
        b = np.zeros(sizes_s[i + 1]); b[:sizes_t[i + 1]] = t.params[f"b{i}"]
        s.params[f"W{i}"] = W; s.params[f"b{i}"] = b
    for k in ("Wp", "Wv"):
        W = np.zeros((hs[-1], t.params[k].shape[1])); W[:t.hidden_sizes[-1]] = t.params[k]
        s.params[k] = W
    s.params["bp"] = t.params["bp"].copy(); s.params["bv"] = t.params["bv"].copy()
    # exactness check on the collected inputs (or random ones)
    data = sorted((out / "data").glob("shard_*.npz"))[:20]
    X = np.concatenate([np.load(f)["x"] for f in data]).astype(np.float64) if data else \
        rng.standard_normal((2000, t.obs_dim))
    xn = norm.normalise(X)
    lt, vt = t.forward(xn); ls, vs = s.forward(xn)
    dl = max(float(np.abs(x - y).max()) for x, y in zip(lt, ls)); dv = float(np.abs(vt - vs).max())
    print(f"widened {t.hidden_sizes} -> {hs}: params {t.get_flat().size} -> {s.get_flat().size}; "
          f"max |logit diff| {dl:.2e}, max |value diff| {dv:.2e} on {len(X)} inputs", flush=True)
    assert dl < 1e-9 and dv < 1e-9
    payload = json.loads(Path(a.teacher).with_suffix(".json").read_text(encoding="utf-8"))
    cfg = PPOConfig(**{k: v for k, v in payload["config"].items() if k in PPOConfig.__dataclass_fields__})
    cfg.hidden_sizes = hs
    meta = dict(payload.get("meta", {}))
    meta["widened_from"] = str(a.teacher)
    meta["widen"] = {"new_scale": a.new_scale, "seed": a.seed, "max_logit_diff": dl, "max_value_diff": dv}
    dst = out / f"widened_{'x'.join(map(str, hs))}.npz"
    save_checkpoint(dst, s, Adam(s.params, lr=1e-4), norm, cfg, meta)
    print("wrote", dst)


def deepen(a):
    """Add one hidden layer, near-transparent: W = eps*I, heads scaled by 1/eps.

    tanh(eps*h)/eps = h - eps^2 h^3/3 + ..., so the deeper net reproduces the
    parent closely; the check reports the logit and greedy-action differences.
    """
    from training.ppo import Adam, FactorisedCategoricalPolicy, PPOConfig, load_checkpoint, save_checkpoint

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t, _o, norm, _m = load_checkpoint(Path(a.teacher), np.random.default_rng(0))
    last = t.hidden_sizes[-1]
    hs = tuple(t.hidden_sizes) + (last,)
    n_old = len(t.hidden_sizes)
    data = sorted((Path(a.data) / "data").glob("shard_*.npz"))[:40]
    xn = norm.normalise(np.concatenate([np.load(f)["x"] for f in data]).astype(np.float64))
    lt, vt = t.forward(xn)
    best = None
    for eps in [float(e) for e in a.eps.split(",")]:
        s = FactorisedCategoricalPolicy(t.obs_dim, t.action_dims, hs, np.random.default_rng(a.seed))
        for i in range(n_old):
            s.params[f"W{i}"] = t.params[f"W{i}"].copy(); s.params[f"b{i}"] = t.params[f"b{i}"].copy()
        s.params[f"W{n_old}"] = np.eye(last) * eps
        s.params[f"b{n_old}"] = np.zeros(last)
        s.params["Wp"] = t.params["Wp"] / eps; s.params["bp"] = t.params["bp"].copy()
        s.params["Wv"] = t.params["Wv"] / eps; s.params["bv"] = t.params["bv"].copy()
        ls, vs = s.forward(xn)
        kl = 0.0; agree = []
        for x, y in zip(lt, ls):
            px = x - x.max(1, keepdims=True); px = px - np.log(np.exp(px).sum(1, keepdims=True))
            py = y - y.max(1, keepdims=True); py = py - np.log(np.exp(py).sum(1, keepdims=True))
            kl += float((np.exp(px) * (px - py)).sum(1).mean())
            agree.append(float((x.argmax(1) == y.argmax(1)).mean()))
        dv = float(np.abs(vt - vs).max())
        print(f"eps {eps}: KL sum {kl:.5f}, greedy agreement {[round(z, 4) for z in agree]}, "
              f"max |logit diff| {max(float(np.abs(x - y).max()) for x, y in zip(lt, ls)):.4f}, "
              f"max |value diff| {dv:.4f}", flush=True)
        if kl <= a.max_kl and min(agree) >= a.min_agree:
            best = (eps, s, kl, agree, dv)
    assert best is not None, "no eps met the limits"
    eps, s, kl, agree, dv = best
    payload = json.loads(Path(a.teacher).with_suffix(".json").read_text(encoding="utf-8"))
    cfg = PPOConfig(**{k: v for k, v in payload["config"].items() if k in PPOConfig.__dataclass_fields__})
    cfg.hidden_sizes = hs
    meta = dict(payload.get("meta", {}))
    meta["deepened_from"] = str(a.teacher)
    meta["deepen"] = {"eps": eps, "kl_sum": kl, "greedy_agreement": agree, "max_value_diff": dv,
                      "samples": int(len(xn))}
    dst = out / f"deepened_{'x'.join(map(str, hs))}.npz"
    save_checkpoint(dst, s, Adam(s.params, lr=1e-4), norm, cfg, meta)
    print(f"chose eps {eps}; wrote {dst}")


def deepen_refit(a):
    """Add one hidden layer W = s*I (no 1/s head amplification); refit the heads
    (logits and value) by ridge least squares on the collected inputs so the deeper
    net reproduces the parent closely. Weights stay at normal scale (stable Adam)."""
    from training.ppo import Adam, FactorisedCategoricalPolicy, PPOConfig, load_checkpoint, save_checkpoint

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t, _o, norm, _m = load_checkpoint(Path(a.teacher), np.random.default_rng(0))
    last = t.hidden_sizes[-1]; n_old = len(t.hidden_sizes)
    hs = tuple(t.hidden_sizes) + (last,)
    fs = sorted((Path(a.data) / "data").glob("shard_*.npz"))
    xn = norm.normalise(np.concatenate([np.load(f)["x"] for f in fs[::2]]).astype(np.float64))
    h = xn
    for i in range(n_old):
        h = np.tanh(h @ t.params[f"W{i}"] + t.params[f"b{i}"])
    Y = np.hstack([h @ t.params["Wp"] + t.params["bp"], h @ t.params["Wv"] + t.params["bv"]])
    f = np.tanh(a.refit_scale * h)
    F = np.hstack([f, np.ones((len(f), 1))])
    W = np.linalg.solve(F.T @ F + 1e-3 * np.eye(F.shape[1]), F.T @ Y)
    s = FactorisedCategoricalPolicy(t.obs_dim, t.action_dims, hs, np.random.default_rng(a.seed))
    for i in range(n_old):
        s.params[f"W{i}"] = t.params[f"W{i}"].copy(); s.params[f"b{i}"] = t.params[f"b{i}"].copy()
    s.params[f"W{n_old}"] = np.eye(last) * a.refit_scale; s.params[f"b{n_old}"] = np.zeros(last)
    nl = t.params["Wp"].shape[1]
    s.params["Wp"] = W[:-1, :nl].copy(); s.params["bp"] = W[-1, :nl].copy()
    s.params["Wv"] = W[:-1, nl:].copy(); s.params["bv"] = W[-1, nl:].copy()
    xv = norm.normalise(np.concatenate([np.load(f)["x"] for f in fs[1::7]]).astype(np.float64))
    lt, vt = t.forward(xv); ls, vs = s.forward(xv)
    kl = 0.0; agree = []
    for x, y in zip(lt, ls):
        px = x - x.max(1, keepdims=True); px = px - np.log(np.exp(px).sum(1, keepdims=True))
        py = y - y.max(1, keepdims=True); py = py - np.log(np.exp(py).sum(1, keepdims=True))
        kl += float((np.exp(px) * (px - py)).sum(1).mean()); agree.append(float((x.argmax(1) == y.argmax(1)).mean()))
    dv = float(np.abs(vt - vs).mean())
    print(f"refit scale {a.refit_scale}: held-out KL sum {kl:.5f}, greedy agreement {[round(z, 4) for z in agree]}, "
          f"mean |value diff| {dv:.4f}, max |Wp| {np.abs(s.params['Wp']).max():.2f} (parent {np.abs(t.params['Wp']).max():.2f})")
    payload = json.loads(Path(a.teacher).with_suffix(".json").read_text(encoding="utf-8"))
    cfg = PPOConfig(**{k: v for k, v in payload["config"].items() if k in PPOConfig.__dataclass_fields__})
    cfg.hidden_sizes = hs
    meta = dict(payload.get("meta", {})); meta["deepened_from"] = str(a.teacher)
    meta["deepen_refit"] = {"scale": a.refit_scale, "kl_sum": kl, "greedy_agreement": agree, "mean_value_diff": dv}
    dst = out / f"deepened_refit_{'x'.join(map(str, hs))}.npz"
    save_checkpoint(dst, s, Adam(s.params, lr=1e-4), norm, cfg, meta)
    print("wrote", dst)


def split_critic(a):
    """V10 (2026-12-16): give the policy a separate critic that starts as an
    exact copy of the shared trunk (C_i = W_i, c_i = b_i; Wv/bv unchanged), so
    logits and value are identical at the start. Adam moments of the new
    critic weights start at zero."""
    from training.ppo import Adam, FactorisedCategoricalPolicy, PPOConfig, load_checkpoint, save_checkpoint

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t, topt, norm, _m = load_checkpoint(Path(a.teacher), np.random.default_rng(0))
    assert not getattr(t, "critic_hidden_sizes", ())
    hs = tuple(t.hidden_sizes)
    s = FactorisedCategoricalPolicy(t.obs_dim, t.action_dims, hs, np.random.default_rng(0), critic_hidden_sizes=hs)
    for k in t.params:
        s.params[k] = t.params[k].copy()
    for i in range(len(hs)):
        s.params[f"C{i}"] = t.params[f"W{i}"].copy(); s.params[f"c{i}"] = t.params[f"b{i}"].copy()
    opt = Adam(s.params, lr=1e-4)
    for k in t.params:                       # keep the actor's Adam moments and step count
        opt.m[k] = topt.m[k].copy(); opt.v[k] = topt.v[k].copy()
    opt.t = topt.t
    fs = sorted((Path(a.data) / "data").glob("shard_*.npz"))[:20]
    xn = norm.normalise(np.concatenate([np.load(f)["x"] for f in fs]).astype(np.float64))
    lt, vt = t.forward(xn); ls, vs = s.forward(xn)
    dl = max(float(np.abs(x - y).max()) for x, y in zip(lt, ls)); dv = float(np.abs(vt - vs).max())
    print(f"split critic {hs}: params {t.get_flat().size} -> {s.get_flat().size}; max |logit diff| {dl:.2e}, "
          f"max |value diff| {dv:.2e} on {len(xn)} inputs", flush=True)
    assert dl == 0.0 and dv < 1e-9
    payload = json.loads(Path(a.teacher).with_suffix(".json").read_text(encoding="utf-8"))
    cfg = PPOConfig(**{k: v for k, v in payload["config"].items() if k in PPOConfig.__dataclass_fields__})
    meta = dict(payload.get("meta", {})); meta["critic_split_from"] = str(a.teacher)
    dst = out / f"critic_split_{'x'.join(map(str, hs))}.npz"
    save_checkpoint(dst, s, opt, norm, cfg, meta)
    print("wrote", dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("collect", "train", "write", "widen", "deepen", "deepen_refit", "split_critic"))
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--match-frac", type=float, default=0.5)
    ap.add_argument("--ckpt-opponents", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=91)
    ap.add_argument("--hidden", default="1024,1024,512")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--new-scale", type=float, default=0.5)
    ap.add_argument("--eps", default="0.05,0.1,0.15,0.2,0.25")
    ap.add_argument("--max-kl", type=float, default=0.002)
    ap.add_argument("--min-agree", type=float, default=0.995)
    ap.add_argument("--data", default="distill/v10")
    ap.add_argument("--refit-scale", type=float, default=0.5)
    a = ap.parse_args()
    {"collect": collect, "train": train, "write": write, "widen": widen, "deepen": deepen, "deepen_refit": deepen_refit, "split_critic": split_critic}[a.step](a)


if __name__ == "__main__":
    main()
