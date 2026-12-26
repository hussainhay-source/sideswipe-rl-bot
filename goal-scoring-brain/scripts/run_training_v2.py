"""GSB Training V1 - PPO on the Action V2 match environment.

Usage
-----
::

    python scripts/run_training_v2.py --iterations 400 --seed 7

What it does
------------
* Builds a pool of Action V2 match environments that vary the **arena**
  (``--arenas``; default ``scfield``, the S.C. Field elevated goal - see
  envs/scfield_arena.py; ``basic,longfield`` reproduces the previous pool),
  the **team** (blue / orange) and the **opponent**.
* The opponent pool follows a curriculum that starts easy and ends with strong
  heuristic opponents *and* self-play against the agent's own latest
  checkpoint, so the agent never faces a single weak opponent.
* Trains with PPO (pure NumPy, see :mod:`training.ppo`) on a factorised
  categorical policy over ``MultiDiscrete([3,2,2,9,3,3])``.
* Writes checkpoints, a JSONL training log and periodic evaluation results.
  Only digital records are written - no images, no video, no frames.

Everything is seeded from one master seed, and the seed list is stored in the
checkpoint so a run can be resumed exactly.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from actions.v3 import N_VEC  # noqa: E402
from envs.screen_env import ScreenEnv  # noqa: E402
from observations.v3 import OBS_V3_DIM  # noqa: E402
from training.opponents import PolicyOpponent  # noqa: E402
from training.ppo import (  # noqa: E402
    Adam,
    FactorisedCategoricalPolicy,
    PPOConfig,
    RunningNormaliser,
    TrainingStats,
    load_checkpoint,
    save_checkpoint,
)
from training.vec_env import VecEnv  # noqa: E402

ARTIFACT_DIR = ROOT / "training_artifacts_v2"
CHECKPOINT_DIR = ARTIFACT_DIR / "checkpoints"
LOG_PATH = ARTIFACT_DIR / "training_log.jsonl"
EVAL_PATH = ARTIFACT_DIR / "training_evaluations.jsonl"
CONFIG_PATH = ARTIFACT_DIR / "training_config.json"

# S.C. Field is the primary training arena (the field the real game uses).
# The Basic / LongField profiles are unchanged and still selectable.
DEFAULT_ARENAS: tuple[str, ...] = ("scfield",)
KNOWN_ARENAS = ("scfield", "basic", "longfield")


def parse_arenas(text: str) -> tuple[str, ...]:
    arenas = tuple(a.strip().lower() for a in str(text).split(",") if a.strip())
    unknown = [a for a in arenas if a not in KNOWN_ARENAS]
    if not arenas or unknown:
        raise ValueError(f"--arenas must list some of {KNOWN_ARENAS}; got {text!r}")
    return arenas

# The curriculum: (fraction of training done, list of opponent kinds).
# It starts with real (if weak) opponents so the agent never learns to beat a
# passive car, and it ends with the strong opponents plus self-play.
CURRICULUM: list[tuple[float, tuple[str, ...]]] = (
    (0.00, ("scripted", "chaser_weak", "chaser")),
    (0.30, ("chaser_weak", "chaser", "keeper")),
    (0.60, ("chaser", "chaser_strong", "keeper")),
    (0.85, ("chaser_strong", "keeper", "self")),
)


class _SelfPlayFactory:
    """Builds the self-play opponent lazily so the pool can change."""

    def __init__(self, team: str, seed: int):
        self.team = team
        self.seed = seed

    def __call__(self, policy, normaliser) -> PolicyOpponent:
        rng = np.random.default_rng(self.seed)
        return PolicyOpponent(policy, normaliser, self.team, rng)


def opponent_pool_for(fraction: float) -> tuple[str, ...]:
    pool = CURRICULUM[0][1]
    for threshold, kinds in CURRICULUM:
        if fraction >= threshold:
            pool = kinds
    return pool


def build_env_fns(
    n_envs: int,
    pool: tuple[str, ...],
    seed: int,
    episode_seconds: float,
    max_goals: int,
    self_policy: FactorisedCategoricalPolicy | None,
    self_normaliser: RunningNormaliser | None,
    arenas: tuple[str, ...] = DEFAULT_ARENAS,
) -> list[Callable[[], Any]]:
    teams = ("blue", "orange")
    fns: list[Callable[[], Any]] = []
    for i in range(n_envs):
        arena = arenas[i % len(arenas)]
        team = teams[(i // len(arenas)) % len(teams)]
        kind = pool[i % len(pool)]

        def make(arena=arena, team=team, kind=kind, env_seed=seed * 31 + i):
            env = ScreenEnv(
                arena=arena,
                team=team,
                opponent="none" if kind == "none" else kind,
                episode_seconds=episode_seconds,
                max_goals=max_goals,
            )
            if kind == "self":
                if self_policy is None or self_normaliser is None:
                    env.opponent_kind = "chaser"
                    env._opponent_bot_v2 = None
                    from training.opponents import make_opponent

                    env._opponent_bot_v2 = make_opponent(
                        "chaser", env.opponent_team, env.attack_dir
                    )
                else:
                    rng = np.random.default_rng(env_seed)
                    env._opponent_policy_v2 = PolicyOpponent(
                        self_policy, self_normaliser, env.opponent_team, rng
                    )
                    env.opponent_kind = "self"
            return env
        fns.append(make)
    return fns


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_values: np.ndarray,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """GAE over a (T, N) rollout."""
    T, N = rewards.shape
    advantages = np.zeros((T, N), dtype=np.float64)
    last_gae = np.zeros(N, dtype=np.float64)
    for t in reversed(range(T)):
        if t == T - 1:
            next_non_terminal = 1.0 - dones[t]
            next_values = last_values
        else:
            next_non_terminal = 1.0 - dones[t]
            next_values = values[t + 1]
        delta = rewards[t] + gamma * next_values * next_non_terminal - values[t]
        last_gae = delta + gamma * lam * next_non_terminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


def evaluate_policy(
    policy: FactorisedCategoricalPolicy,
    normaliser: RunningNormaliser,
    opponents: tuple[str, ...],
    seed: int,
    matches_per_opponent: int,
    episode_seconds: float,
    greedy: bool = True,
    arenas: tuple[str, ...] = DEFAULT_ARENAS,
) -> dict[str, Any]:
    """A quick, greedy evaluation used to pick the best checkpoint."""
    rng = np.random.default_rng(seed + 99991)
    wins = losses = draws = goals_for = goals_against = 0
    own_goals = 0
    shots = 0
    shot_success = 0
    episode_returns: list[float] = []
    lengths: list[float] = []
    for kind in opponents:
        for m in range(matches_per_opponent):
            arena = arenas[m % len(arenas)]
            team = "blue" if (m // 2) % 2 == 0 else "orange"
            env = ScreenEnv(
                arena=arena,
                team=team,
                opponent="none" if kind == "none" else kind,
                episode_seconds=episode_seconds,
                max_goals=2,
            )
            obs, _ = env.reset(seed=seed + m)
            done = False
            total = 0.0
            steps = 0
            while not done:
                batch = normaliser.normalise(obs[None, :])
                actions, _l, _e, _v = policy.act(batch, rng, greedy=greedy)
                obs, reward, terminated, truncated, info = env.step(actions[0])
                total += float(reward)
                steps += 1
                done = bool(terminated or truncated)
                for ev in info.get("shot_events", []):
                    if ev.get("executed"):
                        shots += 1
                        if ev.get("success"):
                            shot_success += 1
            episode_returns.append(total)
            lengths.append(steps)
            agent = env.agent_team
            gf = env.score[agent]
            ga = env.score[env.opponent_team]
            goals_for += gf
            goals_against += ga
            if env._own_goal:
                own_goals += 1
            if gf > ga:
                wins += 1
            elif gf < ga:
                losses += 1
            else:
                draws += 1
    n = wins + losses + draws
    return {
        "matches": n,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / n if n else 0.0,
        "goals_for": goals_for,
        "goals_against": goals_against,
        "own_goals": own_goals,
        "shots_executed": shots,
        "shot_success_rate": (shot_success / shots) if shots else 0.0,
        "mean_episode_return": float(np.mean(episode_returns)) if episode_returns else 0.0,
        "mean_episode_length": float(np.mean(lengths)) if lengths else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--rollout", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--episode-seconds", type=float, default=30.0)
    parser.add_argument("--max-goals", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--entropy-coef", type=float, default=0.010)
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-matches-per-opponent", type=int, default=3)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--tag", type=str, default="v2")
    parser.add_argument(
        "--arenas",
        type=str,
        default=",".join(DEFAULT_ARENAS),
        help="Comma separated training/evaluation arenas: scfield (default), basic, longfield.",
    )
    parser.add_argument(
        "--curriculum-total",
        type=int,
        default=0,
        help=(
            "The total number of iterations the curriculum was designed for. "
            "It keeps the schedule identical when a run is resumed with a "
            "larger --iterations value.  0 means --iterations."
        ),
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help=(
            "Stop the training cleanly after this many seconds of wall clock "
            "time.  0 means no limit.  The current rollout is always finished "
            "and the final checkpoint is always saved, so the run never ends "
            "in the middle of an update."
        ),
    )
    args = parser.parse_args()
    arenas = parse_arenas(args.arenas)

    out_dir: Path = args.out_dir
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "training_log.jsonl"
    eval_path = out_dir / "training_evaluations.jsonl"
    config_path = out_dir / "training_config.json"

    config = PPOConfig(
        n_envs=args.n_envs,
        rollout_steps=args.rollout,
        learning_rate=args.learning_rate,
        entropy_coef=args.entropy_coef,
        seed=args.seed,
    )

    rng = np.random.default_rng(args.seed)
    policy = FactorisedCategoricalPolicy(OBS_V3_DIM, tuple(N_VEC), config.hidden_sizes, rng)
    optimiser = Adam(policy.params, config.learning_rate)
    normaliser = RunningNormaliser(OBS_V3_DIM)

    start_iteration = 0
    total_steps = 0
    if args.resume is not None and args.resume.is_file():
        policy, optimiser, normaliser, meta = load_checkpoint(args.resume, rng)
        start_iteration = int(meta.get("iteration", 0))
        total_steps = int(meta.get("total_steps", 0))
        print(f"resumed from {args.resume} at iteration {start_iteration}")

    config_path.write_text(
        json.dumps(
            {
                "config": config.as_dict(),
                "args": {k: str(v) for k, v in vars(args).items()},
                "curriculum": [[t, list(k)] for t, k in CURRICULUM],
                "arenas": list(arenas),
                "obs_dim": OBS_V3_DIM,
                "action_nvec": list(N_VEC),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    best_eval = -1.0
    # The quick-eval best is kept separate from ``best_v1.npz``, which is
    # reserved for the model selected by the *independent* evaluation suite
    # (scripts/select_best_checkpoint.py).
    best_path = ckpt_dir / f"best_quickeval_{args.tag}.npz"
    t_start = time.perf_counter()
    stop_reason = "iterations_completed"
    deadline = t_start + args.max_seconds if args.max_seconds > 0 else None

    for iteration in range(start_iteration, args.iterations):
        fraction = iteration / max(1, args.curriculum_total or args.iterations)
        pool = opponent_pool_for(fraction)
        fns = build_env_fns(
            args.n_envs,
            pool,
            args.seed,
            args.episode_seconds,
            args.max_goals,
            policy if "self" in pool else None,
            normaliser if "self" in pool else None,
            arenas=arenas,
        )
        vec = VecEnv(fns, seed=args.seed + iteration)
        obs = vec.reset(seed=args.seed * 1000 + iteration)

        n = vec.n
        T = config.rollout_steps
        obs_buf = np.zeros((T, n, OBS_V3_DIM), dtype=np.float64)
        act_buf = np.zeros((T, n, len(N_VEC)), dtype=np.int64)
        logp_buf = np.zeros((T, n), dtype=np.float64)
        val_buf = np.zeros((T, n), dtype=np.float64)
        rew_buf = np.zeros((T, n), dtype=np.float64)
        done_buf = np.zeros((T, n), dtype=np.float64)
        ep_returns: list[float] = []
        ep_lengths: list[float] = []
        goals = own_goals = shots = rejected = 0
        episodes = 0

        for t in range(T):
            norm_obs = normaliser.normalise(obs)
            actions, logp, _ent, values = policy.act(norm_obs, rng)
            next_obs, rewards, dones, infos = vec.step(actions)
            obs_buf[t] = norm_obs
            act_buf[t] = actions
            logp_buf[t] = logp
            val_buf[t] = values
            rew_buf[t] = rewards
            done_buf[t] = dones.astype(np.float64)
            for info in infos:
                if "episode_return" in info:
                    ep_returns.append(float(info["episode_return"]))
                    ep_lengths.append(float(info["episode_length"]))
                    episodes += 1
                if info.get("goal"):
                    goals += 1
                if info.get("own_goal"):
                    own_goals += 1
                shots += len(info.get("shot_events", []))
                # The rejected-move cost is computed from the *delta* of the
                # counters, so it is the exact number of rejected moves.
                rb = info.get("reward_breakdown", {})
                rejected += int(round(-rb.get("rejected_cost", 0.0) / 0.05))
            obs = next_obs

        last_values = policy.act(
            normaliser.normalise(obs), rng, greedy=True
        )[3]
        advantages, returns = compute_gae(
            rew_buf, val_buf, done_buf, last_values, config.gamma, config.gae_lambda
        )
        flat_obs = obs_buf.reshape(-1, OBS_V3_DIM)
        flat_act = act_buf.reshape(-1, len(N_VEC))
        flat_logp = logp_buf.reshape(-1)
        flat_val = val_buf.reshape(-1)
        flat_adv = advantages.reshape(-1)
        flat_ret = returns.reshape(-1)

        if config.normalise_observations:
            normaliser.update(obs_buf.reshape(-1, OBS_V3_DIM))

        batch = flat_obs.shape[0]
        idx = np.arange(batch)
        policy_losses, value_losses, entropies, kls, clip_fracs = [], [], [], [], []
        lr_now = config.learning_rate + (
            config.final_learning_rate - config.learning_rate
        ) * (iteration / max(1, args.iterations))
        for _epoch in range(config.update_epochs):
            rng.shuffle(idx)
            for start in range(0, batch, config.minibatch_size):
                mb = idx[start : start + config.minibatch_size]
                if mb.size < 8:
                    continue
                grads, metrics = policy.evaluate_actions(
                    flat_obs[mb],
                    flat_act[mb],
                    flat_logp[mb],
                    flat_adv[mb],
                    flat_ret[mb],
                    flat_val[mb],
                    config.clip_ratio,
                    config.value_clip,
                    0.0,
                    config.value_coef,
                )
                # Entropy bonus: a separate gradient that is added to the PPO
                # policy gradient.
                ent_grads = _entropy_gradients(
                    policy, flat_obs[mb], flat_act[mb], config.entropy_coef, mb.size
                )
                for k, g in ent_grads.items():
                    grads[k] = grads[k] + g
                optimiser.step(policy.params, grads, lr_now, config.max_grad_norm)
                policy_losses.append(metrics["policy_loss"])
                value_losses.append(metrics["value_loss"])
                entropies.append(metrics["entropy"])
                kls.append(metrics["approx_kl"])
                clip_fracs.append(metrics["clip_fraction"])
        vec.close()

        y_true = flat_ret
        y_pred = flat_val
        var_y = float(np.var(y_true))
        explained = 1.0 - float(np.var(y_true - y_pred)) / var_y if var_y > 1e-8 else 0.0

        stats = TrainingStats(
            iteration=iteration,
            total_steps=total_steps + batch,
            episodes_finished=episodes,
            mean_reward=float(np.mean(rew_buf)),
            mean_episode_reward=float(np.mean(ep_returns)) if ep_returns else 0.0,
            mean_episode_length=float(np.mean(ep_lengths)) if ep_lengths else 0.0,
            policy_loss=float(np.mean(policy_losses)) if policy_losses else 0.0,
            value_loss=float(np.mean(value_losses)) if value_losses else 0.0,
            entropy=float(np.mean(entropies)) if entropies else 0.0,
            approx_kl=float(np.mean(kls)) if kls else 0.0,
            clip_fraction=float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            explained_variance=explained,
            learning_rate=lr_now,
            goal_rate=goals / max(1, episodes),
            own_goal_rate=own_goals / max(1, episodes),            shot_rate=shots / max(1, batch),
            rejected_rate=rejected / max(1, batch),
            extra={
                "opponent_pool": list(pool),
                "elapsed_s": round(time.perf_counter() - t_start, 1),
                "steps_per_second": round(
                    total_steps / max(1e-6, time.perf_counter() - t_start), 1
                ),
            },
        )
        total_steps += batch
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(stats.as_dict(), ensure_ascii=False) + "\n")

        if (iteration + 1) % args.checkpoint_every == 0 or iteration == args.iterations - 1:
            save_checkpoint(
                ckpt_dir / f"iter_{iteration + 1:05d}_{args.tag}.npz",
                policy,
                optimiser,
                normaliser,
                config,
                {
                    "iteration": iteration + 1,
                    "total_steps": total_steps,
                    "seed": args.seed,
                    "args": {k: str(v) for k, v in vars(args).items()},
                    "opponent_pool": list(pool),
                },
            )

        if deadline is not None and time.perf_counter() >= deadline:
            # Stop cleanly: no new iteration is started, the checkpoint above
            # is already on disk and the run can be resumed from it.
            stop_reason = "time_limit_reached"
            print(
                f"time limit reached at iteration {iteration + 1} "
                f"({args.max_seconds:.0f} s); stopping cleanly"
            )
            break

        if (iteration + 1) % args.eval_every == 0 or iteration == args.iterations - 1:
            result = evaluate_policy(
                policy,
                normaliser,
                ("chaser", "chaser_strong", "keeper"),
                args.seed,
                args.eval_matches_per_opponent,
                args.episode_seconds,
                arenas=arenas,
            )
            result["iteration"] = iteration + 1
            result["total_steps"] = total_steps
            with eval_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            if result["win_rate"] > best_eval:
                best_eval = result["win_rate"]
                save_checkpoint(
                    best_path,
                    policy,
                    optimiser,
                    normaliser,
                    config,
                    {
                        "iteration": iteration + 1,
                        "total_steps": total_steps,
                        "seed": args.seed,
                        "eval": result,
                        "best": True,
                    },
                )
            print(
                f"iter {iteration + 1}/{args.iterations} "
                f"pool={'/'.join(pool)} "
                f"mean_ep_ret={stats.mean_episode_reward:.2f} "
                f"eval_win={result['win_rate']:.2f} "
                f"best={best_eval:.2f} "
                f"steps={total_steps}"
            )
        elif iteration % 10 == 0:
            print(
                f"iter {iteration + 1}/{args.iterations} pool={'/'.join(pool)} "
                f"mean_ep_ret={stats.mean_episode_reward:.2f} "
                f"entropy={stats.entropy:.2f} steps={total_steps}"
            )

    # Always leave a final checkpoint on disk, even when the run was stopped
    # by the time limit.
    final_path = ckpt_dir / f"final_{args.tag}.npz"
    save_checkpoint(
        final_path,
        policy,
        optimiser,
        normaliser,
        config,
        {
            "iteration": iteration + 1,
            "total_steps": total_steps,
            "seed": args.seed,
            "stop_reason": stop_reason,
            "args": {k: str(v) for k, v in vars(args).items()},
            "opponent_pool": list(pool),
        },
    )
    print(
        f"training finished: {total_steps} steps, {iteration + 1 - start_iteration} "
        f"iterations in this run, best quick-eval win rate {best_eval:.3f}, "
        f"stop reason: {stop_reason}"
    )
    print(f"final checkpoint: {final_path}")
    print(f"best checkpoint: {best_path}")
    return 0


def _entropy_gradients(
    policy: FactorisedCategoricalPolicy,
    obs: np.ndarray,
    actions: np.ndarray,
    coef: float,
    batch: int,
) -> dict[str, np.ndarray]:
    """Gradient of the (negative) entropy bonus for a categorical head."""
    logits, _value = policy.forward(obs)
    grads = {k: np.zeros_like(v) for k, v in policy.params.items()}
    d_logits_all = np.zeros((obs.shape[0], int(sum(policy.action_dims))), dtype=np.float64)
    offset = 0
    for k, head in enumerate(logits):
        n = head.shape[1]
        logsm = policy._log_softmax(head)
        probs = np.exp(logsm)
        a = actions[:, k].astype(np.int64)
        onehot = np.zeros_like(probs)
        onehot[np.arange(head.shape[0]), a] = 1.0
        # d(-H)/dlogits = probs * (log p_k + H)
        ent = -np.sum(probs * logsm, axis=1, keepdims=True)
        d_logsm = probs * (logsm + ent) * (coef / batch)
        d_logits_all[:, offset : offset + n] = d_logsm
        offset += n
    h = obs
    activations = [h]
    for i in range(len(policy.hidden_sizes)):
        h = np.tanh(h @ policy.params[f"W{i}"] + policy.params[f"b{i}"])
        activations.append(h)
    feat = activations[-1]
    grads["Wp"] = feat.T @ d_logits_all
    grads["bp"] = d_logits_all.sum(axis=0)
    d_feat = d_logits_all @ policy.params["Wp"].T
    for i in range(len(policy.hidden_sizes) - 1, -1, -1):
        h_cur = activations[i + 1]
        d_pre = d_feat * (1.0 - h_cur**2)
        grads[f"W{i}"] = activations[i].T @ d_pre
        grads[f"b{i}"] = d_pre.sum(axis=0)
        if i > 0:
            d_feat = d_pre @ policy.params[f"W{i}"].T
    return grads


if __name__ == "__main__":
    raise SystemExit(main())
