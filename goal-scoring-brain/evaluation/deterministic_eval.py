"""Deterministic evaluation harness (no learning, no weight updates).

Protocol
--------
* a fixed list of episode seeds ``base_seed + i`` (i < episodes_per_opponent);
  the SAME seeds are used for every opponent, so opponents are compared on the
  same kickoffs;
* the agent's colour alternates with ``i`` - or, with ``paired=True``, every
  seed is played once per colour (the live bot is ORANGE; report orange
  separately with ``by_team`` / ``by_team_opponent``);
* a fresh :class:`envs.screen_env.ScreenEnv` per episode (the screen
  projector's noise RNG is per-env, so a reused env would not be repeatable);
* the policy is greedy (argmax per head) by default; a sampled policy uses an
  RNG seeded from the episode seed, so it is repeatable too;
* the random baseline draws from an RNG seeded from (agent seed, episode seed).

Metrics per episode (agent perspective): outcome, goals for / against,
own goals, goal attribution by the last car-ball contact before the goal
(agent / opponent / both in the same step / none since the kickoff;
``goals_for_last_touch_opponent`` = the opponent put the ball in its own goal), executed / successful shots (shot layer), ball touches (steps with
a new agent car-ball contact), saves (agent touch while the ball was in the
agent's half moving toward the agent's goal at >= 300 cm/s, after which it no
longer moves toward that goal), defence-reward events, fraction of steps the
agent car is in its own half, fraction of steps the ball is in the agent's
half, fraction of steps the ball is at/above the S.C. Field goal floor
(748 cm), max ball height, reward sum, steps.

The JSON output carries the protocol, the agent descriptor (checkpoint path +
sha256), per-opponent and overall summaries, every episode row and a
``digest`` = sha256 of the canonical rows, so two runs can be compared
byte-for-byte.  Timing is reported outside the digest.

Usage::

    python evaluation/deterministic_eval.py --agent <checkpoint.npz|random|untrained> \
        --arena scfield --opponents idle,scripted,chaser,keeper --episodes 30 \
        --output evaluation_artifacts/<new_dir>/result.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.screen_env import ScreenEnv  # noqa: E402

SCHEMA = "gsb.deterministic_eval.v1"
SAVE_MIN_SPEED_CM_S = 300.0
SCFIELD_GOAL_FLOOR_CM = 748.0
DEFAULT_OPPONENTS = ("idle", "scripted", "chaser", "keeper")
# last car to touch the ball before a goal: agent only, opponent only, both in
# the same physics step (e.g. a kickoff 50/50), or nobody since the kickoff
ATTRIBUTION = ("agent", "opponent", "both", "none")


# ----------------------------------------------------------------------
# protocol
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class EvalProtocol:
    arena: str = "scfield"
    opponents: tuple[str, ...] = DEFAULT_OPPONENTS
    episodes_per_opponent: int = 20
    base_seed: int = 1000
    episode_seconds: float = 30.0
    max_goals: int = 2
    greedy: bool = True
    teams: tuple[str, ...] = ("blue", "orange")
    # False: the colour alternates with the seed index (teams[i % len]).
    # True: every seed is played once per colour in ``teams`` (paired seeds),
    # so the colours are compared on identical kickoffs.
    paired: bool = False
    # live conditions (envs/live_conditions.py); all off by default
    action_repeat: int = 1
    obs_delay_max_steps: int = 0
    obs_drop_max: float = 0.0
    heading_mode: str = "velocity"
    velocity_mode: str = "frame"
    stop_frac_max: float = 0.0
    random_start_prob: float = 0.0
    mirror_blue: bool = False
    opponent_decide_every: int = 1
    # GSB-DRILLS.md: the situation mix as ((name, weight), ...); None = before
    start_scenarios: Any = None
    # GSB-GROUND-LINE.md: the live ground line (False = before)
    absolute_ground: bool = False
    # GSB-SKILLS-SCHOOL.md: a skills-school setting (None = before)
    school: Any = None
    # 2026-12-15: the game's extracted rules (mechanics/game_rules.py); False = before.
    # GSB_GAME_RULES=1 in the environment turns it on for every protocol.
    game_rules: bool = False

    def seeds(self) -> list[int]:
        return [self.base_seed + i for i in range(self.episodes_per_opponent)]

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["opponents"] = list(self.opponents)
        d["teams"] = list(self.teams)
        d["seeds"] = self.seeds()
        if d.get("start_scenarios") is None:
            d.pop("start_scenarios", None)   # older protocol records stay identical
        if not d.get("absolute_ground"):
            d.pop("absolute_ground", None)
        if d.get("school") is None:
            d.pop("school", None)
        return d


# ----------------------------------------------------------------------
# agents
# ----------------------------------------------------------------------
class PolicyAgent:
    """An in-memory policy + normaliser (used by the trainer and checkpoints)."""

    def __init__(self, policy: Any, normaliser: Any, label: str = "policy",
                 descriptor: dict[str, Any] | None = None):
        self.policy = policy
        self.normaliser = normaliser
        self.label = label
        self.descriptor = descriptor or {"type": "policy", "label": label}
        self.greedy = True
        self.rng = np.random.default_rng(0)
        from observations.memory import MEMORY_DIM, MemoryFeatures

        self.memory = MemoryFeatures() if int(getattr(policy, "obs_dim", 0)) == MEMORY_DIM else None

    def reset(self, episode_seed: int, greedy: bool) -> None:
        self.greedy = greedy
        self.rng = np.random.default_rng([int(episode_seed), 7919])
        if self.memory is not None:
            self.memory.reset()

    def act(self, obs: np.ndarray, env: Any = None) -> np.ndarray:
        x = self.memory.build(obs) if self.memory is not None else obs
        batch = self.normaliser.normalise(np.asarray(x, dtype=np.float64)[None, :])
        actions, _l, _e, _v = self.policy.act(batch, self.rng, greedy=self.greedy)
        if self.memory is not None:
            self.memory.commit(obs, actions[0])
        return actions[0]


class CheckpointAgent(PolicyAgent):
    def __init__(self, path: Path):
        from training.checkpoints import sha256_file
        from training.ppo import load_checkpoint

        path = Path(path)
        policy, _opt, normaliser, meta = load_checkpoint(path, np.random.default_rng(0))
        super().__init__(policy, normaliser, label=path.stem, descriptor={
            "type": "checkpoint",
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "obs_dim": policy.obs_dim,
            "action_dims": list(policy.action_dims),
            "hidden_sizes": list(policy.hidden_sizes),
        })


class UntrainedAgent(PolicyAgent):
    """A freshly initialised network (identity normaliser)."""

    def __init__(self, seed: int = 0, hidden_sizes: tuple[int, ...] = (256, 256)):
        from actions.v3 import N_VEC
        from observations.v3 import OBS_V3_DIM
        from training.ppo import FactorisedCategoricalPolicy, RunningNormaliser

        policy = FactorisedCategoricalPolicy(OBS_V3_DIM, tuple(N_VEC), hidden_sizes,
                                             np.random.default_rng(seed))
        super().__init__(policy, RunningNormaliser(OBS_V3_DIM), label=f"untrained_s{seed}",
                         descriptor={"type": "untrained", "seed": seed,
                                     "hidden_sizes": list(hidden_sizes)})


class RandomAgent:
    """Uniform random Action V3 ([3, 2, 2, 5]); repeatable per episode."""

    def __init__(self, seed: int = 0):
        from actions.v3 import N_VEC

        self.seed = int(seed)
        self.n_vec = tuple(int(n) for n in N_VEC)
        self.label = f"random_s{seed}"
        self.descriptor = {"type": "random_uniform", "seed": self.seed, "n_vec": list(self.n_vec)}
        self.rng = np.random.default_rng(self.seed)

    def reset(self, episode_seed: int, greedy: bool) -> None:
        self.rng = np.random.default_rng([self.seed, int(episode_seed)])

    def act(self, obs: np.ndarray, env: Any = None) -> np.ndarray:
        return np.asarray([int(self.rng.integers(0, n)) for n in self.n_vec], dtype=np.int64)


def make_agent(spec: str) -> Any:
    spec = str(spec)
    if spec == "random" or spec.startswith("random:"):
        return RandomAgent(int(spec.split(":", 1)[1]) if ":" in spec else 0)
    if spec == "untrained" or spec.startswith("untrained:"):
        return UntrainedAgent(int(spec.split(":", 1)[1]) if ":" in spec else 0)
    return CheckpointAgent(Path(spec))


# ----------------------------------------------------------------------
# opponents
# ----------------------------------------------------------------------
_POLICY_CACHE: dict[str, tuple[Any, Any]] = {}


def build_env(protocol: EvalProtocol, opponent: str, team: str, episode_seed: int) -> ScreenEnv:
    """A fresh env (with the protocol's live conditions)."""
    from envs.live_conditions import wrap

    env = _build_env(protocol, opponent, team, episode_seed)
    env.set_heading_mode(protocol.heading_mode)
    env.set_velocity_mode(protocol.velocity_mode)
    env.set_random_start(protocol.random_start_prob)
    if protocol.start_scenarios:
        env.set_start_scenarios(dict(protocol.start_scenarios))
    if protocol.absolute_ground:
        env.set_absolute_ground(True)
    if protocol.school:
        env.set_school(dict(protocol.school))
    import os as _os
    if protocol.game_rules or _os.environ.get("GSB_GAME_RULES") == "1":
        env.set_game_rules(True)
    env.mirror_blue = bool(protocol.mirror_blue)
    return wrap(env, action_repeat=protocol.action_repeat,
                obs_delay_max_steps=protocol.obs_delay_max_steps, obs_drop_max=protocol.obs_drop_max,
                stop_frac_max=protocol.stop_frac_max)


def _build_env(protocol: EvalProtocol, opponent: str, team: str, episode_seed: int) -> ScreenEnv:
    """A fresh env.  ``opponent`` is a scripted kind or ``ckpt:<path>``."""
    if opponent.startswith("ckpt:"):
        from training.opponents import PolicyOpponent
        from training.ppo import load_checkpoint

        path = opponent[5:]
        if path not in _POLICY_CACHE:
            pol, _o, norm, _m = load_checkpoint(Path(path), np.random.default_rng(0))
            _POLICY_CACHE[path] = (pol, norm)
        pol, norm = _POLICY_CACHE[path]
        env = ScreenEnv(arena=protocol.arena, team=team, opponent="none",
                        episode_seconds=protocol.episode_seconds, max_goals=protocol.max_goals)
        env._opponent_policy_v2 = PolicyOpponent(
            pol, norm, env.opponent_team, np.random.default_rng([int(episode_seed), 104729]), greedy=True,
            decide_every=protocol.opponent_decide_every,
        )
        env.opponent_kind = "policy"
        return env
    return ScreenEnv(arena=protocol.arena, team=team, opponent=opponent,
                     episode_seconds=protocol.episode_seconds, max_goals=protocol.max_goals)


# ----------------------------------------------------------------------
# one episode
# ----------------------------------------------------------------------
def play_episode(agent: Any, protocol: EvalProtocol, opponent: str, team: str, seed: int) -> dict[str, Any]:
    env = build_env(protocol, opponent, team, seed)
    obs, _info = env.reset(seed=seed)
    agent.reset(seed, protocol.greedy)
    agent_team = env.agent_team
    own_goal_x = float(env.arena.goal_centres[agent_team][0])
    own_sign = 1.0 if own_goal_x > 0 else -1.0    # +X for the side whose goal is at +X
    steps = 0
    reward_sum = 0.0
    shots_exec = shots_ok = shots_attempted = 0
    touches = saves = defence_events = own_goals = 0
    goals_for = goals_against = 0
    car_own_half = ball_own_half = ball_high = 0
    max_ball_h = 0.0
    attribution = {f"goals_{side}_last_touch_{who}": 0
                   for side in ("for", "against") for who in ATTRIBUTION}
    last_toucher = "none"
    done = False
    info: dict[str, Any] = {}
    while not done:
        bx_before, _by_before = env.ball_cm()
        vx_before, _vy_before = env.ball_velocity_cm()
        action = agent.act(obs, env)
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        reward_sum += float(reward)
        done = bool(terminated or truncated)

        touch_teams = {c.team for c in env.listener.new_contacts}
        agent_touch = agent_team in touch_teams
        if agent_touch and env.opponent_team in touch_teams:
            last_toucher = "both"
        elif agent_touch:
            last_toucher = "agent"
        elif env.opponent_team in touch_teams:
            last_toucher = "opponent"
        if agent_touch:
            touches += 1
            toward_own_before = vx_before * own_sign
            in_own_half_before = bx_before * own_sign > 0.0
            if (in_own_half_before and toward_own_before >= SAVE_MIN_SPEED_CM_S
                    and not info.get("goal")):
                vx_after, _ = env.ball_velocity_cm()
                if vx_after * own_sign <= 0.0:
                    saves += 1
        for ev in info.get("shot_events", []):
            if str(ev.get("team")) != agent_team:
                continue
            shots_attempted += 1
            if ev.get("executed"):
                shots_exec += 1
                if ev.get("success"):
                    shots_ok += 1
        if info.get("reward_breakdown", {}).get("defence", 0.0) > 0.0:
            defence_events += 1
        if info.get("goal"):
            # Attribution from the contact listener (the env's reward-side
            # ``last_touch`` reads None for the first goal of an episode even
            # after agent-only touches, so it is not used).
            who = last_toucher
            last_toucher = "none"          # the env resets to a kickoff
            if info.get("scorer") == agent_team:
                goals_for += 1
                attribution[f"goals_for_last_touch_{who}"] += 1
            else:
                goals_against += 1
                attribution[f"goals_against_last_touch_{who}"] += 1
            if info.get("own_goal"):
                own_goals += 1
        cx = float(env.agent_car.to_cm()[0])
        bx, by = env.ball_cm()
        if cx * own_sign > 0.0:
            car_own_half += 1
        if bx * own_sign > 0.0:
            ball_own_half += 1
        if by >= SCFIELD_GOAL_FLOOR_CM:
            ball_high += 1
        max_ball_h = max(max_ball_h, float(by))

    gf = int(env.score[agent_team])
    ga = int(env.score[env.opponent_team])
    return {
        "opponent": opponent,
        "team": team,
        "seed": int(seed),
        "outcome": "win" if gf > ga else ("loss" if gf < ga else "draw"),
        "goals_for": gf,
        "goals_against": ga,
        "goal_events_for": goals_for,
        "goal_events_against": goals_against,
        "own_goals": own_goals,
        **attribution,
        "steps": steps,
        "terminated_reason": info.get("terminated_reason"),
        "reward_sum": round(reward_sum, 6),
        "shots_attempted": shots_attempted,
        "shots_executed": shots_exec,
        "shots_successful": shots_ok,
        "touches": touches,
        "saves": saves,
        "defence_reward_events": defence_events,
        "time_own_half_frac": round(car_own_half / max(1, steps), 6),
        "ball_own_half_frac": round(ball_own_half / max(1, steps), 6),
        "ball_above_goal_floor_frac": round(ball_high / max(1, steps), 6),
        "max_ball_height_cm": round(max_ball_h, 3),
    }


# ----------------------------------------------------------------------
# summaries
# ----------------------------------------------------------------------
_SUM_KEYS = ("goals_for", "goals_against", "own_goals", "shots_attempted", "shots_executed",
             "shots_successful", "touches", "saves", "defence_reward_events", "steps",
             *(f"goals_{side}_last_touch_{who}" for side in ("for", "against")
               for who in ("agent", "opponent", "both", "none")))
_MEAN_KEYS = ("time_own_half_frac", "ball_own_half_frac", "ball_above_goal_floor_frac",
              "max_ball_height_cm", "reward_sum", "steps")


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"episodes": 0}
    w = sum(r["outcome"] == "win" for r in rows)
    d = sum(r["outcome"] == "draw" for r in rows)
    l = sum(r["outcome"] == "loss" for r in rows)
    out: dict[str, Any] = {
        "episodes": n, "wins": w, "draws": d, "losses": l,
        "win_rate": round(w / n, 6), "draw_rate": round(d / n, 6), "loss_rate": round(l / n, 6),
        "score_rate": round((w + 0.5 * d) / n, 6),
    }
    for k in _SUM_KEYS:
        out[k] = int(sum(r[k] for r in rows))
    for k in _MEAN_KEYS:
        out[f"mean_{k}"] = round(float(np.mean([r[k] for r in rows])), 6)
    out["goal_diff_per_episode"] = round((out["goals_for"] - out["goals_against"]) / n, 6)
    out["episodes_with_goal_for"] = int(sum(r["goals_for"] > 0 for r in rows))
    # 95 % Wilson interval of the win rate (honest uncertainty for small n)
    z = 1.96
    p = w / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    out["win_rate_ci95"] = [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]
    return out


def by_opponent_for_team(result: dict[str, Any], team: str) -> dict[str, Any]:
    """Per-opponent summaries restricted to one colour (e.g. the live orange)."""
    if "by_team_opponent" in result and team in result["by_team_opponent"]:
        return {o: s for o, s in result["by_team_opponent"][team].items() if s.get("episodes")}
    rows = [r for r in result["rows"] if r["team"] == team]
    return {o: summarise([r for r in rows if r["opponent"] == o])
            for o in sorted({r["opponent"] for r in rows})}


def rows_digest(rows: list[dict[str, Any]]) -> str:
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def eval_jobs(protocol: EvalProtocol) -> list[tuple[str, str, int]]:
    """Every (opponent, team, seed) episode of the protocol, in report order."""
    jobs = []
    for opponent in protocol.opponents:
        for i, seed in enumerate(protocol.seeds()):
            teams = protocol.teams if protocol.paired else (protocol.teams[i % len(protocol.teams)],)
            for team in teams:
                jobs.append((opponent, team, seed))
    return jobs


def evaluate(agent: Any, protocol: EvalProtocol, progress: Any = None,
             runner: Any = None) -> dict[str, Any]:
    """``runner(agent, protocol, jobs) -> rows`` plays the episodes elsewhere
    (training/parallel_slots.py); every episode is independent and seeded, so
    the rows are identical to the serial ones."""
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    jobs = eval_jobs(protocol)
    if runner is not None:
        rows = list(runner(agent, protocol, jobs))
        if progress is not None:
            for r in rows:
                progress(r)
    else:
        for opponent, team, seed in jobs:
            rows.append(play_episode(agent, protocol, opponent, team, seed))
            if progress is not None:
                progress(rows[-1])
    by_opponent = {o: summarise([r for r in rows if r["opponent"] == o]) for o in protocol.opponents}
    by_team = {t: summarise([r for r in rows if r["team"] == t]) for t in protocol.teams}
    by_team_opponent = {
        t: {o: summarise([r for r in rows if r["team"] == t and r["opponent"] == o])
            for o in protocol.opponents}
        for t in protocol.teams
    }
    total_steps = sum(r["steps"] for r in rows)
    elapsed = time.perf_counter() - t0
    return {
        "schema": SCHEMA,
        "protocol": protocol.as_dict(),
        "agent": dict(getattr(agent, "descriptor", {"type": "unknown"})),
        "overall": summarise(rows),
        "by_opponent": by_opponent,
        "by_team": by_team,
        "by_team_opponent": by_team_opponent,
        "rows": rows,
        "digest": rows_digest(rows),
        "timing": {"elapsed_s": round(elapsed, 3), "env_steps": total_steps,
                   "steps_per_second": round(total_steps / max(elapsed, 1e-9), 1)},
    }


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def _refuse_protected_output(path: Path) -> None:
    from training.checkpoints import assert_safe_run_dir

    assert_safe_run_dir(path.parent)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", required=True, help="checkpoint path, 'random[:seed]' or 'untrained[:seed]'")
    parser.add_argument("--arena", default="scfield", choices=("scfield", "basic", "longfield"))
    parser.add_argument("--opponents", default=",".join(DEFAULT_OPPONENTS))
    parser.add_argument("--episodes", type=int, default=20, help="episodes per opponent")
    parser.add_argument("--base-seed", type=int, default=1000)
    parser.add_argument("--episode-seconds", type=float, default=30.0)
    parser.add_argument("--max-goals", type=int, default=2)
    parser.add_argument("--sampled", action="store_true", help="sample actions instead of greedy")
    parser.add_argument("--colours", default="blue,orange",
                        help="agent colours; 'orange' alone = the live colour only")
    parser.add_argument("--paired", action="store_true",
                        help="play every seed once per colour (same kickoffs for both colours)")
    parser.add_argument("--action-repeat", type=int, default=1)
    parser.add_argument("--obs-delay-max-steps", type=int, default=0)
    parser.add_argument("--obs-drop-max", type=float, default=0.0)
    parser.add_argument("--heading-mode", default="velocity", choices=("velocity", "window"))
    parser.add_argument("--velocity-mode", default="frame", choices=("frame", "window"))
    parser.add_argument("--stop-frac-max", type=float, default=0.0)
    parser.add_argument("--random-start-prob", type=float, default=0.0)
    parser.add_argument("--mirror-blue", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    out = Path(args.output)
    if out.exists():
        print(f"refusing to overwrite {out}")
        return 2
    _refuse_protected_output(out)
    protocol = EvalProtocol(
        arena=args.arena,
        opponents=tuple(o.strip() for o in args.opponents.split(",") if o.strip()),
        episodes_per_opponent=args.episodes,
        base_seed=args.base_seed,
        episode_seconds=args.episode_seconds,
        max_goals=args.max_goals,
        greedy=not args.sampled,
        teams=tuple(c.strip() for c in args.colours.split(",") if c.strip()),
        paired=args.paired,
        action_repeat=args.action_repeat, obs_delay_max_steps=args.obs_delay_max_steps,
        obs_drop_max=args.obs_drop_max, heading_mode=args.heading_mode,
        velocity_mode=args.velocity_mode, stop_frac_max=args.stop_frac_max,
        random_start_prob=args.random_start_prob, mirror_blue=args.mirror_blue,
    )
    agent = make_agent(args.agent)
    result = evaluate(agent, protocol)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    tmp.rename(out)
    print(f"agent={result['agent'].get('type')} {result['agent'].get('path', result['agent'].get('seed'))}")
    for opp, s in result["by_opponent"].items():
        print(f"  {opp:14s} W/D/L={s['wins']}/{s['draws']}/{s['losses']} "
              f"GF:GA={s['goals_for']}:{s['goals_against']} "
              f"GF_by_agent_touch={s['goals_for_last_touch_agent']} "
              f"GF_by_opp_touch={s['goals_for_last_touch_opponent']} "
              f"GF_by_both={s['goals_for_last_touch_both']} shots={s['shots_executed']} "
              f"touches={s['touches']} saves={s['saves']} own_half={s['mean_time_own_half_frac']:.2f}")
    for team, per in result["by_team_opponent"].items():
        tot = result["by_team"][team]
        if tot.get("episodes"):
            print(f"  [{team}] W/D/L={tot['wins']}/{tot['draws']}/{tot['losses']} "
                  f"GF:GA={tot['goals_for']}:{tot['goals_against']} "
                  f"GF_by_agent_touch={tot['goals_for_last_touch_agent']}")
    print(f"digest={result['digest']} elapsed={result['timing']['elapsed_s']}s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
