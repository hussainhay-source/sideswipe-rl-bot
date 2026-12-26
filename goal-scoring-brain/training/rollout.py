"""Persistent episodes across PPO iterations, with exact (replay-based) resume.

Why
---
The legacy trainer rebuilt and reset every environment at the start of every
iteration, so no episode lasted longer than ``rollout_steps`` (256 steps =
8.5 s) and the 30 s episode / time features were never seen
(GSB-RESEARCH-RECOMMENDATIONS C1).  Here every environment *slot* runs its
episode to the natural end (``episode_seconds`` or ``max_goals``), across as
many iterations as it takes.  When an episode ends, the slot immediately
starts the next one with a newly sampled opponent and colour.

Each episode gets a FRESH :class:`~envs.screen_env.ScreenEnv` (0.8 ms to
build).  Everything random inside an episode is seeded from the episode's own
seed:

* ``env.reset(seed)`` - kickoff layout and jitter (also after goals);
* ``env.projector.rng`` - the synthetic-screen noise;
* the policy opponent's sampling RNG.

Resume guarantee (tested)
-------------------------
A checkpoint taken at any iteration boundary - including in the middle of
episodes - resumes **bit-identically**: training continues exactly as if it
had never stopped (same parameters, optimiser state, RNG streams, league,
metrics).  The Box2D world cannot be serialised, so the resume state stores,
per slot, the episode seed, colour, opponent and the agent actions taken so
far; on resume the episode is **replayed** from its seed with those actions.
The replay must reproduce the stored observation digest and episode return,
otherwise resuming fails loudly (:class:`ReplayMismatch`).  Replay costs at
most one episode of simulation per slot (< 1 s each).

The trainer's own RNG is not used inside the environments, so replaying does
not consume it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from envs.screen_env import ScreenEnv
from training.opponents import PolicyOpponent


class ReplayMismatch(RuntimeError):
    """A replayed episode did not reproduce the checkpointed state."""


def derive_seed(*parts: int) -> int:
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(1)[0] % (2**31 - 1))


def obs_digest(obs: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(obs, dtype=np.float64).tobytes()).hexdigest()


# ----------------------------------------------------------------------
# PPO helpers (P0)
# ----------------------------------------------------------------------
def normalise_advantages(adv: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """(A - mean) / (std + eps).  A batch of one is returned centred only."""
    adv = np.asarray(adv, dtype=np.float64)
    if adv.size < 2:
        return adv - adv.mean()
    return (adv - adv.mean()) / (adv.std() + eps)


class ReturnScaler:
    """Reward scaling by the running std of the discounted return.

    This is the reward half of ``VecNormalize`` (and what the PPO
    "37 details" call reward scaling): every slot keeps a running discounted
    return ``R = gamma * R + r`` (reset at episode end); a running variance of
    those ``R`` values is tracked, and the rewards given to GAE/the critic are
    ``r / max(sqrt(var), min_std)`` clipped to ``[-clip, clip]``.  The policy
    optimum is unchanged by a positive rescaling; the value targets have unit
    return std instead of being dominated by the +-12 goal reward.

    ``clip`` is only a safety net (default 50): VecNormalize's usual 10 would
    cap every goal whenever the return std is below 1.2 - common on S.C. Field,
    where goals are rare - and would merge "conceded" (-12) with "conceded +
    own goal" (-18).  ``min_std`` (default 0.1) bounds the scaling before the
    statistics have seen a goal.
    """

    def __init__(self, n: int, gamma: float, clip: float = 50.0, eps: float = 1e-8,
                 min_std: float = 0.1):
        self.gamma = float(gamma)
        self.clip = float(clip)
        self.eps = float(eps)
        self.min_std = float(min_std)
        self.returns = np.zeros(n, dtype=np.float64)
        self.mean = 0.0
        self.var = 1.0
        self.count = 1e-4

    def _update(self, x: np.ndarray) -> None:
        bm, bv, bc = float(x.mean()), float(x.var()), x.size
        delta = bm - self.mean
        tot = self.count + bc
        self.mean += delta * bc / tot
        self.var = (self.var * self.count + bv * bc + delta * delta * self.count * bc / tot) / tot
        self.count = tot

    def scale(self, rewards: np.ndarray, dones: np.ndarray) -> np.ndarray:
        rewards = np.asarray(rewards, dtype=np.float64)
        self.returns = self.returns * self.gamma + rewards
        self._update(self.returns)
        out = np.clip(rewards / self.std(), -self.clip, self.clip)
        self.returns = np.where(np.asarray(dones, dtype=bool), 0.0, self.returns)
        return out

    def std(self) -> float:
        return max(float(np.sqrt(self.var + self.eps)), self.min_std)

    def state_dict(self) -> dict[str, Any]:
        return {"gamma": self.gamma, "clip": self.clip, "eps": self.eps, "min_std": self.min_std,
                "returns": self.returns.tolist(), "mean": self.mean, "var": self.var,
                "count": self.count}

    @classmethod
    def from_state_dict(cls, s: dict[str, Any]) -> "ReturnScaler":
        obj = cls(len(s["returns"]), s["gamma"], s["clip"], s["eps"], s["min_std"])
        obj.returns = np.asarray(s["returns"], dtype=np.float64)
        obj.mean, obj.var, obj.count = float(s["mean"]), float(s["var"]), float(s["count"])
        return obj


# ----------------------------------------------------------------------
# episode slots
# ----------------------------------------------------------------------
@dataclass
class EpisodeSlot:
    index: int
    episode: int = -1                  # episode counter of this slot
    seed: int = 0
    team: str = "orange"
    opponent: str = ""                 # league entry id
    actions: list[list[int]] = field(default_factory=list)
    steps: int = 0
    ep_return: float = 0.0
    env: Any = None
    obs: np.ndarray | None = None
    #: per-episode values the env spec needs again on a replay (the skills
    #: school's drill levels, GSB-SKILLS-SCHOOL.md); saved only when set
    extra: dict = field(default_factory=dict)

    def state_dict(self) -> dict[str, Any]:
        out = {
            "index": self.index, "episode": self.episode, "seed": self.seed, "team": self.team,
            "opponent": self.opponent, "actions": self.actions, "steps": self.steps,
            "ep_return": self.ep_return,
            "obs_sha256": obs_digest(self.obs) if self.obs is not None else None,
        }
        if self.extra:
            out["extra"] = dict(self.extra)
        return out


class SlotManager:
    """Runs ``n`` persistent episode slots.

    ``env_factory(slot, entry_id, team)`` builds the environment (the trainer
    supplies it: arena, reward and opponent wiring).  ``choose(slot_index,
    episode_index)`` returns ``(entry_id, team, seed)`` for a new episode
    (league sampling + colour sampling happen there, in slot order).
    """

    def __init__(self, n: int, env_factory: Callable[..., Any],
                 choose: Callable[[int, int], tuple[str, str, int]]):
        self.slots = [EpisodeSlot(i) for i in range(n)]
        self.env_factory = env_factory
        self.choose = choose

    # ------------------------------------------------------------------
    def _start(self, slot: EpisodeSlot) -> None:
        slot.episode += 1
        entry_id, team, seed = self.choose(slot.index, slot.episode)
        slot.opponent, slot.team, slot.seed = entry_id, team, int(seed)
        slot.actions, slot.steps, slot.ep_return = [], 0, 0.0
        slot.extra = {}
        slot.env = self.env_factory(slot, entry_id, team)
        obs, _info = slot.env.reset(seed=slot.seed)
        slot.obs = np.asarray(obs, dtype=np.float32)

    def ensure_started(self) -> None:
        for slot in self.slots:
            if slot.env is None:
                self._start(slot)

    def observations(self) -> np.ndarray:
        return np.asarray([s.obs for s in self.slots], dtype=np.float32)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Step every slot; finished episodes are reported and restarted."""
        n = len(self.slots)
        rewards = np.zeros(n, dtype=np.float64)
        dones = np.zeros(n, dtype=bool)
        infos: list[dict[str, Any]] = []
        for i, slot in enumerate(self.slots):
            a = [int(v) for v in np.asarray(actions[i]).reshape(-1)]
            obs, r, term, trunc, info = slot.env.step(np.asarray(a, dtype=np.int64))
            slot.actions.append(a)
            slot.steps += 1
            slot.ep_return += float(r)
            rewards[i] = float(r)
            done = bool(term or trunc)
            dones[i] = done
            info = dict(info)
            info["slot_team"] = slot.team
            info["slot_opponent"] = slot.opponent
            if done:
                env = slot.env
                gf, ga = int(env.score[env.agent_team]), int(env.score[env.opponent_team])
                info["episode_end"] = {
                    "opponent": slot.opponent, "team": slot.team, "seed": slot.seed,
                    "length": slot.steps, "return": slot.ep_return,
                    "goals_for": gf, "goals_against": ga,
                    "outcome": "win" if gf > ga else ("loss" if gf < ga else "draw"),
                    "truncated": bool(trunc and not term),
                }
                self._start(slot)
            else:
                slot.obs = np.asarray(obs, dtype=np.float32)
            infos.append(info)
        return self.observations(), rewards, dones, infos

    # ------------------------------------------------------------------
    def state_dict(self) -> list[dict[str, Any]]:
        return [s.state_dict() for s in self.slots]

    def restore(self, states: list[dict[str, Any]]) -> None:
        """Rebuild every slot's in-progress episode by deterministic replay."""
        if len(states) != len(self.slots):
            raise ReplayMismatch(f"{len(states)} slot states for {len(self.slots)} slots")
        for slot, st in zip(self.slots, states):
            slot.episode = int(st["episode"])
            slot.seed, slot.team, slot.opponent = int(st["seed"]), st["team"], st["opponent"]
            slot.extra = dict(st.get("extra") or {})
            slot.env = self.env_factory(slot, slot.opponent, slot.team)
            obs, _ = slot.env.reset(seed=slot.seed)
            slot.actions, slot.steps, slot.ep_return = [], 0, 0.0
            for a in st["actions"]:
                obs, r, term, trunc, _info = slot.env.step(np.asarray(a, dtype=np.int64))
                slot.actions.append([int(v) for v in a])
                slot.steps += 1
                slot.ep_return += float(r)
                if term or trunc:
                    raise ReplayMismatch(f"slot {slot.index}: the replayed episode ended early")
            slot.obs = np.asarray(obs, dtype=np.float32)
            if slot.steps != int(st["steps"]) or slot.ep_return != float(st["ep_return"]):
                raise ReplayMismatch(f"slot {slot.index}: replayed return/steps differ")
            if obs_digest(slot.obs) != st["obs_sha256"]:
                raise ReplayMismatch(f"slot {slot.index}: replayed observation differs")

    def in_flight_opponents(self) -> list[str]:
        return [s.opponent for s in self.slots if s.env is not None]


def build_screen_env(*, arena: str, team: str, episode_seconds: float, max_goals: int,
                     reward_fn: Any, opponent_kind: str | None, policy: Any = None,
                     normaliser: Any = None, opponent_rng_seed: int = 0,
                     projector_seed: int = 0, opponent_greedy: bool = False, action_repeat: int = 1,
                     obs_delay_max_steps: int = 0, obs_drop_max: float = 0.0,
                     heading_mode: str = "velocity", velocity_mode: str = "frame",
                     stop_frac_max: float = 0.0, random_start_prob: float = 0.0,
                     random_restart_after_goal: bool = False, mirror_blue: bool = False,
                     memory: bool = False, opponent_decide_every: int = 1,
                     physics_randomization: float = 0.0, obs_noise: float = 0.0,
                     act_delay_max_steps: int = 0, decision_jitter: float = 0.0,
                     start_scenarios: Any = None, absolute_ground: bool = False,
                     school: Any = None, obs_delay_min_steps: int = 0,
                     act_delay_min_steps: int = 0, game_rules: bool = False) -> ScreenEnv:
    """A fresh ScreenEnv for one episode (scripted or policy opponent).

    The last four switches (GSB-SIM-MATCH-GAME.md; R1, R4, R2) are off by
    default, which builds exactly the env of before."""
    env = ScreenEnv(arena=arena, team=team, opponent=opponent_kind or "none",
                    episode_seconds=episode_seconds, max_goals=max_goals, reward_fn=reward_fn)
    env.projector.rng = np.random.default_rng(projector_seed)
    env.set_heading_mode(heading_mode)
    env.set_velocity_mode(velocity_mode)
    env.set_random_start(random_start_prob)
    if start_scenarios:  # GSB-DRILLS.md; None = the situation mix of before
        env.set_start_scenarios(dict(start_scenarios))
    if absolute_ground:  # GSB-GROUND-LINE.md; off = before
        env.set_absolute_ground(True)
    if school:  # GSB-SKILLS-SCHOOL.md; None = before
        env.set_school(dict(school))
    env.random_restart_after_goal = bool(random_restart_after_goal)
    if game_rules:  # 2026-12-15 (mechanics/game_rules.py); off = before
        env.set_game_rules(True)
    env.mirror_blue = bool(mirror_blue)
    if policy is not None:
        env._opponent_policy_v2 = PolicyOpponent(
            policy, normaliser, env.opponent_team, np.random.default_rng(opponent_rng_seed),
            greedy=opponent_greedy, decide_every=opponent_decide_every,
        )
        env.opponent_kind = "policy"
    from envs.live_conditions import wrap
    from envs.sim_robustness import wrap as robustness_wrap

    out = robustness_wrap(env, physics_randomization=physics_randomization, obs_noise=obs_noise)
    out = wrap(out, action_repeat=action_repeat, obs_delay_max_steps=obs_delay_max_steps,
               obs_drop_max=obs_drop_max, stop_frac_max=stop_frac_max,
               act_delay_max_steps=act_delay_max_steps, decision_jitter=decision_jitter,
               obs_delay_min_steps=obs_delay_min_steps, act_delay_min_steps=act_delay_min_steps)
    if memory:
        from observations.memory import MemoryEnv

        out = MemoryEnv(out)
    return out


__all__ = [
    "ReplayMismatch",
    "derive_seed",
    "obs_digest",
    "normalise_advantages",
    "ReturnScaler",
    "EpisodeSlot",
    "SlotManager",
    "build_screen_env",
]
