"""Self-play league trainer (PPO, NumPy) for the GSB S.C. Field environment.

SAFETY
------
* The CLI refuses to train unless ``--i-understand-this-starts-training`` is
  given.  ``--print-config`` works without it and writes nothing.
* A new run always gets a NEW directory ``training_runs/<run_name>_<stamp>``
  under the project (created with ``exist_ok=False``).  ``--resume`` only
  accepts a run directory inside ``training_runs/``.  Nothing is written
  anywhere else; ``--init-from`` checkpoints are only read (sha256 recorded).

What a run does
---------------
* ``n_envs`` persistent episode **slots** (training/rollout.py): every episode
  runs to its natural end (``episode_seconds`` or ``max_goals``) across PPO
  iterations.  When one ends, the slot starts the next episode with an
  opponent sampled from the league (curriculum stage of the current
  iteration) and a colour sampled with ``env.orange_probability`` (orange =
  the live colour).
* PPO (the math of ``training/ppo.py``; ``compute_gae`` and the entropy
  gradient come from ``scripts/run_training_v2.py``) plus the P0 options:
  per-minibatch advantage normalisation, reward scaling by the running
  return std, value clipping off.
* Reward V3 with the 2026-12-08 fixes (cosine shot-proxy gate; potential-based
  possession shaping instead of the farmable per-step ``hold``).
* Finished episodes update the league (win/draw/loss + online Elo).
* One JSON line per iteration in ``metrics.jsonl``.
* Periodically: deterministic evaluation (paired colours) -> Elo performance
  rating of the PROMOTION colour (orange) -> manifest ``best`` pointer; a
  checkpoint with the full resume state (including the in-progress episodes,
  resumed bit-identically by replay); a league snapshot (admitted at the
  start of the next iteration); retention.

Usage::

    python scripts/train_league.py --print-config --config training/configs/paired_scratch.json
    python scripts/train_league.py --i-understand-this-starts-training --config training/configs/paired_scratch.json
    python scripts/train_league.py --i-understand-this-starts-training --config training/configs/paired_finetune.json
    python scripts/train_league.py --i-understand-this-starts-training --resume training_runs/<run_dir>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from actions.v3 import N_VEC  # noqa: E402
from evaluation.deterministic_eval import (  # noqa: E402
    EvalProtocol,
    PolicyAgent,
    by_opponent_for_team,
    evaluate,
)
from observations.v3 import OBS_V3_DIM  # noqa: E402
from rewards.v3 import RewardV3  # noqa: E402
from scripts.run_training_v2 import _entropy_gradients, compute_gae  # noqa: E402
from training.checkpoints import CheckpointError, CheckpointManager, sha256_file  # noqa: E402
from training.config import ConfigError, TrainConfig, load_config, save_config  # noqa: E402


def _v9l_reward_extras(rw) -> dict:
    """V9l reward options, passed only when set (older runs stay identical)."""
    out = {}
    if rw.shot_proxy_scale != 1.0:
        out["shot_proxy_scale"] = rw.shot_proxy_scale
    if rw.touch_height_attack:
        out["touch_height_attack"] = True
    if rw.goalside_potential:
        out["goalside_potential"] = rw.goalside_potential
    if rw.ball_goal_potential:
        out["ball_goal_potential"] = rw.ball_goal_potential
    if getattr(rw, "shot_proxy_ballistic", False):
        out["shot_proxy_ballistic"] = True
    if getattr(rw, "opponent_shot_scale", 0.0):
        out["opponent_shot_scale"] = float(rw.opponent_shot_scale)
    return out
from training.league import League  # noqa: E402
from training.ppo import (  # noqa: E402
    Adam,
    FactorisedCategoricalPolicy,
    RunningNormaliser,
    load_checkpoint,
)
from training.rating import rating_from_eval  # noqa: E402
from training.rollout import (  # noqa: E402
    ReturnScaler,
    SlotManager,
    build_screen_env,
    derive_seed,
    normalise_advantages,
)

RUNS_ROOT = ROOT / "training_runs"
CONFIRM_FLAG = "--i-understand-this-starts-training"
NO_VALUE_CLIP = 1e9


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def policy_obs_dim(config: Any) -> int:
    """52 observation values, or 116 with the memory input (GSB-TRAINING-V5.md)."""
    if getattr(config.env, "memory", False):
        from observations.memory import MEMORY_DIM

        return MEMORY_DIM
    return OBS_V3_DIM


def episode_colour(seed: int, orange_probability: float) -> str:
    """The agent's colour for an episode (deterministic in the episode seed)."""
    return "orange" if np.random.default_rng([int(seed), 17]).random() < orange_probability else "blue"


def _admit_champions(config: Any, league: Any, log: Callable[[str], None] = print) -> None:
    """2026-12-15 (user-approved): put the configured champion checkpoints in
    the league once (source 'champion': never retired, own sampling category)."""
    import hashlib, re as _re
    for path in getattr(config.league, "champions", ()) or ():
        p = Path(path)
        if not p.is_absolute():
            p = ROOT / p      # config paths are relative to goal-scoring-brain/
        if not p.is_file():
            raise FileNotFoundError(f"league champion checkpoint not found: {p}")
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if any(e.sha256 == sha and e.source == "champion" for e in league.entries.values()):
            continue
        m = _re.search(r"(\d+)", p.stem)
        it = int(m.group(1)) if m else 0
        entry_id = f"champ:{it:06d}"
        if entry_id in league.entries:
            continue
        from training.league import OpponentEntry, LEARNER
        league.entries[entry_id] = OpponentEntry(entry_id, "policy", checkpoint=str(p), sha256=sha,
                                                 iteration=it, source="champion")
        league.order.append(entry_id)
        league.elo.ratings[entry_id] = league.elo.rating(LEARNER)
        log(f"league: champion {entry_id} added ({p.name})")


class LeagueTrainer:
    #: worker processes for the episode slots (1 = serial, the original
    #: SlotManager); set from --workers.  Results are identical either way
    #: (GSB-PARALLEL-TRAINING.md), so it is not part of the run's config.
    slot_workers: int = 1

    def __init__(
        self,
        config: TrainConfig,
        manager: CheckpointManager,
        policy: FactorisedCategoricalPolicy,
        optimiser: Adam,
        normaliser: RunningNormaliser,
        rng: np.random.Generator,
        league: League,
        iteration: int = 0,
        total_steps: int = 0,
        target_iterations: int | None = None,
        pending_snapshot: dict[str, Any] | None = None,
        slot_states: list[dict[str, Any]] | None = None,
        scaler_state: dict[str, Any] | None = None,
        log: Callable[[str], None] = print,
        school_state: dict[str, Any] | None = None,
    ):
        self.config = config
        self.manager = manager
        self.run_dir = manager.run_dir
        self.policy = policy
        self.optimiser = optimiser
        self.normaliser = normaliser
        self.rng = rng
        self.league = league
        _admit_champions(config, league, log)
        self.iteration = int(iteration)
        self.total_steps = int(total_steps)
        self.target_iterations = int(target_iterations or config.iterations)
        self.pending_snapshot = pending_snapshot
        self.log = log
        self.ppo_config = config.ppo.to_ppo_config(config.seed)
        self._snapshot_cache: dict[str, tuple[Any, Any]] = {}
        # GSB-SKILLS-SCHOOL.md: each drill's level (None when the school is off)
        self.school = None
        if config.env.school:
            from envs.skills_school import LevelTracker

            self.school = LevelTracker(config.env.school)
            if school_state:
                self.school.load_state_dict(school_state)
        n = config.ppo.n_envs
        if self.slot_workers > 1:
            from training.parallel_slots import ParallelSlotManager

            self.slots = ParallelSlotManager(n, self._env_spec, self._choose_episode, self.slot_workers)
        else:
            self.slots = SlotManager(n, self._env_factory, self._choose_episode)
        self.scaler: ReturnScaler | None = None
        if config.ppo.reward_scaling == "return_std":
            self.scaler = (ReturnScaler.from_state_dict(scaler_state) if scaler_state
                           else ReturnScaler(n, config.ppo.gamma, config.ppo.reward_scaling_clip,
                                             min_std=config.ppo.reward_scaling_min_std))
        if slot_states:
            self.slots.restore(slot_states)

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------
    @classmethod
    def new_run(cls, config: TrainConfig, runs_root: Path, stamp: str | None = None,
                log: Callable[[str], None] = print) -> "LeagueTrainer":
        config = config.frozen_schedule()
        config.validate()
        hidden = tuple(config.ppo.hidden_sizes)
        obs_dim = policy_obs_dim(config)
        loaded = loaded_norm = None
        if config.init_from:
            # Validate the parent BEFORE anything is created on disk.
            src = Path(config.init_from)
            loaded, _opt, loaded_norm, _meta = load_checkpoint(src, np.random.default_rng(0))
            if loaded.obs_dim not in (OBS_V3_DIM, obs_dim) or tuple(loaded.action_dims) != tuple(N_VEC):
                raise ConfigError([f"init_from has obs_dim={loaded.obs_dim}, action_dims="
                                   f"{loaded.action_dims}; expected {obs_dim}, {tuple(N_VEC)}"])
            if loaded.obs_dim != obs_dim:   # GSB-TRAINING-V5.md: widen, same outputs
                from observations.memory import widen_policy

                loaded, loaded_norm = widen_policy(loaded, loaded_norm, np.random.default_rng(0))
                loaded_norm.count = min(float(loaded_norm.count), 20000.0)
            if tuple(loaded.hidden_sizes) != hidden:
                raise ConfigError([f"init_from hidden_sizes {loaded.hidden_sizes} != "
                                   f"ppo.hidden_sizes {hidden}"])
            crit = tuple(getattr(config.ppo, "critic_hidden_sizes", ()))
            if tuple(getattr(loaded, "critic_hidden_sizes", ())) != crit:
                raise ConfigError([f"init_from critic_hidden_sizes {getattr(loaded, 'critic_hidden_sizes', ())} != "
                                   f"ppo.critic_hidden_sizes {crit}"])
        mgr = CheckpointManager.create_run(
            runs_root, config.run_name, keep_last=config.checkpoint.keep_last,
            keep_every=config.checkpoint.keep_every, stamp=stamp,
        )
        save_config(config, mgr.run_dir / "config.json")
        rng = np.random.default_rng(config.seed)
        policy = FactorisedCategoricalPolicy(obs_dim, tuple(N_VEC), hidden, rng,
                                             critic_hidden_sizes=tuple(getattr(config.ppo, "critic_hidden_sizes", ())))
        normaliser = RunningNormaliser(obs_dim)
        init_rec = None
        if loaded is not None:
            policy.set_flat(loaded.get_flat().copy())
            if config.init_reset_value_head:
                vrng = np.random.default_rng(derive_seed(config.seed, 23))
                policy.params["Wv"] = vrng.standard_normal(policy.params["Wv"].shape) * 0.01
                policy.params["bv"] = np.zeros_like(policy.params["bv"])
            normaliser.mean = np.array(loaded_norm.mean, dtype=np.float64, copy=True)
            normaliser.var = np.array(loaded_norm.var, dtype=np.float64, copy=True)
            normaliser.count = float(loaded_norm.count)
            init_rec = mgr.register_external(src, "init_from")
        # A fresh optimiser in both cases (fine-tune = new Adam moments).
        optimiser = Adam(policy.params, config.ppo.learning_rate)
        league = League.from_config(config.league, seed=derive_seed(config.seed, 2))
        for stage in config.curriculum:
            for kind in stage.scripted_opponents:
                league.add_scripted(kind)
        if init_rec is not None and config.league.include_init_policy:
            league.admit_snapshot(init_rec["path"], 0, init_rec["sha256"]["npz"], source="init")
        # GSB_INIT_STATE=<parent iter_*.resume.json> (2026-12-15, V10 bigger network):
        # carry the parent's return scaler and school levels into the new run, so a
        # distilled student starts with the same reward scale and drill levels
        _st = None
        import os as _os
        if _os.environ.get("GSB_INIT_STATE"):
            _st = json.loads(Path(_os.environ["GSB_INIT_STATE"]).read_text(encoding="utf-8"))
            log(f"init state from {_os.environ['GSB_INIT_STATE']}: return scaler + school levels")
        trainer = cls(config, mgr, policy, optimiser, normaliser, rng, league, log=log,
                      scaler_state=(_st or {}).get("return_scaler"), school_state=(_st or {}).get("school"))
        _append_jsonl(mgr.run_dir / "metrics.jsonl", {
            "event": "run_created", "config_sha256": config.sha256(),
            "init_from": init_rec, "warnings": config.warnings(),
        })
        return trainer

    @classmethod
    def resume(cls, run_dir: Path, target_iterations: int | None = None,
               log: Callable[[str], None] = print,
               reconfigure: Path | None = None) -> "LeagueTrainer":
        run_dir = Path(run_dir)
        config = load_config(run_dir / "config.json")
        mgr = CheckpointManager.open_run(run_dir, keep_last=config.checkpoint.keep_last,
                                         keep_every=config.checkpoint.keep_every)
        policy, optimiser, normaliser, _meta, state = mgr.load()
        if state["config_sha256"] != config.sha256():
            raise CheckpointError("config.json does not match the checkpoint's config hash")
        if reconfigure is not None:
            # 2026-12-14 (user-approved): continue the SAME run (iteration count,
            # weights, optimiser, league, drill levels kept) under a new config.
            # The in-progress episodes are dropped (they cannot be replayed under
            # the new config); the old config.json is kept beside it.
            new = load_config(Path(reconfigure))
            new.validate()
            import shutil, time as _time
            backup = run_dir / f"config.before_reconfigure_{_time.strftime('%Y%m%d-%H%M%S')}.json"
            shutil.copy2(run_dir / "config.json", backup)
            (run_dir / "config.json").write_text(new.to_json(), encoding="utf-8")
            _append_jsonl(run_dir / "metrics.jsonl", {
                "event": "reconfigured", "at_iteration": int(state["iteration"]),
                "old_config_sha256": config.sha256(), "new_config_sha256": new.sha256(),
                "old_config_copy": backup.name})
            log(f"reconfigured at iteration {state['iteration']}: {config.sha256()[:12]} -> {new.sha256()[:12]}")
            config = new
            state = dict(state, slots=None)
        rng = np.random.default_rng(0)
        rng.bit_generator.state = state["rng_state"]
        league = League.from_state_dict(state["league"])
        target = int(target_iterations or state.get("target_iterations") or config.iterations)
        trainer = cls(
            config, mgr, policy, optimiser, normaliser, rng, league,
            iteration=int(state["iteration"]), total_steps=int(state["total_steps"]),
            target_iterations=target, pending_snapshot=state.get("pending_snapshot"),
            slot_states=state.get("slots"), scaler_state=state.get("return_scaler"), log=log,
            school_state=state.get("school"),
        )
        _append_jsonl(run_dir / "metrics.jsonl", {
            "event": "resumed", "from_iteration": trainer.iteration,
            "target_iterations": target, "checkpoint": mgr.latest()["name"],
            "replayed_steps": sum(len(s["actions"]) for s in (state.get("slots") or [])),
        })
        return trainer

    # ------------------------------------------------------------------
    # state
    # ------------------------------------------------------------------
    def resume_state(self) -> dict[str, Any]:
        return {
            "config_sha256": self.config.sha256(),
            "iteration": self.iteration,
            "total_steps": self.total_steps,
            "target_iterations": self.target_iterations,
            "rng_state": self.rng.bit_generator.state,
            "league": self.league.state_dict(),
            "pending_snapshot": self.pending_snapshot,
            "slots": self.slots.state_dict(),
            "return_scaler": self.scaler.state_dict() if self.scaler else None,
            "numpy_version": np.__version__,
            "obs_dim": policy_obs_dim(self.config),
            "action_nvec": list(N_VEC),
            **({"school": self.school.state_dict()} if self.school is not None else {}),
        }

    # ------------------------------------------------------------------
    # episodes
    # ------------------------------------------------------------------
    def _snapshot_policy(self, path: str, sha256: str) -> tuple[Any, Any]:
        if sha256 not in self._snapshot_cache:
            if sha256_file(Path(path)) != sha256:
                raise CheckpointError(f"league snapshot {path} changed on disk (sha256 mismatch)")
            pol, _o, norm, _m = load_checkpoint(Path(path), np.random.default_rng(0))
            self._snapshot_cache[sha256] = (pol, norm)
        return self._snapshot_cache[sha256]

    def _choose_episode(self, slot_index: int, episode: int) -> tuple[str, str, int]:
        cfg = self.config
        stage = cfg.stage_for(self.iteration)
        entry_id = self.league.sample(1, stage.ratios, stage.scripted_opponents)[0]
        seed = derive_seed(cfg.seed, 5, slot_index, episode)
        return entry_id, episode_colour(seed, cfg.env.orange_probability), seed

    def make_reward(self) -> RewardV3:
        rw = self.config.reward
        return RewardV3(hold_mode=rw.hold_mode, hold_potential=rw.hold_potential,
                        hold_gamma=self.config.ppo.gamma,
                        shot_proxy_legacy_units=rw.shot_proxy_legacy_units,
                        manoeuvre_scale=rw.manoeuvre_scale,
                        **({"defence_scale": rw.defence_scale} if rw.defence_scale != 1.5 else {}),
                        **({"touch_height_scale": rw.touch_height,
                            "touch_height_cap": rw.touch_height_cap} if rw.touch_height else {}),
                        **_v9l_reward_extras(rw))

    def _env_spec(self, slot: Any, entry_id: str, team: str) -> dict[str, Any]:
        """A picklable description of one episode's environment."""
        cfg = self.config
        entry = self.league.entries[entry_id]
        rw = cfg.reward
        reward = dict(hold_mode=rw.hold_mode, hold_potential=rw.hold_potential,
                      hold_gamma=cfg.ppo.gamma, shot_proxy_legacy_units=rw.shot_proxy_legacy_units)
        if rw.manoeuvre_scale != 0.5:  # only when changed: older specs stay identical
            reward["manoeuvre_scale"] = rw.manoeuvre_scale
        if rw.defence_scale != 1.5:  # only when changed (2026-12-11)
            reward["defence_scale"] = rw.defence_scale
        if rw.touch_height:  # only when on (V9c, 2026-12-12)
            reward["touch_height_scale"] = rw.touch_height
            reward["touch_height_cap"] = rw.touch_height_cap
        reward.update(_v9l_reward_extras(rw))  # only the V9l options that are set
        common = dict(arena=cfg.env.arena, team=team, episode_seconds=cfg.env.episode_seconds,
                      max_goals=cfg.env.max_goals,
                      projector_seed=derive_seed(slot.seed, 13), action_repeat=cfg.env.action_repeat,
                      obs_delay_max_steps=cfg.env.obs_delay_max_steps, obs_drop_max=cfg.env.obs_drop_max,
                      heading_mode=cfg.env.heading_mode, velocity_mode=cfg.env.velocity_mode,
                      stop_frac_max=cfg.env.stop_frac_max, random_start_prob=cfg.env.random_start_prob,
                      random_restart_after_goal=cfg.env.random_restart_after_goal,
                      mirror_blue=cfg.env.mirror_blue, memory=cfg.env.memory,
                      opponent_decide_every=cfg.env.opponent_decide_every)
        # GSB-SIM-MATCH-GAME.md robustness switches: only added when on, so a
        # config without them produces exactly the spec of before
        for key in ("physics_randomization", "obs_noise", "act_delay_max_steps", "decision_jitter",
                    "obs_delay_min_steps", "act_delay_min_steps"):   # min delays: 2026-12-15
            value = getattr(cfg.env, key)
            if value:
                common[key] = value
        if cfg.env.start_scenarios:  # GSB-DRILLS.md: only when set (older specs unchanged)
            common["start_scenarios"] = [list(item) for item in cfg.env.start_scenarios]
        if cfg.env.absolute_ground:  # GSB-GROUND-LINE.md: only when on
            common["absolute_ground"] = True
        if cfg.env.game_rules:  # 2026-12-15: only when on
            common["game_rules"] = True
        if self.school is not None:  # GSB-SKILLS-SCHOOL.md: only when on
            # the levels this episode started with (kept on the slot for a replay)
            levels = slot.extra.setdefault("school_levels", self.school.levels())
            common["school"] = dict(cfg.env.school, levels=dict(levels))
            if "adaptive" in cfg.env.school:  # V9d: learning-potential weights (kept on the slot for a replay)
                weights = slot.extra.setdefault("school_weights", self.school.weights(
                    cfg.env.school["weights"], cfg.env.school["adaptive"],
                    cfg.env.school.get("adaptive_floor")))
                common["school"]["weights"] = dict(weights)
        if entry.kind == "scripted":
            opponent = {"kind": "scripted", "scripted_kind": entry.scripted_kind}
        else:
            opponent = {"kind": "policy", "checkpoint": entry.checkpoint, "sha256": entry.sha256,
                        "rng_seed": derive_seed(slot.seed, 11), "greedy": cfg.league.snapshot_greedy}
        return {"common": common, "reward": reward, "opponent": opponent}

    def _env_factory(self, slot: Any, entry_id: str, team: str):
        from training.parallel_slots import build_env_from_spec

        return build_env_from_spec(self._env_spec(slot, entry_id, team), self._snapshot_cache)

    def _admit_pending_snapshot(self) -> None:
        snap = self.pending_snapshot
        if not snap:
            return
        rec = self.manager.record(snap["name"])
        ok, reason = self.league.admit_snapshot(
            str((self.run_dir / rec["files"]["npz"]).resolve()), snap["iteration"],
            rec["sha256"]["npz"], eval_score=snap.get("eval_score"),
        )
        _append_jsonl(self.run_dir / "league_events.jsonl", {
            "iteration": self.iteration, "snapshot": snap["name"], "admitted": ok, "reason": reason,
        })
        self.pending_snapshot = None

    def protected_paths(self) -> list[str]:
        paths = list(self.league.protected_checkpoints())
        for entry_id in self.slots.in_flight_opponents():
            e = self.league.entries.get(entry_id)
            if e is not None and e.checkpoint:
                paths.append(e.checkpoint)
        if self.pending_snapshot:
            paths.append(str(self.manager.path_of(self.pending_snapshot["name"])))
        return paths

    # ------------------------------------------------------------------
    # one iteration
    # ------------------------------------------------------------------
    def run_iteration(self) -> dict[str, Any]:
        cfg = self.config
        p = self.ppo_config
        self._admit_pending_snapshot()
        it = self.iteration
        stage = cfg.stage_for(it)
        t0 = time.perf_counter()
        self.slots.ensure_started()
        obs = self.slots.observations()
        n = len(self.slots.slots)
        T = p.rollout_steps
        A = len(N_VEC)
        D = int(self.policy.obs_dim)
        obs_buf = np.zeros((T, n, D), dtype=np.float64)
        raw_buf = np.zeros((T, n, D), dtype=np.float64)
        act_buf = np.zeros((T, n, A), dtype=np.int64)
        logp_buf = np.zeros((T, n), dtype=np.float64)
        val_buf = np.zeros((T, n), dtype=np.float64)
        rew_buf = np.zeros((T, n), dtype=np.float64)
        raw_rew_buf = np.zeros((T, n), dtype=np.float64)
        done_buf = np.zeros((T, n), dtype=np.float64)
        ends: list[dict[str, Any]] = []
        school_ends: list[dict[str, Any]] = []
        goals_for = {"orange": 0, "blue": 0}
        goals_against = {"orange": 0, "blue": 0}
        own_goals = shots = 0
        team_steps = {"orange": 0, "blue": 0}
        slot_opponents: dict[str, int] = {}

        for t in range(T):
            for s in self.slots.slots:
                team_steps[s.team] += 1
                slot_opponents[s.opponent] = slot_opponents.get(s.opponent, 0) + 1
            norm_obs = self.normaliser.normalise(obs)
            actions, logp, _ent, values = self.policy.act(norm_obs, self.rng)
            next_obs, rewards, dones, infos = self.slots.step(actions)
            raw_rew_buf[t] = rewards
            rew_buf[t] = self.scaler.scale(rewards, dones) if self.scaler else rewards
            obs_buf[t] = norm_obs
            raw_buf[t] = obs
            act_buf[t] = actions
            logp_buf[t] = logp
            val_buf[t] = values
            done_buf[t] = dones.astype(np.float64)
            for info in infos:
                team = info["slot_team"]
                if info.get("goal"):
                    agent_team = info["agent_team"]
                    if info.get("scorer") == agent_team:
                        goals_for[team] += 1
                    else:
                        goals_against[team] += 1
                if info.get("own_goal"):
                    own_goals += 1
                shots += sum(1 for ev in info.get("shot_events", [])
                             if str(ev.get("team")) == info["agent_team"] and ev.get("executed"))
                end = info.get("episode_end")
                if end:
                    ends.append(end)
                    sch = info.get("school")
                    if not (sch and sch.get("result")):   # drills do not rate the league
                        self.league.record_result(end["opponent"], end["outcome"])
                    if sch and sch.get("result"):
                        school_ends.append(sch)
                        if self.school is not None:
                            change = self.school.record(sch["drill"], sch["level"], sch["result"], it)
                            if change:
                                self.log(f"school level {change['drill']}: {change['from']} -> "
                                         f"{change['to']} (success {change['rate']:.2f})")
            obs = next_obs
        t_rollout = time.perf_counter() - t0

        # ---- PPO update --------------------------------------------------
        t1 = time.perf_counter()
        last_values = self.policy.act(self.normaliser.normalise(obs), self.rng, greedy=True)[3]
        advantages, returns = compute_gae(rew_buf, val_buf, done_buf, last_values, p.gamma, p.gae_lambda)
        flat_obs = obs_buf.reshape(-1, D)
        flat_act = act_buf.reshape(-1, A)
        flat_logp = logp_buf.reshape(-1)
        flat_val = val_buf.reshape(-1)
        flat_adv = advantages.reshape(-1)
        flat_ret = returns.reshape(-1)
        mode = cfg.ppo.normaliser_update
        if p.normalise_observations and mode != "frozen":
            source = obs_buf if mode == "legacy_normalised" else raw_buf
            self.normaliser.update(source.reshape(-1, D))
        adv_mode = cfg.ppo.advantage_normalisation
        if adv_mode == "batch":
            flat_adv = normalise_advantages(flat_adv)
        value_clip = p.value_clip if cfg.ppo.value_clip_enabled else NO_VALUE_CLIP
        batch = flat_obs.shape[0]
        idx = np.arange(batch)
        lr_now = cfg.learning_rate_at(it)
        pl, vl, ents, kls, cfs = [], [], [], [], []
        for _epoch in range(p.update_epochs):
            self.rng.shuffle(idx)
            for start in range(0, batch, p.minibatch_size):
                mb = idx[start:start + p.minibatch_size]
                if mb.size < 8:
                    continue
                mb_adv = flat_adv[mb]
                if adv_mode == "minibatch":
                    mb_adv = normalise_advantages(mb_adv)
                grads, metrics = self.policy.evaluate_actions(
                    flat_obs[mb], flat_act[mb], flat_logp[mb], mb_adv, flat_ret[mb],
                    flat_val[mb], p.clip_ratio, value_clip, 0.0, p.value_coef,
                )
                ent_grads = _entropy_gradients(self.policy, flat_obs[mb], flat_act[mb],
                                               p.entropy_coef, mb.size)
                for k, g in ent_grads.items():
                    grads[k] = grads[k] + g
                self.optimiser.step(self.policy.params, grads, lr_now, p.max_grad_norm)
                pl.append(metrics["policy_loss"])
                vl.append(metrics["value_loss"])
                ents.append(metrics["entropy"])
                kls.append(metrics["approx_kl"])
                cfs.append(metrics["clip_fraction"])
        _flush = getattr(self.optimiser, "flush", None)   # GSB_GPU_DEFER (fast/gpu_update.py)
        if _flush is not None:
            _flush(self.policy.params)
        t_update = time.perf_counter() - t1
        var_y = float(np.var(flat_ret))
        explained = 1.0 - float(np.var(flat_ret - flat_val)) / var_y if var_y > 1e-8 else 0.0

        self.iteration += 1
        self.total_steps += batch
        by_colour = {}
        for colour in ("orange", "blue"):
            ce = [e for e in ends if e["team"] == colour]
            by_colour[colour] = {
                "steps": team_steps[colour],
                "episodes_finished": len(ce),
                "wins": sum(e["outcome"] == "win" for e in ce),
                "draws": sum(e["outcome"] == "draw" for e in ce),
                "losses": sum(e["outcome"] == "loss" for e in ce),
                "goals_for": goals_for[colour],
                "goals_against": goals_against[colour],
            }
        row = {
            "iteration": self.iteration,
            "total_steps": self.total_steps,
            "stage": stage.name,
            "slot_opponent_steps": slot_opponents,
            "learning_rate": lr_now,
            "episodes_finished": len(ends),
            "mean_episode_return": float(np.mean([e["return"] for e in ends])) if ends else None,
            "mean_episode_length": float(np.mean([e["length"] for e in ends])) if ends else None,
            "max_slot_episode_steps": max(s.steps for s in self.slots.slots),
            "mean_reward_raw": float(np.mean(raw_rew_buf)),
            "mean_reward_scaled": float(np.mean(rew_buf)),
            "return_scaler_std": self.scaler.std() if self.scaler else None,
            "by_colour": by_colour,
            "own_goals": own_goals,
            "shots_executed": shots,
            "policy_loss": float(np.mean(pl)) if pl else 0.0,
            "value_loss": float(np.mean(vl)) if vl else 0.0,
            "entropy": float(np.mean(ents)) if ents else 0.0,
            "approx_kl": float(np.mean(kls)) if kls else 0.0,
            "clip_fraction": float(np.mean(cfs)) if cfs else 0.0,
            "explained_variance": explained,
            "league": self.league.summary(),
            "timing": {
                "rollout_s": round(t_rollout, 3),
                "update_s": round(t_update, 3),
                "env_steps_per_s": round(batch / max(t_rollout, 1e-9), 1),
            },
        }
        if self.school is not None:
            per: dict[str, dict[str, int]] = {}
            for s in school_ends:
                c = per.setdefault(s["drill"], {"n": 0, "success": 0, "fail": 0, "timeout": 0})
                c["n"] += 1
                c[s["result"]] = c.get(s["result"], 0) + 1
            row["school"] = {"episodes": per, "levels": self.school.levels(),
                             "recent_success": self.school.rates()}
            if "adaptive" in cfg.env.school:
                row["school"]["weights"] = self.school.weights(cfg.env.school["weights"],
                                                               cfg.env.school["adaptive"],
                                                               cfg.env.school.get("adaptive_floor"))
        _append_jsonl(self.run_dir / "metrics.jsonl", row)
        return row

    # ------------------------------------------------------------------
    def eval_protocol(self) -> EvalProtocol:
        ev = self.config.eval
        return EvalProtocol(
            arena=self.config.env.arena, opponents=tuple(ev.opponents),
            episodes_per_opponent=ev.episodes_per_opponent, base_seed=ev.base_seed,
            episode_seconds=ev.episode_seconds, max_goals=ev.max_goals, greedy=ev.greedy,
            teams=tuple(ev.colours), paired=ev.paired,
            action_repeat=self.config.env.action_repeat,
            obs_delay_max_steps=self.config.env.obs_delay_max_steps, obs_drop_max=self.config.env.obs_drop_max,
            heading_mode=self.config.env.heading_mode, velocity_mode=self.config.env.velocity_mode,
            stop_frac_max=self.config.env.stop_frac_max, mirror_blue=self.config.env.mirror_blue,
            opponent_decide_every=self.config.env.opponent_decide_every,
        )

    def evaluate_now(self) -> dict[str, Any]:
        ev = self.config.eval
        agent = PolicyAgent(self.policy, self.normaliser, label=f"iter_{self.iteration:06d}")
        runner = getattr(self.slots, "run_eval", None)
        if runner is not None and hasattr(self.slots, "follow_priority"):
            self.slots.follow_priority()   # the workers run at the trainer's priority
        result = evaluate(agent, self.eval_protocol(), runner=runner)
        promo = by_opponent_for_team(result, ev.promotion_colour)
        result["rating"] = rating_from_eval(promo, anchor_rating=ev.anchor_rating)
        result["rating"]["colour"] = ev.promotion_colour
        result["rating_all_colours"] = rating_from_eval(result["by_opponent"], anchor_rating=ev.anchor_rating)
        result["iteration"] = self.iteration
        return result

    def save_checkpoint(self, tags: tuple[str, ...] = ()) -> dict[str, Any]:
        meta = {"total_steps": self.total_steps, "seed": self.config.seed,
                "config_sha256": self.config.sha256(), "run_dir": str(self.run_dir)}
        return self.manager.save(self.iteration, self.policy, self.optimiser, self.normaliser,
                                 self.ppo_config, meta, self.resume_state(), tags=tags)

    def run(self, max_iterations: int | None = None, max_seconds: float | None = None) -> dict[str, Any]:
        cfg = self.config
        promo = cfg.eval.promotion_colour
        t_start = time.perf_counter()
        done_here = 0
        stop_reason = "target_reached"
        while self.iteration < self.target_iterations:
            row = self.run_iteration()
            done_here += 1
            it = self.iteration
            last = it >= self.target_iterations
            out_of_budget = (max_iterations is not None and done_here >= max_iterations) or (
                max_seconds is not None and time.perf_counter() - t_start >= max_seconds)
            eval_due = it % cfg.eval.eval_every == 0 or last
            snapshot_due = it % cfg.league.snapshot_every == 0
            ckpt_due = (it % cfg.checkpoint.checkpoint_every == 0 or last or eval_due
                        or snapshot_due or out_of_budget)
            eval_result = None
            if eval_due:
                t_eval = time.perf_counter()
                eval_result = self.evaluate_now()
                eval_path = self.run_dir / "eval" / f"iter_{it:06d}.json"
                eval_path.parent.mkdir(exist_ok=True)
                if eval_path.exists():
                    raise FileExistsError(eval_path)
                eval_path.write_text(json.dumps(eval_result, indent=2, sort_keys=True), encoding="utf-8")
                keys = ("wins", "draws", "losses", "goals_for", "goals_against",
                        "goals_for_last_touch_agent")
                _append_jsonl(self.run_dir / "evaluations.jsonl", {
                    "iteration": it, "rating": eval_result["rating"],
                    "rating_all_colours": eval_result["rating_all_colours"],
                    "by_team": {t: {k: s[k] for k in keys} for t, s in eval_result["by_team"].items()
                                if s.get("episodes")},
                    "by_opponent_promotion_colour": {
                        o: {k: s[k] for k in keys}
                        for o, s in by_opponent_for_team(eval_result, promo).items()},
                    "digest": eval_result["digest"],
                    "eval_seconds": round(time.perf_counter() - t_eval, 2),
                })
            if snapshot_due:
                score = None
                if eval_result is not None:
                    score = eval_result["by_team"][promo]["score_rate"]
                self.pending_snapshot = {"name": f"iter_{it:06d}", "iteration": it, "eval_score": score}
            if ckpt_due:
                rec = self.save_checkpoint(tags=tuple(t for t, on in (("eval", eval_due),
                                                                       ("snapshot", snapshot_due)) if on))
                if eval_result is not None:
                    became = self.manager.set_rating(
                        rec["name"], eval_result["rating"]["rating"],
                        {"promotion_colour": promo,
                         "promotion_colour_overall": eval_result["by_team"][promo],
                         "overall": eval_result["overall"], "digest": eval_result["digest"]})
                    if became:
                        self.log(f"new best ({promo}): {rec['name']} "
                                 f"rating={eval_result['rating']['rating']:.1f}")
                self.manager.apply_retention(extra_protected=self.protected_paths())
            oc = row["by_colour"]["orange"]
            self.log(
                f"iter {it}/{self.target_iterations} stage={row['stage']} "
                f"eps={row['episodes_finished']} orange GF:GA={oc['goals_for']}:{oc['goals_against']} "
                f"ent={row['entropy']:.3f} kl={row['approx_kl']:.4f} "
                f"sps={row['timing']['env_steps_per_s']} upd={row['timing']['update_s']}s"
                + (" school " + " ".join(f"{d[7:]}:L{lv}" for d, lv in row["school"]["levels"].items())
                   if "school" in row else "")
            )
            if out_of_budget and not last:
                stop_reason = "budget_exhausted"
                break
        return {"iteration": self.iteration, "total_steps": self.total_steps,
                "stop_reason": stop_reason, "run_dir": str(self.run_dir),
                "best": self.manager.best()}


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def build_config(args: argparse.Namespace) -> TrainConfig:
    cfg = load_config(args.config) if args.config else TrainConfig()
    over: dict[str, Any] = {}
    if args.run_name:
        over["run_name"] = args.run_name
    if args.iterations:
        over["iterations"] = args.iterations
    if args.seed is not None:
        over["seed"] = args.seed
    if args.init_from:
        over["init_from"] = str(Path(args.init_from).resolve())
    if over:
        cfg = replace(cfg, **over)
    if args.arena:
        cfg = replace(cfg, env=replace(cfg.env, arena=args.arena))
    if cfg.init_from and not Path(cfg.init_from).is_absolute():
        cfg = replace(cfg, init_from=str((ROOT / cfg.init_from).resolve()))
    cfg.validate()
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(CONFIRM_FLAG, dest="confirmed", action="store_true",
                        help="required: acknowledges that this starts a real training run")
    parser.add_argument("--config", type=Path, default=None, help="a TrainConfig JSON file")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--iterations", type=int, default=None,
                        help="total iterations (new run) or the new target (resume)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--arena", type=str, default=None, choices=("scfield", "basic", "longfield"))
    parser.add_argument("--init-from", type=Path, default=None, help="fine-tune from this checkpoint (read only)")
    parser.add_argument("--resume", type=Path, default=None, help="a run directory under training_runs/")
    parser.add_argument("--reconfigure", type=Path, default=None,
                        help="with --resume: continue the run under this config (same iteration count)")
    parser.add_argument("--max-seconds", type=float, default=None)
    parser.add_argument("--print-config", action="store_true", help="print the resolved config and exit")
    parser.add_argument("--workers", type=int, default=1,
                        help="worker processes for the episode slots (1 = serial; same results)")
    args = parser.parse_args(argv)

    if args.resume and (args.init_from or args.config or args.arena or args.seed is not None):
        print("--resume uses the run's own config.json; do not combine it with "
              "--init-from/--config/--arena/--seed")
        return 2
    if not args.resume:
        try:
            cfg = build_config(args)
        except ConfigError as exc:
            print(exc)
            return 2
        if cfg.init_from and not Path(cfg.init_from).is_file():
            print(f"init_from not found: {cfg.init_from}")
            return 2
        if args.print_config:
            print(cfg.frozen_schedule().to_json())
            for w in cfg.warnings():
                print(f"WARNING: {w}")
            return 0
    elif args.print_config:
        print(load_config(args.resume / "config.json").to_json())
        return 0

    if not args.confirmed:
        print(f"REFUSED: this command starts a real training run. Re-run with {CONFIRM_FLAG} "
              "if that is intended. Nothing was written.")
        return 2

    LeagueTrainer.slot_workers = max(1, int(args.workers))
    if args.resume:
        run_dir = args.resume.resolve()
        try:
            run_dir.relative_to(RUNS_ROOT.resolve())
        except ValueError:
            print(f"REFUSED: --resume must point inside {RUNS_ROOT}")
            return 2
        trainer = LeagueTrainer.resume(run_dir, target_iterations=args.iterations,
                                       reconfigure=args.reconfigure)
    else:
        for w in cfg.warnings():
            print(f"WARNING: {w}")
        trainer = LeagueTrainer.new_run(cfg, RUNS_ROOT)
        print(f"run directory: {trainer.run_dir}")
    try:
        summary = trainer.run(max_seconds=args.max_seconds)
    finally:
        if hasattr(trainer.slots, "close"):
            trainer.slots.close()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
