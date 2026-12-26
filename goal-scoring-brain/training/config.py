"""Typed, validated configuration for the self-play league trainer.

The configuration is a tree of frozen dataclasses.  It is serialised to JSON
with an explicit ``schema_version`` and loaded back *strictly*: unknown keys,
a different schema version or an invalid value raise :class:`ConfigError`
with every problem listed, so a typo in a config file never silently falls
back to a default.

Nothing in this module touches the file system except :func:`save_config` /
:func:`load_config`, which the caller points at a run directory.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "gsb.train_league.config.v2"

KNOWN_ARENAS = ("scfield", "basic", "longfield")
SCRIPTED_KINDS = ("idle", "none", "scripted", "chaser_weak", "chaser", "chaser_strong", "keeper",
                  "expert", "game_expert", "game_intermediate", "game_novice")
TEAMS = ("blue", "orange")
PFSP_WEIGHTINGS = ("hard", "variance", "uniform")
NORMALISER_UPDATES = ("raw", "legacy_normalised", "frozen")
ADVANTAGE_NORMALISATION = ("minibatch", "batch", "none")
REWARD_SCALING = ("return_std", "none")
HOLD_MODES = ("legacy", "off", "potential")
LIVE_COLOUR = "orange"     # the live bot is always ORANGE in the simulator (Always Defend Right)


class ConfigError(ValueError):
    """A configuration is invalid; ``errors`` lists every problem."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("invalid training configuration:\n  - " + "\n  - ".join(self.errors))


# ----------------------------------------------------------------------
# sections
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class EnvConfig:
    arena: str = "scfield"
    episode_seconds: float = 30.0
    max_goals: int = 2
    # Colour of the agent per episode: orange (the live colour) with this
    # probability, blue otherwise.  0.7 keeps the policy mostly on the live
    # colour while still seeing both (the env is mirror-exact since the
    # 2026-12-08 symmetry fix, so blue episodes are valid mirrored data).
    orange_probability: float = 0.7
    # Live conditions (envs/live_conditions.py; GSB-LIVE-STUTTER-AND-LATENCY.md):
    # one decision drives ``action_repeat`` simulator steps (live: 10 Hz = 3),
    # the observation is up to ``obs_delay_max_steps`` steps old (live ~2) and
    # up to ``obs_drop_max`` of the frames repeat the previous observation.
    # All off by default (identical to before).
    action_repeat: int = 1
    obs_delay_max_steps: int = 0
    obs_drop_max: float = 0.0
    # The car heading estimate of the observation bridge (live/bridge.py
    # ObservationBridge.HEADING_MODES): "velocity" (before 2026-12-08) or
    # "window" (GSB-HEADING-ESTIMATE.md).
    heading_mode: str = "velocity"
    # the bridge's velocity estimate: "frame" (before 2026-12-08) or "window"
    velocity_mode: str = "frame"
    # GSB-TRAINING-V3.md: live-style control stops (share of steps with the
    # neutral action, per episode U[0, max]) and the share of episodes that
    # start from a sampled game situation instead of the kickoff.
    stop_frac_max: float = 0.0
    random_start_prob: float = 0.0
    random_restart_after_goal: bool = False
    # GSB-TRAINING-V5.md: reflect the sim-blue seat so both seats are one game
    mirror_blue: bool = False
    # GSB-TRAINING-V5.md: 116-value memory input (observations/memory.py) and
    # self-play opponents that decide at the agent's rate (every action_repeat steps)
    memory: bool = False
    opponent_decide_every: int = 1
    # GSB-SIM-MATCH-GAME.md (research R1, R4, R2), all OFF by default:
    #   physics_randomization: per-episode draw of the uncertain physics inside
    #     the measured ranges (envs/sim_robustness.py), width 0..1;
    #   obs_noise: tracker position noise before the bridge (x1 = 5 / 13 cm);
    #   act_delay_max_steps: keys reach the car 0..N simulator steps late;
    #   decision_jitter: share of decisions lasting action_repeat +-1 steps.
    physics_randomization: float = 0.0
    obs_noise: float = 0.0
    act_delay_max_steps: int = 0
    decision_jitter: float = 0.0
    # 2026-12-15: minimum observation / key delays (simulator steps); the live
    # chain measured ~133 ms (4 steps) state-to-key.  0 = before (left out of the sha)
    obs_delay_min_steps: int = 0
    act_delay_min_steps: int = 0
    # 2026-12-15: the game's extracted rules (mechanics/game_rules.py); False = before
    game_rules: bool = False
    # GSB-DRILLS.md: the situation mix of the random starts, {name: weight}
    # (envs/screen_env.py RANDOM_START_SCENARIOS + DRILL_SCENARIOS).  None =
    # the mix of before; it is then left out of the config (and its sha256),
    # so existing runs resume unchanged.
    start_scenarios: Any = None
    # GSB-GROUND-LINE.md: the bridge takes the ground line from fixed world
    # objects, as the live S.C. Field calibration does.  False = before (and
    # left out of the config / its sha256).
    absolute_ground: bool = False
    # GSB-SKILLS-SCHOOL.md: the skills school, {"drill_prob", "weights",
    # "levels", ...} (envs/skills_school.py).  None = before (and left out of
    # the config / its sha256).
    school: Any = None


@dataclass(frozen=True)
class PPOHyperparameters:
    """Mirrors :class:`training.ppo.PPOConfig` (same defaults)."""

    n_envs: int = 8
    rollout_steps: int = 256
    hidden_sizes: tuple[int, ...] = (256, 256)
    # V10 (2026-12-16): a separate critic network (empty = the value head on the
    # shared trunk, every earlier run; left out of the config while empty)
    critic_hidden_sizes: tuple[int, ...] = ()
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
    # How the running observation normaliser is updated after each rollout:
    #   "raw"               - with the raw observations (standard);
    #   "legacy_normalised" - with the already-normalised observations, which is
    #                         what scripts/run_training_v2.py does (the cycle-4
    #                         checkpoint's stats are near mean 0 / std 1 because
    #                         of it); use for exact equivalence with that trainer;
    #   "frozen"            - never updated (recommended when fine-tuning).
    normaliser_update: str = "raw"
    # P0 (GSB-RESEARCH-RECOMMENDATIONS section 5):
    #   advantage_normalisation: per-minibatch (A - mean) / std ("37 details");
    #   reward_scaling: divide rewards by the running std of the discounted
    #     return (VecNormalize-style, floor reward_scaling_min_std, safety clip
    #     +-reward_scaling_clip), so the +-12 goal does not dominate the value loss;
    #   value_clip_enabled: PPO value clipping is off (Andrychowicz et al. 2021:
    #     no benefit; with raw +-12 returns a 0.2 clip froze the critic).
    advantage_normalisation: str = "minibatch"
    reward_scaling: str = "return_std"
    reward_scaling_clip: float = 50.0       # safety net only (see training/rollout.ReturnScaler)
    reward_scaling_min_std: float = 0.1
    value_clip_enabled: bool = False

    def to_ppo_config(self, seed: int):
        from training.ppo import PPOConfig

        return PPOConfig(
            n_envs=self.n_envs,
            rollout_steps=self.rollout_steps,
            hidden_sizes=tuple(self.hidden_sizes),
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            clip_ratio=self.clip_ratio,
            value_clip=self.value_clip,
            entropy_coef=self.entropy_coef,
            value_coef=self.value_coef,
            learning_rate=self.learning_rate,
            final_learning_rate=self.final_learning_rate,
            max_grad_norm=self.max_grad_norm,
            update_epochs=self.update_epochs,
            minibatch_size=self.minibatch_size,
            normalise_observations=self.normalise_observations,
            seed=seed,
        )


@dataclass(frozen=True)
class RewardConfig:
    """Reward V3 options (rewards/v3.py)."""

    # "potential": potential-based possession shaping (not farmable);
    # "legacy": +0.01/step while holding possession (farmable, C9); "off".
    hold_mode: str = "potential"
    hold_potential: float = 0.3
    # True only to reproduce pre-2026-12-08 runs (the broken cm/s gate, C8).
    shot_proxy_legacy_units: bool = False
    # +0.5 when a jump / double jump / dodge is followed by a useful touch
    # (rewards/v2.py).  0 removes the incentive to jump before every touch
    # (the live jump spam, GSB-PHYSICS-PROBE.md); 0.5 = all earlier runs.
    manoeuvre_scale: float = 0.5
    # rewards/v2.py defence term (a block of a ball heading at the own goal,
    # 0 .. defence_scale).  1.5 = every run before 2026-12-11 (left out of the
    # config while 1.5, so older configs keep their sha256).
    defence_scale: float = 1.5
    # V9c (2026-12-12) Necto-style touch-height term (rewards/v3.py): an
    # airborne contact with the ball above 3 m pays up to touch_height, at most
    # touch_height_cap times per episode.  0 = off = every earlier run (left
    # out of the config while default, so older configs keep their sha256).
    touch_height: float = 0.0
    touch_height_cap: int = 5
    # 2026-12-15: shot_proxy aims with the ball's real flight (gravity + the
    # soft-cap drag) into the S.C. Field goal mouth instead of a straight line
    # to the goal centre (that paid shots that drop into the block below the
    # goal).  False = every earlier run (left out of the config while False).
    shot_proxy_ballistic: bool = False
    # V10 (2026-12-16): zero-sum shot shaping (an opponent shot at our goal costs
    # opponent_shot_scale x its quality); 0 = off (older runs unchanged)
    opponent_shot_scale: float = 0.0
    # V9l (2026-12-14, all left out while default so older configs keep their
    # sha256): the shot-proxy scale (1.0 = every earlier run); the touch-height
    # bonus only for an attacking aerial hit; the goal-side defence potential
    shot_proxy_scale: float = 1.0
    touch_height_attack: bool = False
    goalside_potential: float = 0.0
    # V9m: potential-based ball-position shaping (0 = off = every earlier run)
    ball_goal_potential: float = 0.0


@dataclass(frozen=True)
class LeagueRatios:
    """Sampling ratios of the opponent categories (renormalised over the
    categories that have at least one entry)."""

    latest: float = 0.0
    best: float = 0.0
    historical: float = 0.0
    scripted: float = 1.0
    # 2026-12-15 (user-approved): fixed champion checkpoints (league.champions),
    # never retired; 0 = the category is off (old configs keep their sha)
    champion: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {"latest": self.latest, "best": self.best,
                "historical": self.historical, "scripted": self.scripted,
                "champion": self.champion}


@dataclass(frozen=True)
class CurriculumStage:
    name: str
    start_fraction: float
    scripted_opponents: tuple[str, ...]
    ratios: LeagueRatios = LeagueRatios()


def _default_curriculum() -> tuple[CurriculumStage, ...]:
    return (
        CurriculumStage("warmup", 0.0, ("scripted", "chaser_weak", "chaser"),
                        LeagueRatios(latest=0.0, best=0.0, historical=0.0, scripted=1.0)),
        CurriculumStage("mixed", 0.3, ("chaser_weak", "chaser", "keeper"),
                        LeagueRatios(latest=0.2, best=0.1, historical=0.2, scripted=0.5)),
        CurriculumStage("league", 0.6, ("chaser", "chaser_strong", "keeper"),
                        LeagueRatios(latest=0.3, best=0.15, historical=0.2, scripted=0.35)),
    )


@dataclass(frozen=True)
class LeagueConfig:
    snapshot_every: int = 20
    max_snapshots: int = 20
    min_snapshot_gap: int = 10
    admission_min_eval_score: float | None = None
    include_init_policy: bool = True
    pfsp: bool = True
    pfsp_weighting: str = "hard"
    pfsp_exponent: float = 2.0
    win_rate_prior_games: float = 2.0
    snapshot_greedy: bool = False
    elo_k: float = 16.0
    # 2026-12-15: checkpoint paths of past champions kept in the league for good
    champions: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvalConfig:
    opponents: tuple[str, ...] = ("idle", "scripted", "chaser", "keeper")
    episodes_per_opponent: int = 6
    base_seed: int = 100_000
    episode_seconds: float = 30.0
    max_goals: int = 2
    eval_every: int = 20
    greedy: bool = True
    anchor_rating: float = 1000.0
    # Every seed is played once per colour ("paired"), so orange and blue are
    # compared on identical kickoffs.  The 'best' pointer (promotion) uses the
    # results of promotion_colour only: the live colour.
    colours: tuple[str, ...] = ("orange", "blue")
    paired: bool = True
    promotion_colour: str = "orange"


@dataclass(frozen=True)
class CheckpointConfig:
    checkpoint_every: int = 20
    keep_last: int = 5
    keep_every: int = 100


@dataclass(frozen=True)
class TrainConfig:
    schema_version: str = SCHEMA_VERSION
    run_name: str = "league"
    seed: int = 7
    iterations: int = 400
    # The horizon of the learning-rate and curriculum schedules.  0 means
    # ``iterations``; it is frozen when a run is created so extending a run on
    # resume does not change the schedule.
    schedule_iterations: int = 0
    init_from: str | None = None
    # Fine-tune: re-initialise the value head (its estimates belong to the old
    # reward scale / scoring) and start a fresh Adam.  Research section 10.5.
    init_reset_value_head: bool = True
    env: EnvConfig = EnvConfig()
    ppo: PPOHyperparameters = PPOHyperparameters()
    reward: RewardConfig = RewardConfig()
    league: LeagueConfig = LeagueConfig()
    curriculum: tuple[CurriculumStage, ...] = field(default_factory=_default_curriculum)
    eval: EvalConfig = EvalConfig()
    checkpoint: CheckpointConfig = CheckpointConfig()

    # ------------------------------------------------------------------
    @property
    def schedule_horizon(self) -> int:
        return int(self.schedule_iterations or self.iterations)

    def stage_for(self, iteration: int) -> CurriculumStage:
        fraction = iteration / max(1, self.schedule_horizon)
        stage = self.curriculum[0]
        for s in self.curriculum:
            if fraction >= s.start_fraction:
                stage = s
        return stage

    def learning_rate_at(self, iteration: int) -> float:
        p = self.ppo
        frac = min(1.0, iteration / max(1, self.schedule_horizon))
        return p.learning_rate + (p.final_learning_rate - p.learning_rate) * frac

    def frozen_schedule(self) -> "TrainConfig":
        """The config with ``schedule_iterations`` made explicit."""
        return replace(self, schedule_iterations=self.schedule_horizon)

    # ------------------------------------------------------------------
    def warnings(self) -> list[str]:
        out: list[str] = []
        if self.env.arena == "scfield":
            out.append(
                "On S.C. Field the scripted bots rarely score through the elevated "
                "goal (implementation doc: only chaser_strong scored, 2/12); "
                "defensive pressure from scripted opponents is weak."
            )
        if self.init_from and self.ppo.normaliser_update != "frozen":
            out.append("fine-tuning with a normaliser that keeps updating: the parent's "
                       "observation statistics will drift (consider normaliser_update='frozen').")
        if self.env.orange_probability < 0.5:
            out.append("orange (the live colour) is the minority colour in training.")
        return out

    def validate(self) -> None:
        errors: list[str] = []
        e = errors.append
        if self.schema_version != SCHEMA_VERSION:
            e(f"schema_version must be {SCHEMA_VERSION!r}, got {self.schema_version!r}")
        if not self.run_name or any(c in self.run_name for c in '\\/:*?"<>| '):
            e("run_name must be non-empty and contain no path or shell characters")
        if self.iterations < 1:
            e("iterations must be >= 1")
        if self.schedule_iterations < 0:
            e("schedule_iterations must be >= 0")
        # env
        if self.env.arena not in KNOWN_ARENAS:
            e(f"env.arena must be one of {KNOWN_ARENAS}")
        if not (self.env.episode_seconds > 0 and math.isfinite(self.env.episode_seconds)):
            e("env.episode_seconds must be positive")
        if self.env.max_goals < 1:
            e("env.max_goals must be >= 1")
        if not (0.0 <= self.env.orange_probability <= 1.0):
            e("env.orange_probability must be in [0, 1]")
        if not (0.0 <= self.env.physics_randomization <= 1.0):
            e("env.physics_randomization must be in [0, 1]")
        if not (0.0 <= self.env.obs_noise <= 5.0):
            e("env.obs_noise must be in [0, 5]")
        if not (0 <= self.env.act_delay_max_steps <= 6):
            e("env.act_delay_max_steps must be in [0, 6]")
        if not (0 <= self.env.obs_delay_min_steps <= self.env.obs_delay_max_steps):
            e("env.obs_delay_min_steps must be in [0, obs_delay_max_steps]")
        if not (0 <= self.env.act_delay_min_steps <= self.env.act_delay_max_steps):
            e("env.act_delay_min_steps must be in [0, act_delay_max_steps]")
        if not (0.0 <= self.env.decision_jitter <= 1.0):
            e("env.decision_jitter must be in [0, 1]")
        # ppo
        p = self.ppo
        if p.n_envs < 1:
            e("ppo.n_envs must be >= 1")
        if p.rollout_steps < 1:
            e("ppo.rollout_steps must be >= 1")
        if not p.hidden_sizes or any(int(h) < 1 for h in p.hidden_sizes):
            e("ppo.hidden_sizes must be a non-empty list of positive ints")
        if not (0.0 < p.gamma <= 1.0):
            e("ppo.gamma must be in (0, 1]")
        if not (0.0 <= p.gae_lambda <= 1.0):
            e("ppo.gae_lambda must be in [0, 1]")
        for name in ("clip_ratio", "value_clip", "learning_rate", "final_learning_rate"):
            if not getattr(p, name) > 0:
                e(f"ppo.{name} must be > 0")
        for name in ("entropy_coef", "value_coef", "max_grad_norm"):
            if getattr(p, name) < 0:
                e(f"ppo.{name} must be >= 0")
        if p.update_epochs < 1:
            e("ppo.update_epochs must be >= 1")
        if p.advantage_normalisation not in ADVANTAGE_NORMALISATION:
            e(f"ppo.advantage_normalisation must be one of {ADVANTAGE_NORMALISATION}")
        if p.reward_scaling not in REWARD_SCALING:
            e(f"ppo.reward_scaling must be one of {REWARD_SCALING}")
        if not p.reward_scaling_clip > 0:
            e("ppo.reward_scaling_clip must be > 0")
        if not p.reward_scaling_min_std > 0:
            e("ppo.reward_scaling_min_std must be > 0")
        if p.normaliser_update not in NORMALISER_UPDATES:
            e(f"ppo.normaliser_update must be one of {NORMALISER_UPDATES}")
        if p.minibatch_size < 8:
            e("ppo.minibatch_size must be >= 8")
        if p.minibatch_size > p.n_envs * p.rollout_steps:
            e("ppo.minibatch_size must be <= n_envs * rollout_steps")
        # league
        lg = self.league
        if lg.snapshot_every < 1:
            e("league.snapshot_every must be >= 1")
        if lg.max_snapshots < 1:
            e("league.max_snapshots must be >= 1")
        if lg.min_snapshot_gap < 0:
            e("league.min_snapshot_gap must be >= 0")
        if lg.pfsp_weighting not in PFSP_WEIGHTINGS:
            e(f"league.pfsp_weighting must be one of {PFSP_WEIGHTINGS}")
        if lg.pfsp_exponent <= 0:
            e("league.pfsp_exponent must be > 0")
        if lg.win_rate_prior_games < 0:
            e("league.win_rate_prior_games must be >= 0")
        rw = self.reward
        if rw.hold_mode not in HOLD_MODES:
            e(f"reward.hold_mode must be one of {HOLD_MODES}")
        if rw.hold_potential < 0:
            e("reward.hold_potential must be >= 0")
        if lg.elo_k <= 0:
            e("league.elo_k must be > 0")
        # curriculum
        if not self.curriculum:
            e("curriculum must have at least one stage")
        else:
            if self.curriculum[0].start_fraction != 0.0:
                e("the first curriculum stage must start at fraction 0.0")
            prev = -1.0
            names = set()
            for st in self.curriculum:
                if st.name in names:
                    e(f"duplicate curriculum stage name {st.name!r}")
                names.add(st.name)
                if not (0.0 <= st.start_fraction < 1.0):
                    e(f"stage {st.name!r}: start_fraction must be in [0, 1)")
                if st.start_fraction <= prev:
                    e("curriculum start_fraction values must be strictly increasing")
                prev = st.start_fraction
                bad = [k for k in st.scripted_opponents if k not in SCRIPTED_KINDS]
                if bad:
                    e(f"stage {st.name!r}: unknown scripted opponents {bad}")
                r = st.ratios
                vals = (r.latest, r.best, r.historical, r.scripted, r.champion)
                if any(v < 0 or not math.isfinite(v) for v in vals) or sum(vals) <= 0:
                    e(f"stage {st.name!r}: ratios must be >= 0 and sum to > 0")
                if r.scripted > 0 and not st.scripted_opponents:
                    e(f"stage {st.name!r}: scripted ratio > 0 needs scripted_opponents")
                if r.scripted == 0 and not st.scripted_opponents:
                    # A stage with no scripted fallback needs snapshots that may
                    # not exist yet; the league then falls back to nothing.
                    e(f"stage {st.name!r}: scripted_opponents must not be empty "
                      "(they are the fallback while the league has no snapshots)")
        # eval
        ev = self.eval
        if not ev.opponents:
            e("eval.opponents must not be empty")
        bad = [k for k in ev.opponents if k not in SCRIPTED_KINDS and not str(k).startswith("ckpt:")]
        if bad:
            e(f"eval.opponents: unknown {bad}")
        if ev.episodes_per_opponent < 1:
            e("eval.episodes_per_opponent must be >= 1")
        if ev.episode_seconds <= 0:
            e("eval.episode_seconds must be > 0")
        if ev.max_goals < 1:
            e("eval.max_goals must be >= 1")
        if ev.eval_every < 1:
            e("eval.eval_every must be >= 1")
        if not ev.colours or any(t not in TEAMS for t in ev.colours) or len(set(ev.colours)) != len(ev.colours):
            e(f"eval.colours must be distinct values from {TEAMS}")
        if ev.promotion_colour not in ev.colours:
            e("eval.promotion_colour must be one of eval.colours")
        if self.env.start_scenarios is not None:
            known = {"defence", "open", "aerial", "save_air", "save_ramp", "attack_high", "attack_ramp"}
            for name, weight in self.env.start_scenarios:
                if name not in known:
                    e(f"env.start_scenarios: unknown scenario {name!r}")
            if sum(w for _, w in self.env.start_scenarios) <= 0.0:
                e("env.start_scenarios: the weights must not all be 0")
        # checkpoints
        c = self.checkpoint
        if c.checkpoint_every < 1:
            e("checkpoint.checkpoint_every must be >= 1")
        if c.keep_last < 1:
            e("checkpoint.keep_last must be >= 1")
        if c.keep_every < 0:
            e("checkpoint.keep_every must be >= 0")
        if errors:
            raise ConfigError(errors)

    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return _to_jsonable(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    def sha256(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainConfig":
        errors: list[str] = []
        if not isinstance(data, dict):
            raise ConfigError(["the configuration must be a JSON object"])
        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ConfigError([f"schema_version must be {SCHEMA_VERSION!r}, got {version!r}"])
        cfg = _from_dict(cls, data, "", errors)
        if errors:
            raise ConfigError(errors)
        cfg.validate()
        return cfg

    @classmethod
    def from_json(cls, text: str) -> "TrainConfig":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigError([f"not valid JSON: {exc}"]) from exc
        return cls.from_dict(data)


# ----------------------------------------------------------------------
# (de)serialisation helpers
# ----------------------------------------------------------------------
def _to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj):
        return {f.name: _to_jsonable(getattr(obj, f.name)) for f in fields(obj)
                if not (f.name in _OMIT_WHEN_DEFAULT
                        and getattr(obj, f.name) == _OMIT_WHEN_DEFAULT[f.name])}
    if isinstance(obj, (tuple, list)):
        return [_to_jsonable(v) for v in obj]
    return obj


_SECTION_TYPES: dict[str, Any] = {
    "env": EnvConfig,
    "ppo": PPOHyperparameters,
    "league": LeagueConfig,
    "eval": EvalConfig,
    "checkpoint": CheckpointConfig,
    "ratios": LeagueRatios,
    "reward": RewardConfig,
}

#: optional fields added later: left out while unset, so older configs keep their sha256
def _bad_school(value: Any) -> Any:
    raise ValueError("expected an object")


_OMIT_WHEN_DEFAULT = {"start_scenarios": None, "absolute_ground": False, "defence_scale": 1.5,
                      "school": None, "touch_height": 0.0, "touch_height_cap": 5,
                      "shot_proxy_scale": 1.0, "touch_height_attack": False, "goalside_potential": 0.0,
                      "ball_goal_potential": 0.0, "obs_delay_min_steps": 0, "act_delay_min_steps": 0,
                      "game_rules": False, "champion": 0.0, "champions": (),
                      "shot_proxy_ballistic": False, "opponent_shot_scale": 0.0, "critic_hidden_sizes": ()}

_TUPLE_FIELDS = {"colours", "hidden_sizes", "critic_hidden_sizes", "scripted_opponents", "opponents", "champions"}


def _coerce(name: str, value: Any, default: Any, where: str, errors: list[str]) -> Any:
    if name in _TUPLE_FIELDS:
        if not isinstance(value, (list, tuple)):
            errors.append(f"{where}{name}: expected a list")
            return default
        if name in ("hidden_sizes", "critic_hidden_sizes"):
            if not all(isinstance(v, int) and not isinstance(v, bool) for v in value):
                errors.append(f"{where}{name}: expected a list of ints")
                return default
        elif not all(isinstance(v, str) for v in value):
            errors.append(f"{where}{name}: expected a list of strings")
            return default
        return tuple(value)
    if isinstance(default, bool):
        if not isinstance(value, bool):
            errors.append(f"{where}{name}: expected a bool")
            return default
        return value
    if isinstance(default, int) and not isinstance(default, bool):
        if isinstance(value, bool) or not isinstance(value, int):
            errors.append(f"{where}{name}: expected an int")
            return default
        return value
    if isinstance(default, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"{where}{name}: expected a number")
            return default
        return float(value)
    if name == "school":
        if value is None:
            return None
        from envs.skills_school import normalise_school

        try:
            return normalise_school(value) if isinstance(value, dict) else _bad_school(value)
        except ValueError as exc:
            errors.append(f"{where}{name}: {exc}")
            return default
    if name == "start_scenarios":
        if value is None:
            return None
        if (isinstance(value, (list, tuple)) and value
                and all(isinstance(v, (list, tuple)) and len(v) == 2 for v in value)):
            value = {str(k): v for k, v in value}   # the saved form: [[name, weight], ...]
        if (isinstance(value, dict) and value and all(isinstance(k, str) for k in value)
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0
                        for v in value.values())):
            return tuple((k, float(v)) for k, v in value.items())
        errors.append(f"{where}{name}: expected an object of name -> weight >= 0")
        return default
    if default is None or isinstance(default, str):
        # optional str / float fields
        if name == "admission_min_eval_score":
            if value is None or (isinstance(value, (int, float)) and not isinstance(value, bool)):
                return None if value is None else float(value)
        elif value is None and name == "init_from":
            return None
        elif isinstance(value, str):
            return value
        errors.append(f"{where}{name}: unexpected type {type(value).__name__}")
        return default
    return value


def _from_dict(cls: Any, data: dict[str, Any], where: str, errors: list[str]) -> Any:
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data) - set(known))
    for key in unknown:
        errors.append(f"{where}{key}: unknown key")
    default = cls() if cls is not CurriculumStage else None
    kwargs: dict[str, Any] = {}
    for name, f in known.items():
        if name not in data:
            if default is None:
                if name == "ratios":
                    continue
                errors.append(f"{where}{name}: missing")
            continue
        value = data[name]
        if name == "curriculum":
            if not isinstance(value, list):
                errors.append(f"{where}curriculum: expected a list")
                continue
            stages = []
            for i, item in enumerate(value):
                if not isinstance(item, dict):
                    errors.append(f"{where}curriculum[{i}]: expected an object")
                    continue
                stages.append(_from_dict(CurriculumStage, item, f"{where}curriculum[{i}].", errors))
            kwargs[name] = tuple(stages)
        elif name in _SECTION_TYPES:
            if not isinstance(value, dict):
                errors.append(f"{where}{name}: expected an object")
                continue
            kwargs[name] = _from_dict(_SECTION_TYPES[name], value, f"{where}{name}.", errors)
        elif cls is CurriculumStage:
            if name == "name":
                kwargs[name] = str(value)
            elif name == "start_fraction":
                kwargs[name] = _coerce(name, value, 0.0, where, errors)
            else:
                kwargs[name] = _coerce(name, value, (), where, errors)
        else:
            kwargs[name] = _coerce(name, value, getattr(default, name), where, errors)
    try:
        return cls(**kwargs)
    except TypeError as exc:
        errors.append(f"{where}: {exc}")
        return cls() if cls is not CurriculumStage else CurriculumStage("invalid", 0.0, ())


def save_config(config: TrainConfig, path: Path) -> None:
    """Write the config as JSON.  Refuses to overwrite an existing file."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(config.to_json() + "\n", encoding="utf-8")
    import os

    os.replace(tmp, path)


def load_config(path: Path) -> TrainConfig:
    return TrainConfig.from_json(Path(path).read_text(encoding="utf-8"))


def default_config(**overrides: Any) -> TrainConfig:
    cfg = replace(TrainConfig(), **overrides) if overrides else TrainConfig()
    cfg.validate()
    return cfg


__all__ = [
    "SCHEMA_VERSION",
    "ConfigError",
    "EnvConfig",
    "PPOHyperparameters",
    "LeagueRatios",
    "RewardConfig",
    "LIVE_COLOUR",
    "CurriculumStage",
    "LeagueConfig",
    "EvalConfig",
    "CheckpointConfig",
    "TrainConfig",
    "save_config",
    "load_config",
    "default_config",
    "asdict",
]
