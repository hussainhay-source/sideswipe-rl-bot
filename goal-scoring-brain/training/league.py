"""Opponent pool / self-play league.

The league holds two kinds of entries:

* **scripted** - a rule-based bot from :mod:`training.opponents`
  (``idle``, ``scripted``, ``chaser_weak``, ``chaser``, ``chaser_strong``,
  ``keeper``);
* **policy** - a frozen snapshot of the learner (a checkpoint file on disk,
  identified by its sha256), or the policy the run was initialised from.

Sampling
--------
Each draw first picks a *category* with the configured ratios
(``latest`` / ``best`` / ``historical`` / ``scripted``), renormalised over the
categories that currently have at least one eligible entry, then picks an
entry inside the category:

* ``latest``      - the most recently admitted snapshot;
* ``best``        - the snapshot with the highest league Elo
                    ("best historical"); ties go to the newer snapshot;
* ``historical``  - any active snapshot (including the init policy);
* ``scripted``    - a bot from the current curriculum stage's list.

Inside ``historical`` and ``scripted`` the pick is uniform, or PFSP-weighted
(prioritised fictitious self-play) by the learner's win rate ``p`` against
the entry: ``hard`` -> ``(1-p)^exponent`` (focus on opponents the learner
loses to), ``variance`` -> ``p(1-p)`` (focus on even matches), ``uniform``.

Bookkeeping
-----------
``record_result(entry_id, outcome)`` stores the learner's result
(``win`` / ``draw`` / ``loss``) and updates an online Elo table in which the
learner is the player ``"learner"``.  Win rates use a prior of
``prior_games`` draws so unplayed entries sit at 0.5.

Admission
---------
``admit_snapshot`` refuses a duplicate checkpoint (same sha256), a snapshot
closer than ``min_snapshot_gap`` iterations to the previous one, and - when
``min_eval_score`` is set - a snapshot without an evaluation score or below
it.  When the pool is full the oldest snapshot that is neither the latest,
the best nor the init policy is *retired* (kept with its statistics, never
sampled again; the file itself is not touched).

Determinism: all randomness comes from one ``numpy.random.Generator``
seeded at construction; its state is part of :meth:`state_dict`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping

import numpy as np

from training.rating import EloTable, outcome_score

CATEGORIES = ("latest", "best", "historical", "scripted", "champion")
LEARNER = "learner"
SCRIPTED_KINDS = ("idle", "none", "scripted", "chaser_weak", "chaser", "chaser_strong", "keeper",
                  "expert", "game_expert", "game_intermediate", "game_novice")


@dataclass
class OpponentEntry:
    entry_id: str
    kind: str                         # "scripted" | "policy"
    scripted_kind: str | None = None
    checkpoint: str | None = None
    sha256: str | None = None
    iteration: int | None = None
    source: str = "scripted"          # "scripted" | "snapshot" | "init"
    eval_score: float | None = None
    games: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    times_sampled: int = 0
    active: bool = True

    def win_rate(self, prior_games: float = 2.0) -> float:
        """The learner's (prior-smoothed) score against this entry."""
        return (self.wins + 0.5 * self.draws + 0.5 * prior_games) / (self.games + prior_games) if (
            self.games + prior_games
        ) > 0 else 0.5


@dataclass
class League:
    seed: int = 0
    max_snapshots: int = 20
    min_snapshot_gap: int = 0
    min_eval_score: float | None = None
    pfsp: bool = True
    pfsp_weighting: str = "hard"
    pfsp_exponent: float = 2.0
    prior_games: float = 2.0
    elo_k: float = 16.0
    entries: dict[str, OpponentEntry] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.pfsp_weighting not in ("hard", "variance", "uniform"):
            raise ValueError(f"unknown pfsp_weighting {self.pfsp_weighting!r}")
        self.rng = np.random.default_rng(self.seed)
        self.elo = EloTable(initial=1000.0, k=self.elo_k)
        self.history: list[dict[str, Any]] = []   # admission / retirement log

    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, league_cfg: Any, seed: int) -> "League":
        return cls(
            seed=seed,
            max_snapshots=league_cfg.max_snapshots,
            min_snapshot_gap=league_cfg.min_snapshot_gap,
            min_eval_score=league_cfg.admission_min_eval_score,
            pfsp=league_cfg.pfsp,
            pfsp_weighting=league_cfg.pfsp_weighting,
            pfsp_exponent=league_cfg.pfsp_exponent,
            prior_games=league_cfg.win_rate_prior_games,
            elo_k=league_cfg.elo_k,
        )

    # -- membership -----------------------------------------------------
    def add_scripted(self, kind: str) -> str:
        kind = str(kind).lower()
        if kind not in SCRIPTED_KINDS:
            raise ValueError(f"unknown scripted opponent {kind!r}")
        entry_id = f"scripted:{kind}"
        if entry_id not in self.entries:
            self.entries[entry_id] = OpponentEntry(entry_id, "scripted", scripted_kind=kind)
            self.order.append(entry_id)
        return entry_id

    def snapshots(self, active_only: bool = True) -> list[OpponentEntry]:
        return [
            self.entries[i] for i in self.order
            if self.entries[i].kind == "policy" and (self.entries[i].active or not active_only)
        ]

    def admit_snapshot(
        self,
        checkpoint: str,
        iteration: int,
        sha256: str,
        eval_score: float | None = None,
        source: str = "snapshot",
    ) -> tuple[bool, str]:
        """Try to add a frozen policy.  Returns (admitted, reason)."""
        if source not in ("snapshot", "init", "champion"):
            raise ValueError("source must be 'snapshot', 'init' or 'champion'")
        for e in self.entries.values():
            if e.kind == "policy" and e.sha256 == sha256:
                return self._log(False, f"duplicate checkpoint (same sha256 as {e.entry_id})", iteration)
        regular = [e for e in self.snapshots(active_only=False) if e.source == "snapshot"]
        if source == "snapshot":
            if regular:
                last = max(int(e.iteration or 0) for e in regular)
                if iteration - last < self.min_snapshot_gap:
                    return self._log(
                        False, f"too close to the previous snapshot ({iteration - last} < {self.min_snapshot_gap})",
                        iteration,
                    )
            if self.min_eval_score is not None:
                if eval_score is None:
                    return self._log(False, "no evaluation score (min_eval_score is set)", iteration)
                if eval_score < self.min_eval_score:
                    return self._log(
                        False, f"eval score {eval_score:.3f} < min {self.min_eval_score:.3f}", iteration
                    )
        entry_id = ("init" if source == "init" else f"champ:{int(iteration):06d}" if source == "champion"
                    else f"snap:{int(iteration):06d}")
        if entry_id in self.entries:
            return self._log(False, f"entry {entry_id} already exists", iteration)
        entry = OpponentEntry(
            entry_id, "policy", checkpoint=str(checkpoint), sha256=sha256,
            iteration=int(iteration), source=source, eval_score=eval_score,
        )
        self.entries[entry_id] = entry
        self.order.append(entry_id)
        # A new snapshot starts at the learner's current rating.
        self.elo.ratings[entry_id] = self.elo.rating(LEARNER)
        self._enforce_capacity()
        return self._log(True, "admitted", iteration, entry_id)

    def _enforce_capacity(self) -> None:
        while True:
            active = [e for e in self.snapshots() if e.source == "snapshot"]
            if len(active) <= self.max_snapshots:
                return
            keep = {self.latest_id(), self.best_id()}
            victims = [e for e in active if e.entry_id not in keep]
            if not victims:
                return
            victim = min(victims, key=lambda e: int(e.iteration or 0))
            victim.active = False
            self.history.append({"event": "retired", "entry_id": victim.entry_id,
                                 "reason": "max_snapshots"})

    def _log(self, ok: bool, reason: str, iteration: int, entry_id: str | None = None) -> tuple[bool, str]:
        self.history.append({"event": "admitted" if ok else "rejected", "iteration": int(iteration),
                             "entry_id": entry_id, "reason": reason})
        return ok, reason

    # -- selection ------------------------------------------------------
    def latest_id(self) -> str | None:
        snaps = [e for e in self.snapshots() if e.source == "snapshot"]
        if not snaps:
            return None
        return max(snaps, key=lambda e: int(e.iteration or 0)).entry_id

    def best_id(self) -> str | None:
        snaps = [e for e in self.snapshots() if e.source != "champion"]
        if not snaps:
            return None
        return max(snaps, key=lambda e: (self.elo.rating(e.entry_id), int(e.iteration or 0))).entry_id

    def pfsp_weight(self, entry: OpponentEntry) -> float:
        if not self.pfsp or self.pfsp_weighting == "uniform":
            return 1.0
        p = entry.win_rate(self.prior_games)
        if self.pfsp_weighting == "hard":
            w = (1.0 - p) ** self.pfsp_exponent
        else:
            w = p * (1.0 - p)
        return max(float(w), 1e-3)

    def category_members(self, category: str, scripted_pool: Iterable[str]) -> list[str]:
        if category == "latest":
            i = self.latest_id()
            return [i] if i else []
        if category == "best":
            i = self.best_id()
            return [i] if i else []
        if category == "historical":
            return [e.entry_id for e in self.snapshots() if e.source != "champion"]
        if category == "champion":
            return [e.entry_id for e in self.snapshots() if e.source == "champion"]
        if category == "scripted":
            return [self.add_scripted(k) for k in scripted_pool]
        raise ValueError(f"unknown category {category!r}")

    def sample(
        self,
        n: int,
        ratios: Mapping[str, float] | Any,
        scripted_pool: Iterable[str],
    ) -> list[str]:
        """Draw ``n`` opponent entry ids (deterministic given the state)."""
        if hasattr(ratios, "as_dict"):
            ratios = ratios.as_dict()
        scripted_pool = tuple(scripted_pool)
        members = {c: self.category_members(c, scripted_pool) for c in CATEGORIES}
        weights = np.asarray(
            [float(ratios.get(c, 0.0)) if members[c] else 0.0 for c in CATEGORIES], dtype=np.float64
        )
        if weights.sum() <= 0:
            # Nothing eligible in the requested categories: fall back to the
            # scripted pool so training never stalls.
            if not members["scripted"]:
                raise RuntimeError("the league has no eligible opponent")
            weights = np.asarray([1.0 if c == "scripted" else 0.0 for c in CATEGORIES])
        weights = weights / weights.sum()
        out: list[str] = []
        for _ in range(int(n)):
            c = CATEGORIES[int(self.rng.choice(len(CATEGORIES), p=weights))]
            ids = members[c]
            if len(ids) == 1:
                pick = ids[0]
            else:
                w = np.asarray([self.pfsp_weight(self.entries[i]) for i in ids], dtype=np.float64)
                pick = ids[int(self.rng.choice(len(ids), p=w / w.sum()))]
            self.entries[pick].times_sampled += 1
            out.append(pick)
        return out

    # -- bookkeeping ----------------------------------------------------
    def record_result(self, entry_id: str, outcome: str) -> None:
        entry = self.entries[entry_id]
        score = outcome_score(outcome)
        entry.games += 1
        if outcome == "win":
            entry.wins += 1
        elif outcome == "draw":
            entry.draws += 1
        else:
            entry.losses += 1
        self.elo.update(LEARNER, entry_id, score)

    def summary(self) -> dict[str, Any]:
        return {
            "learner_elo": round(self.elo.rating(LEARNER), 2),
            "latest": self.latest_id(),
            "best": self.best_id(),
            "entries": {
                i: {
                    "games": e.games, "wins": e.wins, "draws": e.draws, "losses": e.losses,
                    "win_rate": round(e.win_rate(self.prior_games), 4),
                    "elo": round(self.elo.rating(i), 2),
                    "sampled": e.times_sampled, "active": e.active,
                }
                for i, e in ((i, self.entries[i]) for i in self.order)
            },
        }

    def protected_checkpoints(self) -> list[str]:
        """Checkpoint paths the league still needs (active snapshots)."""
        return [e.checkpoint for e in self.snapshots() if e.checkpoint]

    # -- persistence ----------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        return {
            "schema": "gsb.train_league.league.v1",
            "params": {
                "seed": self.seed, "max_snapshots": self.max_snapshots,
                "min_snapshot_gap": self.min_snapshot_gap, "min_eval_score": self.min_eval_score,
                "pfsp": self.pfsp, "pfsp_weighting": self.pfsp_weighting,
                "pfsp_exponent": self.pfsp_exponent, "prior_games": self.prior_games,
                "elo_k": self.elo_k,
            },
            "entries": [asdict(self.entries[i]) for i in self.order],
            "rng_state": self.rng.bit_generator.state,
            "elo": self.elo.state_dict(),
            "history": list(self.history),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "League":
        if state.get("schema") != "gsb.train_league.league.v1":
            raise ValueError("unknown league state schema")
        league = cls(**state["params"])
        for raw in state["entries"]:
            e = OpponentEntry(**raw)
            league.entries[e.entry_id] = e
            league.order.append(e.entry_id)
        league.rng.bit_generator.state = state["rng_state"]
        league.elo = EloTable.from_state_dict(state["elo"])
        league.history = list(state.get("history", []))
        return league


__all__ = ["CATEGORIES", "LEARNER", "OpponentEntry", "League"]
