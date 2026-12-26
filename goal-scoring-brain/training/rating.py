"""Elo-style ratings for checkpoints and league opponents.

Three tools, all deterministic and dependency-free:

* :class:`EloTable` - classic online Elo (used by the league to track the
  learner against each frozen opponent).  Anchored players keep a fixed
  rating.
* :func:`performance_rating` - the maximum-likelihood Elo of ONE player from
  its results against opponents of known rating.  A Bayesian-style prior of
  ``prior_games`` draws against the mean opponent keeps 0 % / 100 % finite.
  This is what ranks checkpoints from a deterministic evaluation.
* :func:`fit_bradley_terry` - an order-independent batch fit of every
  player's rating from a list of results (MM algorithm), anchored to one
  player.

Scores are from the first player's perspective: win 1, draw 0.5, loss 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

ELO_SCALE = 400.0


def expected_score(rating_a: float, rating_b: float, scale: float = ELO_SCALE) -> float:
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / scale))


def outcome_score(outcome: str) -> float:
    try:
        return {"win": 1.0, "draw": 0.5, "loss": 0.0}[outcome]
    except KeyError as exc:
        raise ValueError(f"unknown outcome {outcome!r}") from exc


class EloTable:
    def __init__(
        self,
        initial: float = 1000.0,
        k: float = 16.0,
        scale: float = ELO_SCALE,
        anchored: Mapping[str, float] | None = None,
    ):
        if k <= 0 or scale <= 0:
            raise ValueError("k and scale must be positive")
        self.initial = float(initial)
        self.k = float(k)
        self.scale = float(scale)
        self.anchored = dict(anchored or {})
        self.ratings: dict[str, float] = dict(self.anchored)
        self.games: dict[str, int] = {}

    def rating(self, name: str) -> float:
        return self.ratings.get(name, self.anchored.get(name, self.initial))

    def update(self, a: str, b: str, score_a: float) -> tuple[float, float]:
        if not 0.0 <= score_a <= 1.0:
            raise ValueError("score_a must be in [0, 1]")
        ra, rb = self.rating(a), self.rating(b)
        ea = expected_score(ra, rb, self.scale)
        delta = self.k * (score_a - ea)
        if a not in self.anchored:
            self.ratings[a] = ra + delta
        else:
            self.ratings[a] = ra
        if b not in self.anchored:
            self.ratings[b] = rb - delta
        else:
            self.ratings[b] = rb
        self.games[a] = self.games.get(a, 0) + 1
        self.games[b] = self.games.get(b, 0) + 1
        return self.ratings[a], self.ratings[b]

    def state_dict(self) -> dict[str, Any]:
        return {
            "initial": self.initial,
            "k": self.k,
            "scale": self.scale,
            "anchored": dict(self.anchored),
            "ratings": dict(self.ratings),
            "games": dict(self.games),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "EloTable":
        table = cls(state["initial"], state["k"], state["scale"], state.get("anchored"))
        table.ratings = {str(k): float(v) for k, v in state["ratings"].items()}
        table.games = {str(k): int(v) for k, v in state.get("games", {}).items()}
        return table


@dataclass(frozen=True)
class RatedResult:
    opponent_rating: float
    score: float          # summed score (wins + 0.5 draws)
    games: int


def performance_rating(
    results: Iterable[RatedResult],
    prior_games: float = 1.0,
    scale: float = ELO_SCALE,
    lo: float = -4000.0,
    hi: float = 6000.0,
) -> float:
    """MLE rating R such that sum E(R, r_i) * n_i == sum score_i (+ prior).

    The prior adds ``prior_games`` draws against the games-weighted mean
    opponent rating, which keeps the estimate finite for 0 % or 100 %.
    """
    rows = [r for r in results if r.games > 0]
    if not rows:
        raise ValueError("no games")
    total_games = sum(r.games for r in rows)
    mean_opp = sum(r.opponent_rating * r.games for r in rows) / total_games
    if prior_games > 0:
        rows.append(RatedResult(mean_opp, 0.5 * prior_games, 0))
    target = sum(r.score for r in rows)

    def expected(R: float) -> float:
        s = 0.0
        for r in rows:
            n = r.games if r.games > 0 else prior_games
            s += n * expected_score(R, r.opponent_rating, scale)
        return s

    a, b = lo, hi
    for _ in range(200):     # bisection: monotone, deterministic
        mid = 0.5 * (a + b)
        if expected(mid) < target:
            a = mid
        else:
            b = mid
    return 0.5 * (a + b)


def rating_from_eval(
    by_opponent: Mapping[str, Mapping[str, Any]],
    opponent_ratings: Mapping[str, float] | None = None,
    anchor_rating: float = 1000.0,
    prior_games: float = 1.0,
) -> dict[str, Any]:
    """Rate a checkpoint from a deterministic-eval ``by_opponent`` summary.

    Every opponent without an explicit rating gets ``anchor_rating``; with the
    default (all equal) the rating is a monotone function of the mean score,
    so it never claims more than the evaluation shows.
    """
    opponent_ratings = dict(opponent_ratings or {})
    rows = []
    games = 0
    score = 0.0
    for name in sorted(by_opponent):
        s = by_opponent[name]
        n = int(s["wins"]) + int(s["draws"]) + int(s["losses"])
        sc = float(s["wins"]) + 0.5 * float(s["draws"])
        rows.append(RatedResult(float(opponent_ratings.get(name, anchor_rating)), sc, n))
        games += n
        score += sc
    rating = performance_rating(rows, prior_games=prior_games)
    return {
        "rating": round(rating, 3),
        "games": games,
        "mean_score": score / games if games else 0.0,
        "anchor_rating": anchor_rating,
        "opponent_ratings": {k: float(opponent_ratings.get(k, anchor_rating)) for k in sorted(by_opponent)},
        "prior_games": prior_games,
        "method": "elo_performance_mle",
    }


def fit_bradley_terry(
    matches: Iterable[tuple[str, str, float]],
    anchor: tuple[str, float] | None = None,
    iterations: int = 500,
    prior_games: float = 1.0,
    scale: float = ELO_SCALE,
    tol: float = 1e-10,
) -> dict[str, float]:
    """Batch Bradley-Terry (Elo-scale) fit using the MM algorithm.

    ``prior_games`` virtual draws against a dummy average player regularise
    players that won or lost everything.  The ratings are shifted so the
    anchor (or, without one, the mean) sits at the given value / 1000.
    """
    wins: dict[str, float] = {}
    pair_games: dict[tuple[str, str], float] = {}
    players: list[str] = []
    for a, b, s in matches:
        if a == b:
            raise ValueError("a player cannot play itself")
        for p in (a, b):
            if p not in wins:
                wins[p] = 0.0
                players.append(p)
        wins[a] += float(s)
        wins[b] += 1.0 - float(s)
        key = (a, b) if a < b else (b, a)
        pair_games[key] = pair_games.get(key, 0.0) + 1.0
    if not players:
        return {}
    players.sort()
    dummy = "__prior__"
    strength = {p: 1.0 for p in players}
    strength[dummy] = 1.0
    if prior_games > 0:
        for p in players:
            wins[p] += 0.5 * prior_games
            key = (p, dummy)
            pair_games[key] = pair_games.get(key, 0.0) + prior_games
    neighbours: dict[str, list[tuple[str, float]]] = {p: [] for p in players + [dummy]}
    for (a, b), n in sorted(pair_games.items()):
        neighbours[a].append((b, n))
        neighbours[b].append((a, n))
    for _ in range(iterations):
        delta = 0.0
        new = dict(strength)
        for p in players:
            denom = sum(n / (strength[p] + strength[q]) for q, n in neighbours[p])
            if denom <= 0:
                continue
            new[p] = max(wins[p], 1e-12) / denom
            delta = max(delta, abs(math.log(new[p]) - math.log(strength[p])))
        strength = new
        if delta < tol:
            break
    ratings = {p: scale * math.log10(strength[p]) for p in players}
    if anchor is not None and anchor[0] in ratings:
        shift = anchor[1] - ratings[anchor[0]]
    else:
        base = anchor[1] if anchor is not None else 1000.0
        shift = base - sum(ratings.values()) / len(ratings)
    return {p: ratings[p] + shift for p in players}


__all__ = [
    "ELO_SCALE",
    "expected_score",
    "outcome_score",
    "EloTable",
    "RatedResult",
    "performance_rating",
    "rating_from_eval",
    "fit_bradley_terry",
]
