"""training/league.py and training/rating.py."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from training.league import League
from training.rating import (
    EloTable,
    RatedResult,
    expected_score,
    fit_bradley_terry,
    performance_rating,
    rating_from_eval,
)

POOL = ("chaser", "keeper", "scripted")
ALL = {"latest": 0.25, "best": 0.25, "historical": 0.25, "scripted": 0.25}


def _league(seed: int = 0, **kw) -> League:
    lg = League(seed=seed, **kw)
    for k in POOL:
        lg.add_scripted(k)
    return lg


def _with_snapshots(lg: League, n: int = 3) -> League:
    for i in range(1, n + 1):
        ok, reason = lg.admit_snapshot(f"/run/iter_{i * 10:06d}.npz", i * 10, f"sha{i}")
        assert ok, reason
    return lg


# ----------------------------------------------------------------------
# sampling
# ----------------------------------------------------------------------
def test_sampling_is_deterministic_for_a_seed():
    a = _with_snapshots(_league(seed=5)).sample(200, ALL, POOL)
    b = _with_snapshots(_league(seed=5)).sample(200, ALL, POOL)
    c = _with_snapshots(_league(seed=6)).sample(200, ALL, POOL)
    assert a == b
    assert a != c


def test_empty_categories_fall_back_to_scripted():
    lg = _league()
    draws = lg.sample(100, {"latest": 1.0, "best": 1.0, "historical": 1.0, "scripted": 0.0}, POOL)
    assert all(d.startswith("scripted:") for d in draws)
    assert set(draws) <= {f"scripted:{k}" for k in POOL}


def test_ratios_are_respected():
    lg = _with_snapshots(_league(seed=1, pfsp=False), 4)
    draws = lg.sample(4000, {"latest": 0.5, "best": 0.0, "historical": 0.0, "scripted": 0.5}, POOL)
    counts = Counter(draws)
    latest = lg.latest_id()
    assert latest == "snap:000040"
    assert abs(counts[latest] / 4000 - 0.5) < 0.04
    assert sum(v for k, v in counts.items() if k.startswith("scripted:")) == 4000 - counts[latest]


def test_scripted_pool_restricts_bots():
    lg = _league()
    draws = lg.sample(50, {"scripted": 1.0}, ("keeper",))
    assert set(draws) == {"scripted:keeper"}


def test_pfsp_hard_focuses_on_opponents_the_learner_loses_to():
    lg = _league(seed=3, pfsp=True, pfsp_weighting="hard", pfsp_exponent=2.0)
    for _ in range(30):
        lg.record_result("scripted:chaser", "loss")
        lg.record_result("scripted:keeper", "win")
        lg.record_result("scripted:scripted", "win")
    counts = Counter(lg.sample(3000, {"scripted": 1.0}, POOL))
    assert counts["scripted:chaser"] > 0.85 * 3000
    w_lose = lg.pfsp_weight(lg.entries["scripted:chaser"])
    w_win = lg.pfsp_weight(lg.entries["scripted:keeper"])
    assert w_lose > w_win >= 1e-3


def test_pfsp_variance_prefers_even_matches_and_uniform_is_flat():
    lg = _league(pfsp_weighting="variance")
    for _ in range(20):
        lg.record_result("scripted:chaser", "win")
        lg.record_result("scripted:keeper", "draw")
    assert lg.pfsp_weight(lg.entries["scripted:keeper"]) > lg.pfsp_weight(lg.entries["scripted:chaser"])
    flat = _league(pfsp_weighting="uniform")
    for _ in range(20):
        flat.record_result("scripted:chaser", "loss")
    assert flat.pfsp_weight(flat.entries["scripted:chaser"]) == flat.pfsp_weight(flat.entries["scripted:keeper"])
    with pytest.raises(ValueError):
        League(pfsp_weighting="nope")


# ----------------------------------------------------------------------
# bookkeeping
# ----------------------------------------------------------------------
def test_win_rate_bookkeeping_and_elo():
    lg = _league(prior_games=2.0)
    e = lg.entries["scripted:chaser"]
    assert e.win_rate(2.0) == 0.5
    for outcome in ("win", "win", "draw", "loss"):
        lg.record_result("scripted:chaser", outcome)
    assert (e.games, e.wins, e.draws, e.losses) == (4, 2, 1, 1)
    assert e.win_rate(2.0) == pytest.approx((2 + 0.5 + 1) / 6)
    # the learner scored 2.5 / 4 against an equal-rated entry: it gains Elo
    assert lg.elo.rating("learner") > 1000.0 > lg.elo.rating("scripted:chaser")
    with pytest.raises(ValueError):
        lg.record_result("scripted:chaser", "forfeit")
    with pytest.raises(ValueError):
        lg.add_scripted("terminator")


# ----------------------------------------------------------------------
# admission
# ----------------------------------------------------------------------
def test_admission_rules():
    lg = _league(min_snapshot_gap=10)
    assert lg.admit_snapshot("/r/a.npz", 10, "aaa")[0]
    ok, reason = lg.admit_snapshot("/r/b.npz", 15, "bbb")
    assert not ok and "too close" in reason
    ok, reason = lg.admit_snapshot("/r/c.npz", 30, "aaa")
    assert not ok and "duplicate" in reason
    assert lg.admit_snapshot("/r/d.npz", 20, "ddd")[0]
    gated = _league(min_eval_score=0.4)
    ok, reason = gated.admit_snapshot("/r/a.npz", 10, "a")
    assert not ok and "no evaluation score" in reason
    ok, reason = gated.admit_snapshot("/r/a.npz", 10, "a", eval_score=0.3)
    assert not ok and "< min" in reason
    assert gated.admit_snapshot("/r/a.npz", 10, "a", eval_score=0.5)[0]
    # the init policy bypasses the gap / score rules but not the duplicate rule
    assert gated.admit_snapshot("/ext/init.npz", 0, "init-sha", source="init")[0]
    assert "init" in gated.entries
    assert [h["event"] for h in gated.history].count("rejected") == 2


def test_capacity_retires_oldest_but_keeps_latest_best_and_init():
    lg = _league(max_snapshots=2)
    lg.admit_snapshot("/ext/init.npz", 0, "init", source="init")
    lg.admit_snapshot("/r/1.npz", 10, "s1")
    # make snapshot 10 the best by beating the learner with it
    for _ in range(10):
        lg.record_result("snap:000010", "loss")
    lg.admit_snapshot("/r/2.npz", 20, "s2")
    lg.admit_snapshot("/r/3.npz", 30, "s3")
    active = {e.entry_id for e in lg.snapshots()}
    assert active == {"init", "snap:000010", "snap:000030"}
    assert lg.entries["snap:000020"].active is False
    assert lg.best_id() == "snap:000010" and lg.latest_id() == "snap:000030"
    assert "/r/2.npz" not in lg.protected_checkpoints()
    assert "snap:000020" not in set(lg.sample(300, ALL, POOL))


def test_state_dict_roundtrip_through_json_continues_identically():
    lg = _with_snapshots(_league(seed=9))
    lg.sample(37, ALL, POOL)
    lg.record_result("snap:000010", "loss")
    state = json.loads(json.dumps(lg.state_dict()))
    clone = League.from_state_dict(state)
    assert clone.sample(100, ALL, POOL) == lg.sample(100, ALL, POOL)
    assert clone.summary() == lg.summary()


# ----------------------------------------------------------------------
# rating
# ----------------------------------------------------------------------
def test_elo_table_and_anchors():
    t = EloTable(k=32, anchored={"idle": 800.0})
    assert expected_score(1000, 1000) == 0.5
    a, b = t.update("x", "y", 1.0)
    assert a == pytest.approx(1016.0) and b == pytest.approx(984.0)
    t.update("x", "idle", 1.0)
    assert t.rating("idle") == 800.0
    clone = EloTable.from_state_dict(json.loads(json.dumps(t.state_dict())))
    assert clone.ratings == t.ratings
    with pytest.raises(ValueError):
        t.update("x", "y", 1.5)


def test_performance_rating_is_monotone_finite_and_centred():
    even = performance_rating([RatedResult(1000.0, 10.0, 20)])
    assert even == pytest.approx(1000.0, abs=1e-6)
    good = performance_rating([RatedResult(1000.0, 15.0, 20)])
    perfect = performance_rating([RatedResult(1000.0, 20.0, 20)])
    zero = performance_rating([RatedResult(1000.0, 0.0, 20)])
    assert zero < even < good < perfect < 2000
    assert zero > 0
    with pytest.raises(ValueError):
        performance_rating([])


def test_rating_from_eval_summary():
    by_opp = {"idle": {"wins": 4, "draws": 0, "losses": 0}, "chaser": {"wins": 0, "draws": 4, "losses": 0}}
    r = rating_from_eval(by_opp)
    assert r["games"] == 8 and r["mean_score"] == pytest.approx(0.75)
    assert r["rating"] > 1000
    weaker_idle = rating_from_eval(by_opp, opponent_ratings={"idle": 600.0})
    assert weaker_idle["rating"] < r["rating"]


def test_bradley_terry_orders_players_and_respects_anchor():
    matches = [("a", "b", 1.0)] * 8 + [("a", "b", 0.0)] * 2 + [("b", "c", 1.0)] * 8 + [("b", "c", 0.0)] * 2
    r = fit_bradley_terry(matches, anchor=("c", 1000.0))
    assert r["c"] == pytest.approx(1000.0)
    assert r["a"] > r["b"] > r["c"]
    assert fit_bradley_terry(list(reversed(matches)), anchor=("c", 1000.0)) == pytest.approx(r)
