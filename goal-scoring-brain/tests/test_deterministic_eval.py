"""evaluation/deterministic_eval.py: repeatable evaluation, metrics and CLI safety."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from evaluation.deterministic_eval import (
    CheckpointAgent,
    EvalProtocol,
    RandomAgent,
    UntrainedAgent,
    evaluate,
    main,
    make_agent,
    summarise,
)
from project_paths import PROJECT_ROOT
from training.checkpoints import sha256_file

CKPT = PROJECT_ROOT / "models" / "cycle4_v2.npz"
CKPT_SHA256 = "8ed01707a35bdef583a9b3f45c37fc5c8af494f9de7ca5c215a9fb13a6bed642"
TINY = EvalProtocol(arena="scfield", opponents=("idle", "chaser"), episodes_per_opponent=2,
                    base_seed=77, episode_seconds=2.0, max_goals=2)


def test_protocol_seeds_and_teams_are_fixed():
    assert TINY.seeds() == [77, 78]
    d = TINY.as_dict()
    assert d["seeds"] == [77, 78] and d["opponents"] == ["idle", "chaser"]
    result = evaluate(RandomAgent(0), TINY)
    assert [(r["opponent"], r["team"], r["seed"]) for r in result["rows"]] == [
        ("idle", "blue", 77), ("idle", "orange", 78), ("chaser", "blue", 77), ("chaser", "orange", 78)]


@pytest.mark.parametrize("factory", [lambda: RandomAgent(3), lambda: UntrainedAgent(1, (16, 16))])
def test_same_seed_gives_identical_results(factory):
    first = evaluate(factory(), TINY)
    second = evaluate(factory(), TINY)
    assert first["rows"] == second["rows"]
    assert first["digest"] == second["digest"]
    assert first["overall"] == second["overall"]
    # the same agent object evaluated twice is also repeatable (per-episode reseeding)
    agent = factory()
    assert evaluate(agent, TINY)["digest"] == evaluate(agent, TINY)["digest"]


def test_different_seeds_change_the_episodes():
    a = evaluate(RandomAgent(0), TINY)
    b = evaluate(RandomAgent(0), EvalProtocol(**{**TINY.__dict__, "base_seed": 500}))
    assert a["digest"] != b["digest"]


def test_metrics_are_present_and_consistent():
    result = evaluate(RandomAgent(1), TINY)
    for row in result["rows"]:
        assert row["outcome"] in {"win", "draw", "loss"}
        assert 0.0 <= row["time_own_half_frac"] <= 1.0
        assert 0.0 <= row["ball_above_goal_floor_frac"] <= 1.0
        assert row["steps"] == 60 or row["terminated_reason"] == "goal"
        for key in ("goals_for", "goals_against", "shots_executed", "touches", "saves"):
            assert row[key] >= 0
        assert row["shots_successful"] <= row["shots_executed"] <= row["shots_attempted"]
        assert row["goal_events_for"] == sum(row[f"goals_for_last_touch_{w}"] for w in ("agent", "opponent", "both", "none"))
        assert row["goal_events_against"] == sum(
            row[f"goals_against_last_touch_{w}"] for w in ("agent", "opponent", "both", "none"))
    o = result["overall"]
    assert o["episodes"] == 4 and o["wins"] + o["draws"] + o["losses"] == 4
    assert set(result["by_opponent"]) == {"idle", "chaser"}
    assert result["agent"]["type"] == "random_uniform"
    assert result["timing"]["env_steps"] == sum(r["steps"] for r in result["rows"])


def test_summarise_counts_and_interval():
    rows = [
        {"outcome": o, "goals_for": gf, "goals_against": ga, "own_goals": 0,
         **{f"goals_{a}_last_touch_{w}": 0 for a in ("for", "against") for w in ("agent", "opponent", "both", "none")}, "shots_attempted": 0,
         "shots_executed": 0, "shots_successful": 0, "touches": 1, "saves": 0,
         "defence_reward_events": 0, "steps": 10, "time_own_half_frac": 0.5,
         "ball_own_half_frac": 0.5, "ball_above_goal_floor_frac": 0.0, "max_ball_height_cm": 100.0,
         "reward_sum": 0.0}
        for o, gf, ga in (("win", 2, 0), ("win", 1, 0), ("draw", 0, 0), ("loss", 0, 1))
    ]
    s = summarise(rows)
    assert (s["wins"], s["draws"], s["losses"]) == (2, 1, 1)
    assert s["win_rate"] == 0.5 and s["score_rate"] == 0.625
    assert s["goals_for"] == 3 and s["goal_diff_per_episode"] == 0.5
    lo, hi = s["win_rate_ci95"]
    assert lo < 0.5 < hi


def test_checkpoint_agent_is_deterministic_and_read_only():
    if not CKPT.is_file():
        pytest.skip("deployed checkpoint not present")
    assert sha256_file(CKPT) == CKPT_SHA256
    proto = EvalProtocol(arena="scfield", opponents=("keeper",), episodes_per_opponent=1,
                         base_seed=5, episode_seconds=2.0)
    a = evaluate(CheckpointAgent(CKPT), proto)
    b = evaluate(make_agent(str(CKPT)), proto)
    assert a["digest"] == b["digest"]
    assert a["agent"]["sha256"] == CKPT_SHA256 and a["agent"]["obs_dim"] == 52
    assert sha256_file(CKPT) == CKPT_SHA256


def test_cli_writes_json_and_refuses_overwrite_and_protected_dirs(tmp_path: Path):
    out = tmp_path / "res" / "r.json"
    args = ["--agent", "random:2", "--opponents", "idle", "--episodes", "1",
            "--episode-seconds", "1.0", "--output", str(out)]
    assert main(args) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema"] == "gsb.deterministic_eval.v1" and payload["overall"]["episodes"] == 1
    before = out.read_bytes()
    assert main(args) == 2
    assert out.read_bytes() == before
    from training.checkpoints import CheckpointError

    target = PROJECT_ROOT / "training_artifacts_v2_cycle4" / "should_not_exist.json"
    with pytest.raises(CheckpointError):
        main(["--agent", "random", "--episodes", "1", "--output", str(target)])
    assert not target.exists()
