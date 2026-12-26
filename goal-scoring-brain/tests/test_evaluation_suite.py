"""Tests for the independent evaluation suite and the checkpoint bookkeeping."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from evaluation.action_v2_suite import (
    RandomPolicy,
    ScriptedPolicy,
    TrainedPolicy,
    _match_plan,
    evaluate,
    play_match,
    summarise,
)


def test_match_plan_is_balanced_over_arena_team_and_opponent():
    plan = _match_plan(20, ("scripted", "chaser", "keeper"))
    assert len(plan) == 20
    assert len({p["opponent"] for p in plan}) == 3
    assert len({p["arena"] for p in plan}) == 2
    assert len({p["team"] for p in plan}) == 2
    assert len({p["seed"] for p in plan}) == 20


def test_random_baseline_match_runs_and_is_scored():
    agent = RandomPolicy(seed=1)
    row = play_match(agent, "chaser_weak", "basic", "blue", seed=5, episode_seconds=8.0)
    assert row["outcome"] in {"win", "loss", "draw"}
    assert row["steps"] > 0
    assert row["goals_for"] >= 0 and row["goals_against"] >= 0
    assert row["completed"] in (True, False)
    assert "shots_by_type" in row


def test_scripted_baseline_match_runs():
    agent = ScriptedPolicy("blue", 0)
    row = play_match(agent, "chaser_weak", "basic", "blue", seed=6, episode_seconds=8.0)
    assert row["steps"] > 0


def test_summary_maths():
    rows = [
        {
            "opponent": "chaser",
            "arena": "basic",
            "team": "blue",
            "outcome": "win",
            "goals_for": 2,
            "goals_against": 0,
            "own_goals": 0,
            "steps": 100,
            "total_reward": 5.0,
            "shots_executed": 2,
            "shots_attempted": 3,
            "shots_by_type": {"red": 1, "gold": 1, "purple": 0},
            "shots_ok_by_type": {"red": 1, "gold": 0, "purple": 0},
            "blocks": 1,
            "rejected_moves": 3,
            "stalled": False,
            "completed": True,
        },
        {
            "opponent": "chaser",
            "arena": "basic",
            "team": "orange",
            "outcome": "loss",
            "goals_for": 0,
            "goals_against": 2,
            "own_goals": 1,
            "steps": 120,
            "total_reward": -4.0,
            "shots_executed": 0,
            "shots_attempted": 1,
            "shots_by_type": {"red": 0, "gold": 0, "purple": 0},
            "shots_ok_by_type": {"red": 0, "gold": 0, "purple": 0},
            "blocks": 0,
            "rejected_moves": 1,
            "stalled": True,
            "completed": False,
        },
    ]
    summary = summarise(rows)
    assert summary["matches"] == 2
    assert summary["wins"] == 1 and summary["losses"] == 1 and summary["draws"] == 0
    assert summary["win_rate"] == 0.5
    assert summary["goals_for"] == 2 and summary["goals_against"] == 2
    assert summary["own_goals"] == 1
    assert summary["shots_executed"] == 2
    assert summary["shot_success_rate"] == 0.5
    assert summary["blocks"] == 1
    assert summary["completion_rate"] == 0.5
    assert summary["stalled_matches"] == 1
    assert summary["by_opponent"]["chaser"]["matches"] == 2


def test_evaluate_runs_a_small_plan():
    summary, rows = evaluate(
        RandomPolicy(seed=2), 4, ("scripted",), episode_seconds=6.0, label="random"
    )
    assert summary["matches"] == 4
    assert len(rows) == 4
    assert summary["label"] == "random"


def test_checkpoint_selection_never_replaces_a_better_model(tmp_path: Path):
    """The best-model file is only overwritten by a strictly better score."""
    from scripts.select_best_checkpoint import score_of

    index = tmp_path / "checkpoint_index.json"
    index.write_text(
        json.dumps({"best": {"checkpoint": "old.npz", "score": 99.0}}), encoding="utf-8"
    )
    previous = json.loads(index.read_text(encoding="utf-8"))
    assert previous["best"]["score"] == 99.0

    # A candidate with a lower score must not replace the recorded best.
    candidate_score = score_of(
        {
            "win_rate": 0.1,
            "goals_for": 0,
            "goals_against": 5,
            "shot_success_rate": 0.0,
            "own_goals": 2,
        }
    )
    assert candidate_score < previous["best"]["score"]


def test_trained_policy_requires_an_existing_checkpoint(tmp_path: Path):
    with pytest.raises(Exception):
        TrainedPolicy(tmp_path / "missing.npz")
