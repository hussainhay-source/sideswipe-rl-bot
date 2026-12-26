from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from integrations.physics_adapter import PhysicsAdapter
from project_paths import VENDOR_ROOT


def test_adapter_reset_and_step_return_standard_gym_surface():
    adapter = PhysicsAdapter(arena="basic", team="orange", opponent="scripted", episode_seconds=2.0)
    obs, info = adapter.reset(seed=107)
    assert obs.shape == adapter.observation_space.shape
    assert adapter.observation_space.contains(obs)
    assert info["agent_team"] == "orange"
    assert info["raw_state"]["schema"] == "gsb.raw_state.v1"

    obs, reward, terminated, truncated, info = adapter.step([2, 0, 0])
    assert adapter.observation_space.contains(obs)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert info["raw_state"]["match"]["step"] == 1


def test_raw_state_is_complete_and_json_safe():
    adapter = PhysicsAdapter(arena="longfield", team="blue", opponent="none", episode_seconds=2.0)
    adapter.reset(seed=109)
    state = adapter.raw_state()
    json.dumps(state)
    assert state["units"]["length"] == "cm"
    assert state["arena"]["key"] == "longfield"
    assert state["arena"]["half_width_cm"] == adapter.env.half_width
    assert state["ball"]["radius_cm"] == 150.0
    assert set(state["cars"]) == {"blue", "orange"}
    assert state["cars"]["orange"]["angle_rad"] == pytest.approx(3.14159265)
    assert state["cars"]["orange"]["physics_body_angle_rad"] == pytest.approx(0.0)
    assert state["match"]["agent_team"] == "blue"
    assert state["engine"]["fixed_timestep_hz"] == pytest.approx(30.0, abs=1e-3)
    assert len(state["engine"]["physics_json_sha256"]) == 64


def test_adapter_reports_capabilities_and_limitations_without_replica_claim():
    caps = PhysicsAdapter.capabilities()
    limits = PhysicsAdapter.limitations()
    assert caps["arenas"] == ["basic", "longfield"]
    assert caps["teams"] == ["blue", "orange"]
    assert caps["action_space"] == "MultiDiscrete([3,2,2])"
    assert caps["action_count"] == 12
    assert caps["observation_dimension"] >= 42
    assert limits["not_100_percent_game_replica"] is True
    assert limits["unavailable"]
    assert limits["approximations"]


def test_adapter_physics_hash_matches_vendor_file():
    adapter = PhysicsAdapter(episode_seconds=1.0)
    adapter.reset(seed=113)
    expected = hashlib.sha256((VENDOR_ROOT / "physics.json").read_bytes()).hexdigest()
    assert adapter.raw_state()["engine"]["physics_json_sha256"] == expected


def test_adapter_rejects_unknown_configuration():
    from envs.match_env import MatchEnv

    with pytest.raises(ValueError):
        PhysicsAdapter(team="purple", opponent="none", episode_seconds=1.0)
    with pytest.raises(ValueError):
        MatchEnv(team="blue", opponent_team="blue", opponent="none", episode_seconds=1.0)
