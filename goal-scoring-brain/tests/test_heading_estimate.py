"""The windowed car-heading estimate (GSB-HEADING-ESTIMATE.md)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from live.bridge import ObservationBridge  # noqa: E402
from live.model_contract import resolve_heading_mode  # noqa: E402


def _headings(mode: str, positions: list[tuple[float, float]], dt: float = 1 / 30) -> list[float]:
    bridge = ObservationBridge("orange", heading_mode=mode)
    return [bridge._update_heading(p, i * dt) if mode == "window" else None for i, p in enumerate(positions)]


def test_default_mode_is_the_old_contract():
    assert ObservationBridge().heading_mode == ObservationBridge.HEADING_VELOCITY


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        ObservationBridge(heading_mode="nope")


def test_window_heading_ignores_detection_jitter():
    rng = np.random.default_rng(0)
    # driving left (-X) at 900 cm/s with 12 cm of position noise per frame
    positions = [(-30.0 * i + rng.normal(0, 12), 30.0 + rng.normal(0, 12)) for i in range(90)]
    hs = _headings("window", positions)[10:]
    errors = [abs((h - math.pi + math.pi) % (2 * math.pi) - math.pi) for h in hs]
    assert np.median(errors) < math.radians(15)
    assert max(errors) < math.radians(60)


def test_window_heading_is_held_while_the_car_stands_still():
    bridge = ObservationBridge("blue", heading_mode="window")
    for i in range(10):
        bridge._update_heading((30.0 * i, 0.0), i / 30)
    for i in range(10, 30):
        h = bridge._update_heading((270.0, 0.0), i / 30)
    assert h == pytest.approx(0.0, abs=1e-9)
    bridge2 = ObservationBridge("blue", heading_mode="window")
    for i in range(10):
        bridge2._update_heading((-30.0 * i, 0.0), i / 30)
    for i in range(10, 30):
        h2 = bridge2._update_heading((-270.0, 0.0), i / 30)
    assert abs(abs(h2) - math.pi) < 1e-6  # still facing -X, not reset to 0


def test_window_heading_survives_a_missing_car():
    bridge = ObservationBridge("blue", heading_mode="window")
    for i in range(10):
        bridge._update_heading((0.0, 30.0 * i), i / 30)
    assert bridge._update_heading(None, 0.4) == pytest.approx(math.pi / 2)


def test_reset_clears_the_window_heading():
    bridge = ObservationBridge("blue", heading_mode="window")
    for i in range(10):
        bridge._update_heading((0.0, 30.0 * i), i / 30)
    bridge.reset()
    assert bridge._heading == 0.0 and bridge._heading_hist == []


def test_heading_mode_comes_from_training_config(tmp_path):
    ckpt = tmp_path / "checkpoints" / "policy.npz"
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"")
    assert resolve_heading_mode(ckpt)[0] == "velocity"
    (tmp_path / "training_config.json").write_text(json.dumps({"args": {"episode_seconds": "30"}}))
    assert resolve_heading_mode(ckpt)[0] == "velocity"
    (tmp_path / "training_config.json").write_text(json.dumps({"args": {"heading_mode": "window"}}))
    assert resolve_heading_mode(ckpt)[0] == "window"


def test_screen_env_switches_both_bridges():
    from envs.screen_env import ScreenEnv

    env = ScreenEnv(arena="scfield", team="orange", opponent="chaser", episode_seconds=2.0, max_goals=1)
    env.set_heading_mode("window")
    env.reset(seed=1)
    assert env.bridge.heading_mode == "window"
    env.observation_for(env.opponent_team)
    assert env._opponent_observation_bridge.heading_mode == "window"
    with pytest.raises(ValueError):
        env.set_heading_mode("nope")


def test_the_deployed_model_runs_with_the_window_heading():
    from live.launcher_config import DEFAULT_CHECKPOINT

    assert resolve_heading_mode(Path(DEFAULT_CHECKPOINT))[0] == "window"


def test_window_velocity_is_smoother_than_the_frame_difference():
    rng = np.random.default_rng(1)
    pos = [(900.0 * i / 30 + rng.normal(0, 12), 30.0 + rng.normal(0, 12)) for i in range(60)]
    out = {}
    for mode in ("frame", "window"):
        b = ObservationBridge("blue", velocity_mode=mode)
        out[mode] = np.array([b._velocity("car", p, i / 30) for i, p in enumerate(pos)][10:])
    err = {m: np.median(np.hypot(v[:, 0] - 900.0, v[:, 1])) for m, v in out.items()}
    assert err["window"] < err["frame"] / 2


def test_velocity_mode_defaults_to_frame_and_is_validated(tmp_path):
    from live.model_contract import resolve_velocity_mode

    assert ObservationBridge().velocity_mode == "frame"
    with pytest.raises(ValueError):
        ObservationBridge(velocity_mode="nope")
    ckpt = tmp_path / "checkpoints" / "p.npz"
    ckpt.parent.mkdir()
    assert resolve_velocity_mode(ckpt)[0] == "frame"
    (tmp_path / "training_config.json").write_text(json.dumps({"args": {"velocity_mode": "window"}}))
    assert resolve_velocity_mode(ckpt)[0] == "window"


def test_the_deployed_model_keeps_the_frame_velocity():
    from live.launcher_config import DEFAULT_CHECKPOINT
    from live.model_contract import resolve_velocity_mode

    assert resolve_velocity_mode(Path(DEFAULT_CHECKPOINT))[0] == "frame"


def test_live_time_features_wrap_at_the_training_horizon():
    from live.model_contract import TIME_FEATURE_POLICY

    assert "modulo the training episode horizon" in TIME_FEATURE_POLICY
    src = (ROOT / "live" / "policy_runner.py").read_text(encoding="utf-8")
    assert "elapsed_s=(elapsed_s % horizon_s) if horizon_s else elapsed_s" in src


def test_live_shadow_follows_the_training_contract():
    src = (ROOT / "live" / "policy_runner.py").read_text(encoding="utf-8")
    assert "action, now_s, bool(action[1]), bool(action[2])" in src
    assert "self.observation_bridge.shadow.reset()" in src
    sim = (ROOT / "envs" / "screen_env.py").read_text(encoding="utf-8")
    assert "bool(values[1]),\n                bool(values[2])," in sim
