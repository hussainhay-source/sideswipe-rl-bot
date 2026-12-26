"""S6 - model input semantics: the start-up contract, the time-feature
horizon (I-21), capture-time velocities (I-22) and what-ran metrics (I-25).

Fakes only: no BlueStacks, no game, no real input.  The configured Cycle 4
checkpoint and its training_config.json are only READ.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live import model_contract as mc  # noqa: E402
from live import safe_control as sc  # noqa: E402
from live.bridge import ObservationBridge, hud_from_objects  # noqa: E402
from live.calibration_state import CalibrationLimits  # noqa: E402
from live.launcher_config import EXPECTED_SHA256, load_config  # noqa: E402
from live.orientation import FieldOrientation  # noqa: E402
from observations.v2 import ObservationV2  # noqa: E402
from observations.v3 import KEEP_FIELDS  # noqa: E402
from test_orientation import BALL, CAR_PLUS_X, REF1, REF2, RIGHT, S2_TEST_LIMITS, Rig  # noqa: E402

LAYOUT = ObservationV2().layout
ELAPSED, REMAINING = LAYOUT.index("elapsed_frac"), LAYOUT.index("remaining_frac")
CYCLE4 = Path(load_config().checkpoint_path)
CAL_LIMITS = CalibrationLimits(min_genuine_samples=3, sample_window_s=1.0, max_scale_spread_frac=0.05,
                               ref_timeout_s=5.0)  # TEST values only


@pytest.fixture(autouse=True)
def _no_real_backend(monkeypatch):
    def refuse(self, *a, **k):
        raise AssertionError("the real Win32 backend must never be constructed in tests")

    monkeypatch.setattr(sc.Win32InputBackend, "__init__", refuse)


def _tiny(path: Path, obs_dim: int = 52, nvec=(3, 2, 2, 5)) -> Path:
    from training.ppo import Adam, FactorisedCategoricalPolicy, PPOConfig, RunningNormaliser, save_checkpoint

    rng = np.random.default_rng(5)
    policy = FactorisedCategoricalPolicy(obs_dim, tuple(nvec), (8,), rng)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(path, policy, Adam(policy.params, 3e-4), RunningNormaliser(obs_dim), PPOConfig(seed=5),
                    {"iteration": 1})
    return path


def _run_dir(tmp_path: Path, *, episode_seconds="30.0", obs_dim=52, nvec=(3, 2, 2, 5), name="run") -> Path:
    ckpt = _tiny(tmp_path / name / "checkpoints" / "tiny.npz", obs_dim, nvec)
    (tmp_path / name / "training_config.json").write_text(json.dumps(
        {"args": {"episode_seconds": episode_seconds}, "obs_dim": obs_dim, "action_nvec": list(nvec)}),
        encoding="utf-8")
    return ckpt


# ---------------------------------------------------------------------------
# the contract
# ---------------------------------------------------------------------------
def test_the_kept_field_layout_is_pinned():
    assert len(KEEP_FIELDS) == mc.LIVE_OBS_DIM == 52
    assert mc.kept_fields_fingerprint() == mc.V3_KEPT_FIELDS_SHA256
    assert "elapsed_frac" in KEEP_FIELDS and "remaining_frac" in KEEP_FIELDS  # I-21 inputs the policy sees


def test_the_configured_cycle4_checkpoint_satisfies_the_live_contract():
    from training.ppo import load_checkpoint

    policy, *_ = load_checkpoint(CYCLE4, np.random.default_rng(0))
    report, problems = mc.check_model_contract(policy, CYCLE4, expected_sha256=EXPECTED_SHA256,
                                               require_live_contract=True)
    assert problems == []
    # the deployed model's own training_config.json says what it was trained with
    # (52 plain inputs, or 116 with the memory features; 30 s or 120 s horizon)
    deployed_cfg, _ = mc.training_config_for(CYCLE4)
    want_dim = int(deployed_cfg["obs_dim"])
    assert want_dim in (52, 116)
    assert report["checkpoint_sha256"] == EXPECTED_SHA256 and report["obs_dim"] == want_dim
    assert report["action_dims"] == [3, 2, 2, 5] and report["training_obs_dim"] == want_dim
    assert report["kept_fields_sha256"] == mc.V3_KEPT_FIELDS_SHA256
    horizon, source, hp = mc.resolve_observation_horizon(CYCLE4)
    assert horizon == float(deployed_cfg["args"]["episode_seconds"])
    assert hp == [] and source.startswith("training_config:")


def test_contract_violations(tmp_path, monkeypatch):
    ok = _run_dir(tmp_path)
    policy = SimpleNamespace(obs_dim=52, action_dims=(3, 2, 2, 5), hidden_sizes=(8,))
    assert mc.check_model_contract(policy, ok)[1] == []
    assert "checkpoint_sha256:mismatch" in mc.check_model_contract(policy, ok, expected_sha256="0" * 64)[1]
    assert "checkpoint:missing" in mc.check_model_contract(policy, tmp_path / "nope.npz")[1]
    wide = SimpleNamespace(obs_dim=73, action_dims=(3, 2, 2, 9), hidden_sizes=(8,))
    problems = mc.check_model_contract(wide, ok, require_live_contract=True)[1]
    assert "obs_dim:73_differs_from_training:52" in problems
    assert "obs_dim:73_is_not_the_live_contract_52" in problems
    assert any(p.startswith("action_dims:[3, 2, 2, 9]_are_not") for p in problems)
    monkeypatch.setattr(mc, "KEEP_FIELDS", tuple(reversed(KEEP_FIELDS)))
    monkeypatch.setattr(mc, "kept_fields_fingerprint",
                        lambda fields=None: mc.hashlib.sha256("x".encode()).hexdigest())
    assert "kept_fields:layout_differs_from_training" in mc.check_model_contract(policy, ok)[1]


@pytest.mark.parametrize("override, expected, problem", [
    (None, 30.0, None), (12.5, 12.5, None), (0, None, "observation_horizon_s:must_be_positive:0"),
    ("x", None, "observation_horizon_s:must_be_positive:'x'"), (float("nan"), None, "observation_horizon_s"),
])
def test_horizon_resolution(tmp_path, override, expected, problem):
    ckpt = _run_dir(tmp_path)
    horizon, _source, problems = mc.resolve_observation_horizon(ckpt, override)
    assert horizon == expected
    assert (problem is None and problems == []) or any(p.startswith(problem) for p in problems)


def test_horizon_unknown_or_broken_training_config(tmp_path):
    bare = _tiny(tmp_path / "bare" / "tiny.npz")
    assert mc.resolve_observation_horizon(bare) == (None, "unknown", [])
    broken = _run_dir(tmp_path, episode_seconds="-1", name="broken")
    horizon, _s, problems = mc.resolve_observation_horizon(broken)
    assert horizon is None and problems == ["training_config:episode_seconds_missing_or_invalid"]


# ---------------------------------------------------------------------------
# I-21: the time features over the training horizon
# ---------------------------------------------------------------------------
def _time_features(max_steps, elapsed_s):
    bridge = ObservationBridge("orange")
    objects = [SimpleNamespace(class_name=n, bbox=b) for n, b in (("ref1", REF1), ("ref2", REF2), ("ball", BALL))]
    obs, _d = bridge.build(ball_px=(200.0, 300.0), car_px=(240.0, 380.0), opponent_px=(40.0, 360.0),
                           ball_bbox=BALL, car_bbox=CAR_PLUS_X, hud=hud_from_objects(objects), now_s=1.0,
                           frame_height=519, elapsed_s=elapsed_s, max_steps=max_steps)
    return float(obs[ELAPSED]), float(obs[REMAINING])


def test_the_old_launcher_horizon_said_the_match_was_always_ending():
    for elapsed in (0.5, 5.0, 25.0):
        assert _time_features(0, elapsed) == pytest.approx((1.0, 0.0))  # the I-21 defect


@pytest.mark.parametrize("elapsed, frac", [(0.0, 0.0), (7.5, 0.25), (15.0, 0.5), (29.0, 29 / 30), (45.0, 1.0)])
def test_the_training_horizon_gives_training_time_features(elapsed, frac):
    max_steps = int(round(30.0 * mc.BRIDGE_STEPS_PER_SECOND))
    e, r = _time_features(max_steps, elapsed)
    assert e == pytest.approx(frac, abs=1e-6) and r == pytest.approx(1.0 - frac, abs=1e-6)


def test_the_simulator_uses_the_same_time_semantics():
    """Training: elapsed = steps*DT, remaining = (max_steps - steps)*DT over a
    30 s episode (match_env), i.e. elapsed_frac = t / 30."""
    from envs.match_env import DT

    max_steps = max(1, int(round(30.0 / DT)))
    for steps in (0, max_steps // 4, max_steps // 2, max_steps):
        elapsed, remaining = steps * DT, max(0.0, (max_steps - steps) * DT)
        sim = elapsed / max(1e-6, elapsed + remaining)
        live, _ = _time_features(int(round(30.0 * mc.BRIDGE_STEPS_PER_SECOND)), elapsed)
        assert live == pytest.approx(sim, abs=2e-3)


# ---------------------------------------------------------------------------
# the runner
# ---------------------------------------------------------------------------
def _spy_build(runner, seen):
    original = runner.observation_bridge.build

    def build(**kw):
        seen.append(kw)
        return original(**kw)

    runner.observation_bridge.build = build


def test_a_run_uses_the_trained_horizon_and_records_what_ran(tmp_path):
    ckpt = _run_dir(tmp_path)
    rig = Rig(tmp_path, ckpt, orientation=None, max_frames=4)
    seen = []
    _spy_build(rig.runner, seen)
    metrics = rig.runner.run()
    assert not metrics.aborted, metrics.abort_reason
    tf = metrics.extra["time_features"]
    assert tf["horizon_s"] == 30.0 and tf["max_steps"] == 900 and tf["horizon_source"].startswith("training_config")
    assert seen and all(kw["max_steps"] == 900 for kw in seen)
    assert metrics.extra["obs_dim"] == 52 and metrics.extra["observation_built_dim"] == 73
    assert metrics.extra["checkpoint"] == str(ckpt)
    assert metrics.extra["checkpoint_sha256"] == mc.sha256_file(ckpt)
    assert metrics.extra["model_contract"]["problems"] == []


def test_an_explicit_horizon_overrides_the_training_config(tmp_path):
    ckpt = _run_dir(tmp_path)
    rig = Rig(tmp_path, ckpt, orientation=None, max_frames=2)
    rig.runner.config.observation_horizon_s = 60.0
    metrics = rig.runner.run()
    assert metrics.extra["time_features"]["max_steps"] == 1800


def test_without_a_known_horizon_a_fake_run_keeps_the_legacy_horizon(tmp_path):
    ckpt = _tiny(tmp_path / "bare" / "tiny.npz")
    rig = Rig(tmp_path, ckpt, orientation=None, max_frames=2)
    metrics = rig.runner.run()
    assert not metrics.aborted and metrics.extra["time_features"]["horizon_s"] is None


@pytest.mark.parametrize("setup, reason", [
    ("expected_mismatch", "model_contract_violation"),
    ("invalid_override", "observation_horizon_invalid"),
    ("training_mismatch", "model_contract_violation"),
])
def test_contract_or_horizon_problems_abort_any_run_before_anything_opens(tmp_path, setup, reason):
    ckpt = _run_dir(tmp_path)
    if setup == "training_mismatch":
        (ckpt.parent.parent / "training_config.json").write_text(json.dumps(
            {"args": {"episode_seconds": "30.0"}, "obs_dim": 60, "action_nvec": [3, 2, 2, 5]}), encoding="utf-8")
    rig = Rig(tmp_path, ckpt, orientation=None)
    if setup == "expected_mismatch":
        rig.runner.config.expected_checkpoint_sha256 = "0" * 64
    if setup == "invalid_override":
        rig.runner.config.observation_horizon_s = -5
    metrics = rig.runner.run()
    assert metrics.abort_reason == reason and rig.opened == [] and rig.backend.send_calls == 0


def _real_input_rig(tmp_path, ckpt):
    rig = Rig(tmp_path, ckpt, orientation=FieldOrientation(RIGHT, "orange", True), backend_none=True,
              limits=S2_TEST_LIMITS)
    rig.runner.factories.clock = None
    rig.runner.config.calibration_limits = CAL_LIMITS
    return rig


def test_real_input_needs_a_known_horizon(tmp_path):
    rig = _real_input_rig(tmp_path, _tiny(tmp_path / "bare" / "tiny.npz"))
    metrics = rig.runner.run()
    assert metrics.abort_reason == "observation_horizon_unknown" and rig.opened == []


def test_real_input_needs_the_live_model_contract(tmp_path):
    ckpt = _run_dir(tmp_path, obs_dim=73, nvec=(3, 2, 2, 5))
    rig = _real_input_rig(tmp_path, ckpt)
    metrics = rig.runner.run()
    assert metrics.abort_reason == "model_contract_violation" and rig.opened == []
    assert "obs_dim:73_is_not_the_live_contract_52" in metrics.extra["model_contract"]["problems"]


def test_the_real_capture_source_timestamps_drive_the_observation(tmp_path, monkeypatch):
    """I-22: with the real source (no S2 guard), now_s is the capture time."""
    ckpt = _run_dir(tmp_path)
    rig = Rig(tmp_path, ckpt, orientation=None, max_frames=4)
    stamps = []

    class StampedSource:
        def __init__(self):
            self.inner = rig.source()
            self.viewport = self.inner.viewport

        def open(self):
            self.inner.open()

        def read(self):
            pkt = self.inner.read()
            pkt.timestamp_s = time.perf_counter()  # stamped after the read, like bsc.capture
            stamps.append(pkt.timestamp_s)
            time.sleep(0.003)                         # processing happens later than the capture
            return pkt

        def close(self):
            pass

    bsc_pkg = types.ModuleType("bsc")
    bsc_pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "bsc", bsc_pkg)
    monkeypatch.setitem(sys.modules, "bsc.capture", SimpleNamespace(PrintWindowSource=StampedSource))
    rig.runner.factories.source = None
    seen = []
    _spy_build(rig.runner, seen)
    metrics = rig.runner.run()
    assert not metrics.aborted, metrics.abort_reason
    assert [kw["now_s"] for kw in seen] == stamps[: len(seen)]
    assert all(kw["elapsed_s"] >= 0.0 for kw in seen)


def test_the_launcher_passes_the_expected_checkpoint_hash():
    text = (ROOT / "live" / "launcher.py").read_text(encoding="utf-8")
    assert "expected_checkpoint_sha256=EXPECTED_SHA256" in text
