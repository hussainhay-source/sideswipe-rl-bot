"""The S.C. Field calibration pipeline end to end: approval file -> loader ->
launcher config -> runner -> per-frame validation -> gate -> panel.

The operator's real approval file is only READ (its hash is checked before and
after).  Runner tests use the fake pipeline; no BlueStacks, no input.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import live.policy_runner as pr  # noqa: E402
from live import approval_workflow as aw  # noqa: E402
from live import approved_values as av  # noqa: E402
from live.bridge import ObservationBridge  # noqa: E402
from live.launcher_config import load_config  # noqa: E402
from live.orientation import FieldOrientation, orientation_from_config  # noqa: E402
from live.policy_runner import LiveMatchConfig  # noqa: E402
from live.run_status import Kind, build_panel  # noqa: E402
from live.scfield_calibration import ScFieldCalibration, ScFieldCalibrationParams, ScState  # noqa: E402
from test_orientation import RIGHT, S2_TEST_LIMITS, Rig, checkpoint  # noqa: E402,F401

REAL = av.APPROVED_VALUES_PATH
REC = ROOT / "live" / "calibration_evidence" / "run_20261205-233946_test.json"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def real_approval():
    if not REAL.is_file():
        pytest.skip("no operator approval file")
    before = _sha(REAL)
    a = av.load_approved_values()
    yield a, json.loads(REAL.read_text(encoding="utf-8"))
    assert _sha(REAL) == before, "the operator's approval file must never change"


# 1-5 the user's approval file ------------------------------------------------
def test_the_users_approval_loads_with_its_schema_and_field(real_approval):
    a, raw = real_approval
    assert a.ok, a.problems
    assert raw["schema"] == av.SCHEMA_V2 and raw["approved_by_operator"] is True
    assert a.approved_field == "scfield" and raw["field"] == "scfield"


def test_every_approved_value_reaches_the_runtime_config_unchanged(real_approval):
    a, raw = real_approval
    cfg = av.apply_to(LiveMatchConfig(field="scfield"), a)
    assert cfg.field == "scfield" and cfg.values_approved
    assert cfg.scfield_calibration.to_dict() == raw["scfield_calibration"]
    assert cfg.runtime_limits.to_dict() == raw["runtime_limits"]
    assert (cfg.orientation_evidence.kickoff_frames, cfg.orientation_evidence.kickoff_window_s) == (
        raw["orientation_evidence"]["kickoff_frames"], raw["orientation_evidence"]["kickoff_window_s"])
    cal = ScFieldCalibration(cfg.scfield_calibration, approved=True)
    assert cal.approved and cal.config_problems == [] and cal.spec.key == "scfield"


def test_the_saved_launcher_configuration_is_scfield_and_defends_right():
    if not (Path(__file__).resolve().parents[1] / "live" / "launcher_config.json").is_file():
        pytest.skip("no saved launcher configuration yet")
    cfg = load_config()
    o, problems = orientation_from_config(cfg, operator_confirmed=True)
    assert cfg.field == "scfield" and problems == []
    assert (o.screen_convention, o.sim_role, o.attack_dir, o.own_goal_side) == ("own_goal_right", "orange", -1.0, "right")


# 6-7 malformed approvals are refused ------------------------------------------
def test_a_missing_required_value_is_refused(real_approval, tmp_path):
    _a, raw = real_approval
    bad = json.loads(json.dumps(raw))
    del bad["scfield_calibration"]["beta_per_px"]
    p = tmp_path / "a.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    a = av.load_approved_values(p)
    assert not a.ok and any(x.startswith("scfield_calibration.beta_per_px") for x in a.problems)
    assert a.scfield_calibration is None and a.runtime_limits is None


def test_a_corrupted_approval_is_refused(real_approval, tmp_path):
    p = tmp_path / "a.json"
    p.write_text(REAL.read_text(encoding="utf-8")[:300], encoding="utf-8")   # truncated
    a = av.load_approved_values(p)
    assert not a.ok and a.problems[0].startswith("unreadable")


# 8-9 live validation of observations ----------------------------------------
@pytest.fixture(scope="module")
def rows():
    if not REC.is_file():
        pytest.skip("S.C. Field recording not present")
    return json.loads(REC.read_text(encoding="utf-8"))["metrics"]["extra"]["calibration_inputs"]["rows"]


def test_valid_observations_verify_with_the_approved_values(real_approval, rows):
    a, _raw = real_approval
    cal = ScFieldCalibration(a.scfield_calibration, approved=True)
    verified = 0
    for r in rows:
        cal.begin_frame(frame_index=r[0], timestamp_s=r[1], viewport=(r[2], r[3]))
        cal.update(detections=r[16] or [])
        if cal.valid:
            verified += 1
            assert cal.plausible(None) and cal.scale_cm_per_px > 0
    assert verified / len(rows) > 0.2


def test_invalid_observations_are_never_valid(real_approval, rows):
    a, _raw = real_approval
    cal = ScFieldCalibration(a.scfield_calibration, approved=True)
    r = next(r for r in rows if r[16])
    cal.begin_frame(frame_index=1, timestamp_s=1.0, viewport=(974, 700))              # another window shape
    cal.update(detections=r[16])
    assert cal.state == ScState.INVALID and not cal.valid
    cal2 = ScFieldCalibration(a.scfield_calibration, approved=True)
    cal2.begin_frame(frame_index=1, timestamp_s=1.0, viewport=(974, 548))
    cal2.update(detections=[])                                                          # nothing in view
    assert cal2.state == ScState.MISSING and not cal2.valid


# 10-14 the runner -----------------------------------------------------------------
class FakeVerified:
    """A calibration that is VERIFIED every frame (the S.C. Field interface)."""

    def __init__(self, params, *, approved, field_spec=None):
        self.params, self.approved, self.config_problems = params, approved, []
        self.spec = SimpleNamespace(half_width_cm=2129.4575, goal_back_cm=2638.167, ceiling_cm=2683.4106, key="scfield")
        self.failed, self.failure_reason, self.reset_this_frame = False, "", False
        self.ref_identity_ok, self.ref_identity_error = True, ""
        self.scale_cm_per_px, self.origin_x_px, self.ground_y_px, self.cm_per_diameter = 10.0, 140.0, 400.0, 286.0
        self.assessment = SimpleNamespace(state="VERIFIED", reason="test", frame_index=None, valid=True)
        self._i = None

    def begin_frame(self, *, frame_index, timestamp_s, viewport):
        self._i = int(frame_index)
        self.assessment = SimpleNamespace(state="VERIFIED", reason="test", frame_index=self._i, valid=True)

    def update(self, **kw):
        pass

    def valid_for(self, i):
        return int(i) == self._i

    horizontal_valid_for = valid_for

    @property
    def valid(self):
        return self._i is not None

    @staticmethod
    def world_x_cm(u):
        return (u - 140.0) * 10.0          # player (u 240) +1000 cm, opponent (u 40) -1000 cm

    def to_cm(self, px, py):
        return self.world_x_cm(px), max(0.0, (400.0 - py) * 10.0)

    def plausible(self, ball_cm):
        return True

    def summary(self):
        return {"model": "scfield_dolly", "params": "APPROVED", "state": "VERIFIED", "reason": "test",
                "scale_source": "scfield_dolly", "state_counts": {"VERIFIED": 1}, "frame_index": self._i}


def _scfield_rig(tmp_path, checkpoint, **kw):
    r = Rig(tmp_path, checkpoint, orientation=FieldOrientation(RIGHT, "orange", True), limits=S2_TEST_LIMITS, **kw)
    r.runner.config.field = "scfield"
    r.runner._field = "scfield"
    r.runner.observation_bridge = ObservationBridge("orange", field="scfield")
    r.runner.config.scfield_calibration = ScFieldCalibrationParams(**json.loads(REAL.read_text(encoding="utf-8"))[
        "scfield_calibration"]) if REAL.is_file() else None
    r.runner.config.values_approved = True
    r.runner.config.accept_untrained_field = True
    return r


def test_runner_uses_one_calibration_instance_for_bridge_gate_and_panel(tmp_path, checkpoint, real_approval):
    r = _scfield_rig(tmp_path, checkpoint, live_input=False, duration_s=0.2, max_frames=0)
    r.runner.run()
    cal = r.runner._scfield_calibration
    assert cal is r.runner.observation_bridge.calibration is r.runner._strict_calibration
    assert cal.approved and cal.params == r.runner.config.scfield_calibration
    snap = r.runner.status_snapshot()
    assert snap["calibration"]["params"] == "APPROVED" and snap["calibration"]["state"] == cal.state
    panel = build_panel(launcher_config=load_config(), live_config=r.runner.config, model_info={},
                        orientation_confirmed=True, snapshot=snap)
    expected = Kind.VERIFIED if cal.state == "VERIFIED" else Kind.CONFIGURED
    assert panel["calibration"].kind == expected and "APPROVED" in panel["calibration"].text


def test_runner_refuses_control_when_the_calibration_is_genuinely_invalid(tmp_path, checkpoint, real_approval):
    r = _scfield_rig(tmp_path, checkpoint, duration_s=0.3, max_frames=0)
    metrics = r.runner.run()                                 # the fake detections never verify the real model
    assert metrics.control_applies == 0 and r.backend.down == set()
    assert any(k.startswith("calibration_") for k in metrics.release_reasons)


def test_runner_controls_when_calibration_and_every_gate_pass(tmp_path, checkpoint, monkeypatch, real_approval):
    monkeypatch.setattr(pr, "ScFieldCalibration", FakeVerified)
    r = _scfield_rig(tmp_path, checkpoint, max_frames=6)
    metrics = r.runner.run()
    assert r.runner._orientation_monitor.confirmed
    assert metrics.control_applies == 6 and metrics.decisions >= 6
    assert metrics.extra["kickoff_mark"]["monitor"] is True
    assert r.backend.down == set()                            # released at the end


def test_without_an_f9_mark_there_is_no_control_and_the_panel_says_why(tmp_path, checkpoint, monkeypatch,
                                                                          real_approval):
    monkeypatch.setattr(pr, "ScFieldCalibration", FakeVerified)
    r = _scfield_rig(tmp_path, checkpoint, duration_s=0.3, max_frames=0, kickoff_mark=False)
    metrics = r.runner.run()
    assert metrics.control_applies == 0
    assert metrics.safety_gate_reasons.get("orientation_unverified", 0) > 0
    assert metrics.extra["kickoff_mark"]["f9_presses_seen"] == 0
    panel = build_panel(launcher_config=load_config(), live_config=r.runner.config, model_info={},
                        orientation_confirmed=True, snapshot=r.runner.status_snapshot())
    assert "no KICKOFF received yet" in panel["orientation"].text


def test_a_short_f9_press_in_the_loop_is_counted_and_marks_the_kickoff(tmp_path, checkpoint, monkeypatch,
                                                                       real_approval):
    monkeypatch.setattr(pr, "ScFieldCalibration", FakeVerified)
    presses = iter([False] * 3 + [True] + [False] * 1000)
    r = _scfield_rig(tmp_path, checkpoint, max_frames=4, kickoff_mark=False, kickoff_pressed=lambda: next(presses))
    metrics = r.runner.run()
    diag = metrics.extra["kickoff_mark"]
    assert diag["f9_presses_seen"] == 1 and diag["marked_at_loop_s"] is not None
    assert metrics.control_applies == 4


@pytest.mark.parametrize("how", ["f10", "stop"])
def test_f10_and_stop_release_every_key_on_scfield(tmp_path, checkpoint, monkeypatch, real_approval, how):
    monkeypatch.setattr(pr, "ScFieldCalibration", FakeVerified)
    r = _scfield_rig(tmp_path, checkpoint, max_frames=500)
    calls = {"n": 0}

    def f10():
        calls["n"] += 1
        return how == "f10" and r.runner.metrics.control_applies >= 3

    r.runner.factories.f10_pressed = f10
    if how == "stop":
        original = r.runner.policy.act

        def act(*a, **k):
            if r.runner.metrics.decisions >= 3:
                r.runner.request_stop("user_stop")
            return original(*a, **k)

        r.runner.policy = SimpleNamespace(obs_dim=52, act=act)
    metrics = r.runner.run()
    assert metrics.control_applies >= 3
    assert any(down for _vk, down, _fg in r.backend.events)   # keys were pressed under control
    assert r.backend.down == set()                             # ... and every key is up afterwards
    assert (metrics.f10_stop if how == "f10" else r.session.stop_reason == "user_stop")


@pytest.mark.parametrize("rc, kind", [
    ({"model": "scfield_dolly", "params": "APPROVED", "state": "VERIFIED", "reason": "ok"}, Kind.VERIFIED),
    ({"model": "scfield_dolly", "params": "APPROVED", "state": "HORIZONTAL_ONLY",
      "reason": "vertical_reference_unavailable"}, Kind.CONFIGURED),
    ({"model": "scfield_dolly", "params": "APPROVED", "state": "MISSING", "reason": "no_zoom_source"}, Kind.CONFIGURED),
    ({"model": "scfield_dolly", "params": "APPROVED", "state": "INVALID",
      "reason": "viewport_aspect_differs_from_calibration"}, Kind.BLOCKED),
    ({"model": "scfield_dolly", "params": "MISSING", "state": "NOT_APPROVED", "reason": "parameters"}, Kind.BLOCKED),
])
def test_the_panel_shows_valid_only_for_a_verified_runtime_state(rc, kind):
    rc = dict(rc, state_counts={"VERIFIED": 1, "MISSING": 3}, frame_index=7)
    field = build_panel(launcher_config=load_config(), live_config=LiveMatchConfig(field="scfield"), model_info={},
                        orientation_confirmed=True, snapshot={"calibration": rc})["calibration"]
    assert field.kind == kind and rc["state"] in field.text and "params " + rc["params"] in field.text
    if kind != Kind.VERIFIED:
        assert "keys released this frame" in field.text
