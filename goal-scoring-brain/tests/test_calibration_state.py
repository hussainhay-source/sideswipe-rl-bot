"""S5 - the strict, fail-closed live calibration (audit I-06 .. I-10).

Fakes only: no BlueStacks, no game, no real input.  The real Win32 backend
is guarded against construction.  Every calibration limit here is an
explicit TEST value, never an approved operational value.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import live.policy_runner as pr  # noqa: E402
from live import safe_control as sc  # noqa: E402
from live.bridge import ObservationBridge, SceneCalibration, hud_from_objects  # noqa: E402
from live.calibration_state import (  # noqa: E402
    CalibrationLimits,
    CalState,
    StrictSceneCalibration,
)
from live.orientation import FieldOrientation, OrientationState  # noqa: E402
from test_orientation import (  # noqa: E402
    BALL, CAR_MINUS_X, CAR_PLUS_X, EVIDENCE, REF1, REF2, RIGHT, S2_TEST_LIMITS, Rig, checkpoint,  # noqa: F401
)

LIMITS = CalibrationLimits(min_genuine_samples=3, sample_window_s=1.0, max_scale_spread_frac=0.05,
                           ref_timeout_s=5.0)  # TEST values only
REF2_FAR = (296.0, 200.0, 356.0, 260.0)  # a different span (scale ~ 5.0 instead of ~ 6.6)


@pytest.fixture(autouse=True)
def _no_real_backend(monkeypatch):
    def refuse(self, *a, **k):
        raise AssertionError("the real Win32 backend must never be constructed in tests")

    monkeypatch.setattr(sc.Win32InputBackend, "__init__", refuse)


class Feeder:
    """Drives a StrictSceneCalibration frame by frame."""

    def __init__(self, limits=LIMITS, viewport=(923, 519)):
        self.cal = StrictSceneCalibration(limits)
        self.n = 0
        self.t = 100.0
        self.viewport = viewport

    def frame(self, *, ref1=REF1, ref2=REF2, extra_refs=(), ball=BALL, car=CAR_PLUS_X, dt=0.033, ts=None):
        self.n += 1
        self.t = self.t + dt if ts is None else ts
        self.cal.begin_frame(frame_index=self.n, timestamp_s=self.t, viewport=self.viewport)
        refs = [b for b in (ref1, ref2) if b is not None] + list(extra_refs)
        self.cal.update(ball_bbox=ball, car_bbox=car, ref1_box=ref1, ref2_box=ref2, ref_boxes=refs, goal_boxes=[])
        return self.cal.assessment

    def frames(self, k, **kw):
        return [self.frame(**kw) for _ in range(k)]


# ---------------------------------------------------------------------------
# limits: nothing has a default
# ---------------------------------------------------------------------------
def test_limits_have_no_defaults():
    assert set(CalibrationLimits().problems()) == {
        "min_genuine_samples:not_approved", "sample_window_s:not_approved",
        "max_scale_spread_frac:not_approved", "ref_timeout_s:not_approved"}


@pytest.mark.parametrize("field, value", [("min_genuine_samples", 0), ("min_genuine_samples", 31),
                                          ("min_genuine_samples", 2.5), ("sample_window_s", 0.0),
                                          ("max_scale_spread_frac", float("nan")), ("ref_timeout_s", -1.0)])
def test_invalid_limits_are_problems(field, value):
    limits = CalibrationLimits(**{**LIMITS.to_dict(), field: value})
    assert any(p.startswith(field) for p in limits.problems())


# ---------------------------------------------------------------------------
# every state
# ---------------------------------------------------------------------------
def test_missing_before_any_reference():
    f = Feeder()
    assert f.cal.state == CalState.MISSING and not f.cal.valid
    a = f.frame(ref1=None, ref2=None, ball=None)
    assert a.state == CalState.MISSING and a.reason == "no_genuine_reference" and not a.valid


def test_estimates_are_never_valid_and_never_a_scale():
    """I-06 / I-07: ref1 alone or the ball diameter only give ESTIMATED."""
    f = Feeder()
    for _ in range(10):
        a = f.frame(ref2=None)
        assert a.state == CalState.ESTIMATED and not a.valid
    s = f.cal.summary()
    assert s["scale_cm_per_px"] == 0.0 and s["scale_source"] == "none"
    assert "ball_diameter_cm_per_px" in s["estimates_not_used"]
    assert not any(math.isclose(v, 5.6, abs_tol=0.01) for v in s["estimates_not_used"].values())
    with pytest.raises(RuntimeError):
        f.cal.to_cm(10.0, 10.0)
    assert f.cal.plausible((0.0, 0.0)) is False


def test_measured_until_enough_genuine_samples_then_verified():
    f = Feeder()
    a1, a2 = f.frames(2)
    assert a1.state == a2.state == CalState.MEASURED and "genuine_samples_2_of_3" in a2.reason
    a3 = f.frame()
    assert a3.state == CalState.VERIFIED and a3.valid and f.cal.valid
    span = math.hypot(((REF2[0] + REF2[2]) - (REF1[0] + REF1[2])) / 2.0, 0.0)
    assert math.isclose(a3.scale_cm_per_px, SceneCalibration.REF_SPAN_CM / span)
    assert a3.origin_x_px == (REF1[0] + REF1[2]) / 2.0
    x, _y = f.cal.to_cm(a3.origin_x_px, f.cal.ground_y_px)
    assert x == 0.0


def test_unapproved_limits_never_verify():
    for limits in (None, CalibrationLimits(), CalibrationLimits(min_genuine_samples=3)):
        f = Feeder(limits=limits)
        states = {a.state for a in f.frames(20)}
        assert CalState.VERIFIED not in states and CalState.MEASURED in states


def test_stale_after_the_window():
    f = Feeder()
    f.frames(3)
    assert f.cal.state == CalState.VERIFIED
    a = f.frame(ref2=None, dt=0.5)            # ref1-only inside the window: the genuine pool still holds
    assert a.state == CalState.VERIFIED
    a = f.frame(ref2=None, dt=0.6)            # newest genuine sample 1.1 s old > 1.0 s
    assert a.state == CalState.STALE and not a.valid
    assert f.frame().state == CalState.MEASURED  # a fresh sample restarts acquisition


@pytest.mark.parametrize("kw, reason", [
    ({"extra_refs": [REF1]}, "markers_ambiguous"),                                   # two ref1 boxes
    ({"ref2": (101.0, 200.0, 161.0, 260.0)}, "ref_span_implausible"),                # span <= 20 px
    ({"ref2": (2000.0, 200.0, 2060.0, 260.0)}, "ref_span_implausible"),              # scale < 2.2 cm/px
])
def test_invalid_frames(kw, reason):
    f = Feeder()
    f.frames(3)
    a = f.frame(**kw)
    assert a.state == CalState.INVALID and a.reason == reason and not f.cal.valid


def test_a_wide_scale_spread_is_invalid():
    f = Feeder()
    f.frames(2)
    f.frame(ref2=REF2_FAR)
    a = f.frame(ref2=REF2_FAR)
    assert a.state == CalState.INVALID and a.reason.startswith("scale_spread_")


@pytest.mark.parametrize("ts", [float("nan"), 50.0])
def test_a_bad_frame_timestamp_is_invalid(ts):
    f = Feeder()
    f.frames(3)
    assert f.frame(ts=ts).state == CalState.INVALID and f.cal.assessment.reason == "frame_timestamp_not_increasing"


def test_update_without_begin_frame_is_invalid():
    cal = StrictSceneCalibration(LIMITS)
    cal.update(ball_bbox=BALL, car_bbox=CAR_PLUS_X, ref1_box=REF1, ref2_box=REF2, ref_boxes=[REF1, REF2])
    assert cal.state == CalState.INVALID and cal.assessment.reason == "update_without_begin_frame"


def test_no_genuine_reference_in_time_is_terminal():
    """I-08: the reference timeout is enforced and final for the run."""
    f = Feeder()
    f.frame(ref2=None)
    a = f.frame(ref2=None, dt=6.0)
    assert f.cal.failed and a.state == CalState.INVALID and a.reason == "no_genuine_reference_within_timeout"
    for a in f.frames(5):
        assert a.state == CalState.INVALID and not a.valid


def test_a_viewport_change_resets_everything():
    """I-10."""
    f = Feeder()
    f.frames(3)
    assert f.cal.valid
    f.viewport = (1000, 600)
    a = f.frame()
    assert f.cal.reset_this_frame and f.cal.resets == 1
    assert a.state == CalState.MEASURED and "genuine_samples_1_of_3" in a.reason
    assert f.cal.summary()["viewport"] == [1000, 600]


# ---------------------------------------------------------------------------
# transitions and per-frame reassessment
# ---------------------------------------------------------------------------
def test_valid_then_invalid_then_valid_again_frame_by_frame():
    f = Feeder()
    states = [a.state for a in f.frames(3)]
    states.append(f.frame(extra_refs=[REF1]).state)   # ambiguous markers
    states.append(f.frame(ref1=None).state)           # no origin in this frame
    states.append(f.frame().state)                    # recovered
    assert states == [CalState.MEASURED, CalState.MEASURED, CalState.VERIFIED, CalState.INVALID,
                      CalState.MISSING, CalState.VERIFIED]


def test_calibration_belongs_to_one_frame_only():
    f = Feeder()
    f.frames(3)
    index = f.n
    assert f.cal.valid_for(index) and not f.cal.valid_for(index - 1) and not f.cal.valid_for(index + 1)
    f.cal.begin_frame(frame_index=index + 1, timestamp_s=f.t + 0.033, viewport=f.viewport)
    assert not f.cal.valid and not f.cal.valid_for(index) and not f.cal.valid_for(index + 1)
    # the bridge's second update for the same frame is ignored
    f.cal.update(ball_bbox=BALL, car_bbox=CAR_PLUS_X, ref1_box=REF1, ref2_box=REF2, ref_boxes=[REF1, REF2])
    assert f.cal.valid_for(index + 1)
    f.cal.update(ball_bbox=None, car_bbox=None, ref1_box=None, ref2_box=None, ref_boxes=[REF1, REF1])
    assert f.cal.valid_for(index + 1)


# ---------------------------------------------------------------------------
# the bridge with the strict calibration; the simulator / offline default
# ---------------------------------------------------------------------------
def _build(bridge, objects, n):
    hud = hud_from_objects(objects)
    if hasattr(bridge.calibration, "begin_frame"):
        bridge.calibration.begin_frame(frame_index=n, timestamp_s=n / 30.0, viewport=(923, 519))
    return bridge.build(ball_px=(200.0, 300.0), car_px=(240.0, 380.0), opponent_px=(40.0, 360.0), ball_bbox=BALL,
                        car_bbox=CAR_PLUS_X, hud=hud, now_s=n / 30.0, frame_height=519)


def test_the_bridge_only_produces_coordinates_from_a_verified_calibration():
    bridge = ObservationBridge("orange")
    bridge.calibration = StrictSceneCalibration(LIMITS)
    ref1_only = [SimpleNamespace(class_name="ref1", bbox=REF1)]
    both = ref1_only + [SimpleNamespace(class_name="ref2", bbox=REF2)]
    for n in range(1, 6):
        _obs, d = _build(bridge, ref1_only, n)
        assert not d["calibration_valid"] and d["car_cm"] is None and d["calibration"]["state"] == "ESTIMATED"
    for n in range(6, 9):
        _obs, d = _build(bridge, both, n)
    assert d["calibration_valid"] and d["car_cm"] is not None and d["calibration"]["state"] == "VERIFIED"


def test_the_default_bridge_keeps_the_legacy_calibration():
    """Simulator / offline paths: unchanged class, unchanged ref1-only behaviour."""
    bridge = ObservationBridge()
    assert type(bridge.calibration) is SceneCalibration
    cal = SceneCalibration()
    cal.update(ball_bbox=BALL, car_bbox=CAR_PLUS_X, ref1_box=REF1, ref2_box=None, ref_boxes=[REF1])
    assert cal._scale_source == "ref1_only_fallback"  # legacy offline behaviour is not changed


# ---------------------------------------------------------------------------
# the live runner: nothing but a VERIFIED calibration reaches control
# ---------------------------------------------------------------------------
class CalRig(Rig):
    """The S4 rig with scripted marker visibility and viewport per frame."""

    def __init__(self, *a, script=None, viewport_at=None, **kw):
        self.script = script or (lambda n: {})
        self.viewport_at = viewport_at or (lambda n: (923, 519))
        self.n = 0
        super().__init__(*a, **kw)

    def source(self):
        src = super().source()
        rig = self
        read = src.read

        def scripted_read():
            rig.n += 1
            w, h = rig.viewport_at(rig.n)
            src.viewport.width, src.viewport.height = w, h
            return read()

        src.read = scripted_read
        return src

    def detector(self, device=0):
        rig = self

        class Detector:
            def infer(self, packet):
                player, opponent = rig.boxes()
                spec = rig.script(rig.n)
                boxes = [("ref1", REF1), ("ref2", REF2)]
                boxes = [(n, b) for n, b in boxes if n not in spec.get("drop", ())]
                boxes += [("ref1", REF1)] if spec.get("ambiguous") else []
                boxes += [("ball", BALL), ("car", player), ("car", opponent)]
                return SimpleNamespace(objects=[SimpleNamespace(class_name=n, bbox=b) for n, b in boxes])

        return Detector()

    def spy_calibration(self, monkeypatch):
        original = sc.SafeController.apply
        rig = self
        self.cal_at_apply = []

        def apply(controller, intent):
            strict = rig.runner._strict_calibration
            if intent is not pr._RELEASE_INTENT:
                rig.cal_at_apply.append((strict.assessment.state, strict.assessment.frame_index, rig.n,
                                         rig.runner._orientation_monitor.state))
            return original(controller, intent)

        monkeypatch.setattr(sc.SafeController, "apply", apply)


def rig(tmp_path, checkpoint, *, limits=LIMITS, confirmed=True, duration_s=0.0, max_frames=8, **kw):
    r = CalRig(tmp_path, checkpoint, orientation=FieldOrientation(RIGHT, "orange", confirmed),
               duration_s=duration_s, max_frames=max_frames, **kw)
    r.runner.config.calibration_limits = limits
    return r


def test_real_input_without_calibration_limits_is_refused(tmp_path, checkpoint):
    r = CalRig(tmp_path, checkpoint, orientation=FieldOrientation(RIGHT, "orange", True), backend_none=True,
               limits=S2_TEST_LIMITS)
    r.runner.factories.clock = None
    metrics = r.runner.run()
    assert metrics.abort_reason == "calibration_limits_not_approved"
    assert r.opened == [] and r.session.locked_out


@pytest.mark.parametrize("limits", [CalibrationLimits(), CalibrationLimits(min_genuine_samples=3), "not limits"])
def test_incomplete_calibration_limits_are_refused(tmp_path, checkpoint, limits):
    r = rig(tmp_path, checkpoint, limits=limits)
    metrics = r.runner.run()
    assert metrics.abort_reason == "calibration_limits_invalid" and r.opened == []
    assert r.backend.send_calls == 0


def test_control_only_on_frames_with_a_verified_calibration(tmp_path, checkpoint, monkeypatch):
    r = rig(tmp_path, checkpoint)
    r.spy_calibration(monkeypatch)
    metrics = r.runner.run()
    assert not metrics.aborted, metrics.abort_reason
    assert type(r.runner.observation_bridge.calibration) is StrictSceneCalibration
    assert r.cal_at_apply and all(state == CalState.VERIFIED and idx == n and o == OrientationState.CONFIRMED
                                  for state, idx, n, o in r.cal_at_apply)
    assert metrics.extra["calibration_rejections"] == {CalState.MEASURED: 2}  # K = 3
    assert metrics.extra["calibration_strict"]["state"] == CalState.VERIFIED


def test_the_ref1_only_scene_never_reaches_control(tmp_path, checkpoint, monkeypatch):
    """I-06: ref2 is never seen - the old fallback made this 'valid'."""
    r = rig(tmp_path, checkpoint, duration_s=0.4, script=lambda n: {"drop": ("ref2",)})
    r.spy_calibration(monkeypatch)
    metrics = r.runner.run()
    assert r.cal_at_apply == [] and r.downs() == []
    assert set(metrics.extra["calibration_rejections"]) == {CalState.ESTIMATED}
    assert metrics.extra["orientation"]["state"] == OrientationState.CONFIGURED_UNVERIFIED  # no evidence either


def test_a_calibration_that_turns_invalid_releases_and_stops_control(tmp_path, checkpoint, monkeypatch):
    r = rig(tmp_path, checkpoint, duration_s=0.6, max_frames=0,
            script=lambda n: {"ambiguous": True} if n >= 12 else {})
    r.spy_calibration(monkeypatch)
    metrics = r.runner.run()
    assert r.cal_at_apply and max(n for _s, _i, n, _o in r.cal_at_apply) < 12
    assert metrics.release_reasons.get("calibration_invalid", 0) >= 1
    assert r.backend.down == set()  # released under Policy B
    assert all(fg == r.backend.fg for _vk, _d, fg in r.backend.events)


def test_a_stale_calibration_stops_control(tmp_path, checkpoint, monkeypatch):
    limits = CalibrationLimits(min_genuine_samples=3, sample_window_s=0.15, max_scale_spread_frac=0.05,
                               ref_timeout_s=5.0)
    r = rig(tmp_path, checkpoint, limits=limits, duration_s=0.8, max_frames=0,
            script=lambda n: {"drop": ("ref2",)} if n >= 10 else {})
    r.spy_calibration(monkeypatch)
    metrics = r.runner.run()
    assert metrics.extra["calibration_rejections"].get(CalState.STALE, 0) >= 1
    assert all(state == CalState.VERIFIED for state, _i, _n, _o in r.cal_at_apply)
    assert r.backend.down == set()


def test_a_viewport_change_resets_and_releases(tmp_path, checkpoint, monkeypatch):
    r = rig(tmp_path, checkpoint, duration_s=0.6, max_frames=0,
            viewport_at=lambda n: (923, 519) if n < 12 else (1000, 600))
    r.spy_calibration(monkeypatch)
    metrics = r.runner.run()
    assert metrics.release_reasons.get("calibration_reset") == 1
    assert metrics.extra["calibration_strict"]["resets"] == 1
    assert all(state == CalState.VERIFIED and idx == n for state, idx, n, _o in r.cal_at_apply)


def test_no_reference_within_the_timeout_aborts_without_input(tmp_path, checkpoint, monkeypatch):
    limits = CalibrationLimits(min_genuine_samples=3, sample_window_s=1.0, max_scale_spread_frac=0.05,
                               ref_timeout_s=0.1)
    r = rig(tmp_path, checkpoint, limits=limits, duration_s=2.0, max_frames=0, script=lambda n: {"drop": ("ref2",)})
    r.spy_calibration(monkeypatch)
    metrics = r.runner.run()
    assert metrics.abort_reason == "calibration_failed:no_genuine_reference_within_timeout"
    assert r.session.locked_out and r.cal_at_apply == [] and r.downs() == []


def test_the_configured_reference_timeout_is_used_when_not_given(tmp_path, checkpoint):
    limits = CalibrationLimits(min_genuine_samples=3, sample_window_s=1.0, max_scale_spread_frac=0.05)
    r = rig(tmp_path, checkpoint, limits=limits)
    r.runner.run()
    assert r.runner._strict_calibration.limits.ref_timeout_s == r.runner.config.calibration_ref_timeout_s


def test_s4_still_blocks_a_verified_calibration_without_orientation(tmp_path, checkpoint, monkeypatch):
    r = rig(tmp_path, checkpoint, confirmed=False, duration_s=0.4, max_frames=0)
    r.spy_calibration(monkeypatch)
    metrics = r.runner.run()
    assert metrics.extra["calibration_strict"]["state"] == CalState.VERIFIED
    assert r.cal_at_apply == [] and r.downs() == []


def test_the_final_check_blocks_apply_if_the_calibration_changed(tmp_path, checkpoint, monkeypatch):
    calls = {"n": 0}
    original = StrictSceneCalibration.valid_for
    r = rig(tmp_path, checkpoint, duration_s=0.4, max_frames=0)

    def flaky(self, index):
        monitor = r.runner._orientation_monitor
        if monitor is None or not monitor.confirmed:
            # S11: kickoff evidence needs consecutive verified frames, so the
            # alternation starts once the orientation is CONFIRMED
            return original(self, index)
        # The orientation confirms inside a frame, after that frame's first
        # check: call 1 is the confirming frame's FINAL check.  Every final
        # check fails (odd calls), every first check passes (even calls).
        calls["n"] += 1
        return original(self, index) and calls["n"] % 2 == 0

    monkeypatch.setattr(StrictSceneCalibration, "valid_for", flaky)
    r.spy_calibration(monkeypatch)
    metrics = r.runner.run()
    assert r.cal_at_apply == [] and r.downs() == []
    assert metrics.release_reasons.get("calibration_not_verified", 0) >= 1


def test_without_calibration_limits_a_fake_run_keeps_the_legacy_calibration(tmp_path, checkpoint):
    r = CalRig(tmp_path, checkpoint, orientation=FieldOrientation(RIGHT, "orange", True))
    r.runner.run()
    assert r.runner._strict_calibration is None
    assert type(r.runner.observation_bridge.calibration) is SceneCalibration
