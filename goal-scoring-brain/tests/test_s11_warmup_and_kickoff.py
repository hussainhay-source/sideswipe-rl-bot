"""S11 - detector warm-up before the timed loop, and the kickoff window of the
orientation evidence.

Fakes only: no BlueStacks, no game, no real input.  The real Win32 backend is
guarded against construction.  Every limit / window value below is an
explicit TEST value, never an approved operational value.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live import safe_control as sc  # noqa: E402
from live.orientation import (  # noqa: E402
    FieldOrientation,
    OrientationEvidenceLimits,
    OrientationMonitor,
    OrientationState,
    gate_orientation,
)
from live.runtime_guard import SETUP_STAGES  # noqa: E402
from live.safe_control import Outcome  # noqa: E402
from test_calibration_state import LIMITS as CAL_LIMITS  # noqa: E402
from test_calibration_state import CalRig  # noqa: E402
from test_orientation import RIGHT, checkpoint  # noqa: E402,F401
from test_runtime_reliability import Harness, wait_until  # noqa: E402

COLD_FIRST_INFERENCE_S = 3.5  # the recorded cold first YOLO inference (calibration_trace.json, frame 0)


@pytest.fixture(autouse=True)
def _no_real_backend(monkeypatch):
    def refuse(self, *a, **k):
        raise AssertionError("the real Win32 backend must never be constructed in tests")

    monkeypatch.setattr(sc.Win32InputBackend, "__init__", refuse)


# ===========================================================================
# A. detector warm-up
# ===========================================================================
def _warm(h):
    h.runner.config.detector_warmup = True
    return h


def test_warmup_is_a_watched_setup_stage():
    assert "setup:warmup" in SETUP_STAGES


def test_a_cold_first_inference_in_warmup_does_not_trip_the_loop_watchdog(tmp_path, checkpoint):
    h = _warm(Harness(tmp_path, checkpoint, max_frames=3))
    seen = {}

    def cold():
        seen["stage"] = h.session.stage
        seen["ready_during"] = h.runner.status_snapshot()["detector_ready"]
        ticks = h.guard.watchdog.ticks
        h.clock.advance(COLD_FIRST_INFERENCE_S)          # > loop_stage_limit_s (1.0 s TEST value)
        assert wait_until(lambda: h.guard.watchdog.ticks >= ticks + 5)

    h.detector_hooks[1] = cold
    metrics = h.run()
    assert seen == {"stage": "setup:warmup", "ready_during": False}
    assert not metrics.aborted, metrics.abort_reason
    assert h.guard.recorder.tripped is False and metrics.control_applies == 3
    warm = metrics.extra["detector_warmup"]
    assert warm["done"] is True and warm["ms"] >= COLD_FIRST_INFERENCE_S * 1000.0
    assert metrics.extra["runtime_guard"]["progress"]["setup"]["stage"] == "setup:warmup"
    assert h.runner.status_snapshot()["detector_ready"] is True


def test_without_warmup_the_same_cold_inference_is_a_loop_stall(tmp_path, checkpoint):
    """The contrast: in the timed loop a 3.5 s inference IS a runner stall -
    the loop watchdog still catches genuine loop hangs."""
    h = Harness(tmp_path, checkpoint, max_frames=500)
    h.runner.config.detector_warmup = False

    def cold_in_loop():
        h.clock.advance(COLD_FIRST_INFERENCE_S)
        assert wait_until(lambda: h.guard.recorder.tripped)

    h.detector_hooks[1] = cold_in_loop
    metrics = h.run()
    assert metrics.abort_reason == "watchdog:runner_stall" and metrics.control_applies == 0


def test_a_genuine_warmup_hang_trips_an_approved_setup_limit(tmp_path, checkpoint):
    h = _warm(Harness(tmp_path, checkpoint, limits={"setup_stage_limit_s": 5.0}))

    def hang():
        h.clock.advance(10.0)
        assert wait_until(lambda: h.guard.recorder.tripped)

    h.detector_hooks[1] = hang
    metrics = h.run()
    assert metrics.abort_reason == "watchdog:setup_stall"
    assert "stage=setup:warmup" in metrics.extra["runtime_guard"]["first_fault"]["detail"]
    assert h.backend.send_calls == 0 and metrics.control_applies == 0


def test_without_a_setup_limit_a_long_warmup_is_reported_not_hidden(tmp_path, checkpoint):
    h = _warm(Harness(tmp_path, checkpoint, max_frames=1))
    progress = {}

    def slow():
        h.clock.advance(60.0)
        ticks = h.guard.watchdog.ticks
        assert wait_until(lambda: h.guard.watchdog.ticks >= ticks + 3)
        progress.update(h.guard.recorder.progress["setup"])

    h.detector_hooks[1] = slow
    metrics = h.run()
    assert progress["stage"] == "setup:warmup" and progress["elapsed_s"] >= 60.0  # visible, no invented timeout
    assert not metrics.aborted


def test_warmup_sends_no_input_and_runs_no_policy(tmp_path, checkpoint):
    h = _warm(Harness(tmp_path, checkpoint, max_frames=2))
    policy_calls = {"n": 0}
    h.runner.policy.hook = lambda: policy_calls.__setitem__("n", policy_calls["n"] + 1)
    during = {}

    def check():
        during.update(sends=h.backend.send_calls, events=list(h.backend.events), policy=policy_calls["n"],
                      tracker_calls=len(h.track_states), applies=h.runner.metrics.control_applies,
                      stage=h.session.stage)

    h.detector_hooks[1] = check
    metrics = h.run()
    assert during == {"sends": 0, "events": [], "policy": 0, "tracker_calls": 0, "applies": 0,
                      "stage": "setup:warmup"}
    assert metrics.control_applies == 2 and policy_calls["n"] >= 2  # the loop then runs normally


def test_a_failing_warmup_fails_closed(tmp_path, checkpoint):
    h = _warm(Harness(tmp_path, checkpoint, max_frames=5))

    def boom():
        raise RuntimeError("CUDA init failed (fake)")

    h.detector_hooks[1] = boom
    metrics = h.run()
    assert metrics.abort_reason == "detector_warmup_failed:RuntimeError"
    assert "CUDA init failed" in metrics.extra["detector_warmup_error"]
    assert h.backend.send_calls == 0 and h.session.locked_out
    assert metrics.extra["key_safety"]["outcome"] == Outcome.NO_KEYS_OWNED


def test_no_warmup_frame_fails_closed(tmp_path, checkpoint):
    h = _warm(Harness(tmp_path, checkpoint, max_frames=5))
    h.read_fail_at = 1
    metrics = h.run()
    assert metrics.abort_reason == "detector_warmup_no_frame"
    assert "PrintWindow failed" in metrics.extra["detector_warmup_error"]
    assert h.backend.send_calls == 0


def test_a_stop_during_warmup_cancels_the_run(tmp_path, checkpoint):
    h = _warm(Harness(tmp_path, checkpoint, max_frames=5))
    h.detector_hooks[1] = lambda: h.session.request_stop("user_stop")
    metrics = h.run()
    assert metrics.aborted and metrics.abort_reason == "stop_requested"
    assert h.backend.send_calls == 0 and metrics.frames == 0
    assert metrics.extra["key_safety"]["outcome"] == Outcome.NO_KEYS_OWNED


def test_warmup_defaults_on_for_the_real_detector_only(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, max_frames=1)  # injected detector, default None -> off
    metrics = h.run()
    assert metrics.extra["detector_warmup"]["done"] is False
    assert h.runner.config.detector_warmup is None


# ===========================================================================
# B. kickoff window - the monitor
# ===========================================================================
WINDOW = OrientationEvidenceLimits(kickoff_frames=3, kickoff_window_s=1.0)  # TEST values
GOOD = {"calibration_valid": True, "car_cm": [600.0, 0.0], "opponent_cm": [-600.0, 0.0]}
BAD_CAL = {"calibration_valid": False, "car_cm": [600.0, 0.0], "opponent_cm": [-600.0, 0.0]}
MIRRORED = {"calibration_valid": True, "car_cm": [-600.0, 0.0], "opponent_cm": [600.0, 0.0]}


def monitor(limits=WINDOW, confirmed=True, mark=0.0):
    m = OrientationMonitor(FieldOrientation(RIGHT, "blue", confirmed), limits)
    if mark is not None:
        m.mark_kickoff(mark)  # final mission: the operator's kickoff mark
    return m


def run(m, frames):
    """frames: (t, diagnostics or None) - None = a frame rejected before observe."""
    for t, d in frames:
        m.begin_frame(t)
        if d is not None:
            m.observe(d)
    return m.state


def test_consecutive_evidence_inside_the_window_confirms():
    m = monitor()
    assert run(m, [(0.0, GOOD), (0.03, GOOD), (0.06, GOOD)]) == OrientationState.CONFIRMED
    assert m.summary()["kickoff_window"]["start_s"] == 0.0


@pytest.mark.parametrize("gap", ["rejected_frame", "ineligible_observe"])
def test_non_consecutive_evidence_never_completes(gap):
    m = monitor()
    breaker = None if gap == "rejected_frame" else BAD_CAL
    frames = []
    for i in range(40):  # 1.17 s: past the 1.0 s window
        frames.append((i * 0.03, GOOD if i % 3 != 2 else breaker))  # 2 good, 1 break, ...
    state = run(m, frames)
    assert state == OrientationState.EXPIRED and not m.confirmed
    assert m.streak_breaks >= 9


def test_mid_match_frames_never_confirm():
    m = monitor()
    early = [(i * 0.1, None) for i in range(10)]            # no eligible evidence during the window
    late = [(1.0 + 0.03 * i, GOOD) for i in range(1, 20)]   # perfect evidence after it
    assert run(m, early + late) == OrientationState.EXPIRED
    assert m.player_x == [] and not m.confirmed
    assert "kickoff_window_expired" in m.reason


def test_the_window_never_reopens():
    m = monitor()
    run(m, [(0.0, None), (1.5, GOOD)])
    assert m.expired
    run(m, [(t, GOOD) for t in (1.6, 1.7, 1.8, 1.9)])        # e.g. a later kickoff
    assert m.expired and m.window_start_s == 0.0


def test_evidence_without_an_open_frame_never_counts():
    m = monitor()
    for _ in range(10):
        m.observe(GOOD)                                      # no begin_frame
    assert m.state == OrientationState.CONFIGURED_UNVERIFIED and m.player_x == []
    m.begin_frame(0.0)
    for _ in range(5):
        m.observe(GOOD)                                      # one frame counts once
    assert len(m.player_x) == 1 and not m.confirmed


def test_contradiction_inside_the_window_is_terminal():
    m = monitor()
    assert run(m, [(0.0, MIRRORED), (0.03, MIRRORED), (0.06, MIRRORED)]) == OrientationState.CONTRADICTED
    run(m, [(0.1, GOOD), (0.13, GOOD), (0.16, GOOD), (5.0, GOOD)])
    assert m.contradicted


@pytest.mark.parametrize("limits", [OrientationEvidenceLimits(kickoff_frames=3),
                                    OrientationEvidenceLimits(kickoff_window_s=1.0),
                                    OrientationEvidenceLimits(3, 0.0), OrientationEvidenceLimits(3, float("inf"))])
def test_an_unapproved_window_never_confirms_or_expires(limits):
    m = monitor(limits)
    assert run(m, [(i * 0.03, GOOD) for i in range(50)]) == OrientationState.CONFIGURED_UNVERIFIED
    assert m.reason == "orientation_evidence_not_approved"


def test_an_unconfirmed_orientation_never_starts_the_window():
    m = monitor(confirmed=False)
    run(m, [(i * 0.5, GOOD) for i in range(10)])
    assert m.state == OrientationState.CONFIGURED_UNVERIFIED and m.window_start_s is None


def test_the_gate_refuses_an_expired_window():
    m = monitor()
    run(m, [(0.0, None), (2.0, GOOD)])
    assert gate_orientation(m, {"agent_team": "orange"}) == (False, "orientation_kickoff_window_expired")


# ===========================================================================
# B. kickoff window - the runner
# ===========================================================================
def _cal_rig(tmp_path, checkpoint, *, window_s, script=None, duration_s=3.0):
    r = CalRig(tmp_path, checkpoint, orientation=FieldOrientation(RIGHT, "blue", True), duration_s=duration_s,
               max_frames=0, script=script)
    r.runner.config.calibration_limits = CAL_LIMITS
    r.runner.config.orientation_evidence = OrientationEvidenceLimits(kickoff_frames=3, kickoff_window_s=window_s)
    return r


def test_runner_interrupted_evidence_expires_without_any_key(tmp_path, checkpoint, monkeypatch):
    # every other frame has ambiguous markers -> S5 INVALID -> rejected before observe
    r = _cal_rig(tmp_path, checkpoint, window_s=0.3, script=lambda n: {"ambiguous": True} if n % 2 else {})
    r.spy_calibration(monkeypatch)
    metrics = r.runner.run()
    assert metrics.abort_reason == "orientation_kickoff_window_expired"
    assert r.session.locked_out and r.cal_at_apply == [] and r.downs() == []
    summary = metrics.extra["orientation"]
    assert summary["state"] == OrientationState.EXPIRED and summary["kickoff_window"]["streak_breaks"] >= 1


def test_runner_mid_match_evidence_cannot_confirm(tmp_path, checkpoint, monkeypatch):
    t0 = {}

    def script(n):
        start = t0.setdefault("t", time.perf_counter())
        return {"drop": ("ref1", "ref2")} if time.perf_counter() - start < 0.5 else {}

    r = _cal_rig(tmp_path, checkpoint, window_s=0.3, script=script)
    r.spy_calibration(monkeypatch)
    metrics = r.runner.run()
    assert metrics.abort_reason == "orientation_kickoff_window_expired"
    assert r.cal_at_apply == [] and r.downs() == []


def test_a_new_run_resets_the_window(tmp_path, checkpoint, monkeypatch):
    first = _cal_rig(tmp_path / "a", checkpoint, window_s=0.3,
                     script=lambda n: {"ambiguous": True} if n % 2 else {})
    m1 = first.runner.run()
    assert m1.abort_reason == "orientation_kickoff_window_expired"
    second = _cal_rig(tmp_path / "b", checkpoint, window_s=5.0, duration_s=0.0)
    second.runner.config.max_frames = 4
    second.spy_calibration(monkeypatch)
    m2 = second.runner.run()
    assert not m2.aborted, m2.abort_reason
    assert m2.extra["orientation"]["state"] == OrientationState.CONFIRMED
    assert m2.extra["orientation"]["kickoff_window"]["frames_seen"] >= 3
    assert second.runner._orientation_monitor is not first.runner._orientation_monitor
    assert second.cal_at_apply and all(o == OrientationState.CONFIRMED for *_x, o in second.cal_at_apply)


# ===========================================================================
# final mission - the operator's kickoff mark anchors the window
# ===========================================================================
def test_without_a_mark_nothing_counts_and_nothing_expires():
    m = monitor(mark=None)
    assert run(m, [(i * 0.1, GOOD) for i in range(40)]) == OrientationState.CONFIGURED_UNVERIFIED
    assert m.reason == "orientation_awaiting_kickoff_mark" and m.window_start_s is None and m.player_x == []


def test_frames_before_the_mark_never_count():
    m = monitor(mark=1.0)
    run(m, [(0.5, GOOD), (0.6, GOOD), (0.7, GOOD), (0.9, GOOD)])
    assert m.player_x == [] and m.state == OrientationState.CONFIGURED_UNVERIFIED
    assert run(m, [(1.0, GOOD), (1.03, GOOD), (1.06, GOOD)]) == OrientationState.CONFIRMED
    assert m.window_start_s == 1.0


def test_a_second_mark_never_reopens_the_window():
    m = monitor(mark=0.0)
    assert m.mark_kickoff(5.0) is False and m.extra_marks == 1
    assert run(m, [(1.5, GOOD), (1.53, GOOD), (1.56, GOOD)]) == OrientationState.EXPIRED
    assert m.window_start_s == 0.0


def test_a_first_frame_delayed_past_the_window_expires():
    m = monitor(mark=0.0)
    assert run(m, [(1.2, GOOD)]) == OrientationState.EXPIRED


def test_the_runner_waits_for_the_mark_and_controls_only_after_it(tmp_path, checkpoint, monkeypatch):
    r = CalRig(tmp_path, checkpoint, orientation=FieldOrientation(RIGHT, "blue", True), duration_s=0.0,
               max_frames=3, kickoff_mark=False)
    r.runner.config.calibration_limits = CAL_LIMITS
    r.runner.config.orientation_evidence = OrientationEvidenceLimits(kickoff_frames=3, kickoff_window_s=5.0)
    marked = {}

    def mark_at_frame_12(n):
        if n == 12 and not marked:
            snap = r.runner.status_snapshot()
            marked["before"] = (snap["awaiting_kickoff_mark"], snap["kickoff_marked"], r.runner.metrics.control_applies)
            marked["first"] = r.runner.mark_kickoff()
            marked["second"] = r.runner.mark_kickoff()
        return {}

    r.script = mark_at_frame_12
    r.spy_calibration(monkeypatch)
    metrics = r.runner.run()
    assert marked["before"] == (True, False, 0)          # waiting, no control before the mark
    assert marked["first"] is True and marked["second"] is False
    assert not metrics.aborted and metrics.control_applies == 3
    assert all(n > 12 for _s, _i, n, _o in r.cal_at_apply)
    assert metrics.extra["orientation"]["kickoff_window"]["mark_s"] is not None


def test_mark_kickoff_sends_nothing(tmp_path, checkpoint):
    r = CalRig(tmp_path, checkpoint, orientation=FieldOrientation(RIGHT, "blue", True), kickoff_mark=False)
    assert r.runner.mark_kickoff() is True and r.runner.mark_kickoff() is False
    assert r.backend.send_calls == 0 and r.backend.events == []


# ---------------------------------------------------------------------------
# final mission D6: the kickoff mark is the F9 key (read like F10), so
# BlueStacks keeps the focus; a launcher button or console prompt would move
# the focus and end a live run (Policy B)
# ---------------------------------------------------------------------------
def test_f9_marks_the_kickoff_without_input_and_control_starts_after_it(tmp_path, checkpoint, monkeypatch):
    holder = {}
    r = CalRig(tmp_path, checkpoint, orientation=FieldOrientation(RIGHT, "blue", True), duration_s=0.0,
               max_frames=3, kickoff_mark=False, kickoff_pressed=lambda: holder["rig"].n >= 12)
    holder["rig"] = r
    r.runner.config.calibration_limits = CAL_LIMITS
    r.runner.config.orientation_evidence = OrientationEvidenceLimits(kickoff_frames=3, kickoff_window_s=5.0)
    r.spy_calibration(monkeypatch)
    metrics = r.runner.run()
    assert not metrics.aborted and metrics.control_applies == 3
    assert all(n > 12 for _s, _i, n, _o in r.cal_at_apply)
    assert r.runner.status_snapshot()["kickoff_marked"] is True
    assert metrics.extra["orientation"]["kickoff_window"]["extra_marks"] == 0


def test_f9_held_when_the_loop_starts_is_not_a_mark(tmp_path, checkpoint):
    r = CalRig(tmp_path, checkpoint, orientation=FieldOrientation(RIGHT, "blue", True), duration_s=0.5,
               max_frames=3, kickoff_mark=False, kickoff_pressed=lambda: True)
    r.runner.config.calibration_limits = CAL_LIMITS
    r.runner.config.orientation_evidence = OrientationEvidenceLimits(kickoff_frames=3, kickoff_window_s=5.0)
    metrics = r.runner.run()
    assert metrics.control_applies == 0
    assert r.runner.status_snapshot()["kickoff_marked"] is False
    assert r.backend.send_calls == 0


def test_no_focus_stealing_kickoff_control_exists():
    import ast
    import inspect

    import live.policy_runner as pr

    root = Path(__file__).resolve().parents[1]
    launcher = (root / "live" / "launcher.py").read_text(encoding="utf-8")
    assert "mark_kickoff" not in launcher and "MARK KICKOFF" not in launcher and "F9" in launcher
    cli = (root / "live" / "run_live_match.py").read_text(encoding="utf-8")
    assert "mark_kickoff" not in cli and "sys.stdin" not in cli and "F9" in cli
    src = inspect.getsource(pr.f9_pressed)
    assert "GetAsyncKeyState" in src and pr.VK_F9 == 0x78
    calls = {n.func.attr for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert calls == {"GetAsyncKeyState"}
