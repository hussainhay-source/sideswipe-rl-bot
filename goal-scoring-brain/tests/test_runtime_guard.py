"""S2 unit tests for live/runtime_guard.py (pure logic, injected clocks).

All thresholds below are explicit TEST values, not approved operational
values.  No real backend, no capture, no input.
"""

from __future__ import annotations

import ast
import io
import math
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live import runtime_guard as rg  # noqa: E402
from live.runtime_guard import (  # noqa: E402
    REQUIRED_LIMITS,
    Fault,
    FaultRecorder,
    FreshnessGate,
    HeartbeatView,
    Heartbeats,
    ManualClock,
    RuntimeLimits,
    RuntimeWatchdog,
    TrackingGate,
    Verdict,
    evaluate,
    watchdog_healthy,
)

TEST_LIMITS = dict(
    max_decision_frame_age_s=0.15, max_frame_gap_s=0.15, max_future_timestamp_s=0.01,
    freshness_escalation_s=1.0, capture_stall_s=0.25, capture_dead_s=2.0, loop_stage_limit_s=1.0,
    max_predicted_frames=2, max_time_since_measured_s=0.2, require_confirmed_ball=True,
    min_confirmed_hits=2, sustained_loss_s=3.0, metrics_window=50, watchdog_tick_s=0.005,
    watchdog_heartbeat_limit_s=0.5,
)


def limits(**overrides):
    return RuntimeLimits(**{**TEST_LIMITS, **overrides})


class SpySession:
    """Records every method the guard calls on the session."""

    def __init__(self):
        self.calls: list[tuple[str, tuple]] = []

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, args))
            return SimpleNamespace(confirmed=True)
        return record


def packet(ts, index):
    return SimpleNamespace(timestamp_s=ts, frame_index=index)


# ---------------------------------------------------------------------------
# limits: no defaults, explicit validation
# ---------------------------------------------------------------------------
def test_every_required_limit_has_no_default():
    empty = RuntimeLimits()
    assert empty.missing() == list(REQUIRED_LIMITS)
    assert all(problem.endswith(":not_approved") for problem in empty.problems())
    assert empty.setup_stage_limit_s is None


def test_a_complete_limit_set_has_no_problems():
    assert limits().problems() == []


@pytest.mark.parametrize("override, expected", [
    ({"max_decision_frame_age_s": 0}, "max_decision_frame_age_s:must_be_positive"),
    ({"capture_stall_s": -1}, "capture_stall_s:must_be_positive"),
    ({"max_predicted_frames": -1}, "max_predicted_frames:must_be_a_non_negative_integer"),
    ({"max_predicted_frames": 1.5}, "max_predicted_frames:must_be_a_non_negative_integer"),
    ({"metrics_window": 0}, "metrics_window:must_be_a_positive_integer"),
    ({"min_confirmed_hits": 0}, "min_confirmed_hits:must_be_a_positive_integer"),
    ({"require_confirmed_ball": 1}, "require_confirmed_ball:not_bool"),
    ({"loop_stage_limit_s": math.nan}, "loop_stage_limit_s:not_a_finite_number"),
    ({"max_future_timestamp_s": -0.1}, "max_future_timestamp_s:must_not_be_negative"),
    ({"capture_dead_s": 0.1}, "capture_dead_s:must_not_be_below_capture_stall_s"),
    ({"watchdog_tick_s": None}, "watchdog_tick_s:not_approved"),
])
def test_invalid_limits_are_reported(override, expected):
    assert expected in limits(**override).problems()


# ---------------------------------------------------------------------------
# freshness
# ---------------------------------------------------------------------------
def test_fresh_frames_pass_and_gaps_are_measured():
    gate = FreshnessGate(limits())
    assert gate.check_packet(packet(10.0, 1), 10.01)[0] == Verdict.OK
    verdict, age, gap = gate.check_packet(packet(10.033, 2), 10.04)
    assert verdict == Verdict.OK and gap == pytest.approx(0.033) and age == pytest.approx(0.007)


@pytest.mark.parametrize("ts", [None, math.nan, math.inf, "10.0", True])
def test_invalid_timestamps_are_rejected(ts):
    assert FreshnessGate(limits()).check_packet(packet(ts, 1), 10.0)[0] == Verdict.INVALID_TIMESTAMP


def test_future_timestamps_are_rejected():
    gate = FreshnessGate(limits())
    assert gate.check_packet(packet(10.02, 1), 10.0)[0] == Verdict.FUTURE
    assert gate.check_packet(packet(10.005, 1), 10.0)[0] == Verdict.OK  # inside tolerance


def test_out_of_order_and_duplicate_frames_are_rejected():
    gate = FreshnessGate(limits())
    assert gate.check_packet(packet(10.0, 5), 10.0)[0] == Verdict.OK
    assert gate.check_packet(packet(9.9, 6), 10.0)[0] == Verdict.OUT_OF_ORDER
    assert gate.check_packet(packet(10.0, 6), 10.0)[0] == Verdict.OUT_OF_ORDER  # same timestamp
    assert gate.check_packet(packet(10.1, 5), 10.1)[0] == Verdict.OUT_OF_ORDER  # index not increasing
    assert gate.check_packet(packet(10.1, 7), 10.1)[0] == Verdict.OK


def test_stale_frames_are_rejected_when_dequeued():
    gate = FreshnessGate(limits())
    verdict, age, _gap = gate.check_packet(packet(10.0, 1), 10.2)
    assert verdict == Verdict.STALE and age == pytest.approx(0.2)


def test_decision_age_and_gap_checks():
    gate = FreshnessGate(limits())
    assert gate.check_decision(10.0, 0.03, 10.1)[0] == Verdict.OK
    assert gate.check_decision(10.0, 0.03, 10.2)[0] == Verdict.STALE
    assert gate.check_decision(10.0, 0.2, 10.05)[0] == Verdict.GAP
    assert gate.check_decision(10.0, None, 10.05)[0] == Verdict.OK


def test_failure_streak_escalates_only_after_the_limit():
    streak = rg.FailureStreak()
    assert streak.fail(0.0, 1.0) is False
    assert streak.fail(0.5, 1.0) is False
    assert streak.fail(1.0, 1.0) is True
    streak.clear()
    assert streak.fail(5.0, 1.0) is False


# ---------------------------------------------------------------------------
# tracking
# ---------------------------------------------------------------------------
def snap(status="measured", age=0, hits=5, track_id=1, present=True):
    return SimpleNamespace(status=status, age_frames=age, hits=hits, track_id=track_id, present=present)


def tracking(ball=None, player=None):
    return SimpleNamespace(ball=ball or snap(track_id=1), player=player or snap(track_id=2))


def test_measured_tracks_pass():
    assert TrackingGate(limits()).check(tracking(), 10.0) == (True, "ok")


def test_predicted_tracks_within_limits_pass_after_a_measurement():
    gate = TrackingGate(limits())
    gate.check(tracking(), 10.0)
    assert gate.check(tracking(ball=snap("predicted", age=2, track_id=1)), 10.1) == (True, "ok")


@pytest.mark.parametrize("ball, expected", [
    (snap("predicted", age=3), "ball_predicted_too_many_frames"),
    (snap("predicted", age=1, track_id=99), "ball_predicted_without_measurement"),
    (snap(hits=1), "ball_unconfirmed"),
    (snap("weird"), "ball_status_unknown"),
    (snap(present=False), "ball_missing"),
])
def test_unreliable_ball_tracks_are_rejected(ball, expected):
    gate = TrackingGate(limits())
    gate.check(tracking(), 10.0)
    assert gate.check(tracking(ball=ball), 10.05) == (False, expected)


def test_a_prediction_too_long_after_the_last_measurement_is_rejected():
    gate = TrackingGate(limits())
    gate.check(tracking(), 10.0)
    assert gate.check(tracking(player=snap("predicted", age=1, track_id=2)), 10.3) == (
        False, "player_measurement_too_old")


def test_a_prediction_with_no_measurement_at_all_is_rejected():
    assert TrackingGate(limits()).check(tracking(ball=snap("predicted", age=1)), 10.0)[1] == (
        "ball_predicted_without_measurement")


def test_confirmation_can_be_disabled_explicitly():
    assert TrackingGate(limits(require_confirmed_ball=False)).check(tracking(ball=snap(hits=1)), 10.0) == (
        True, "ok")


# ---------------------------------------------------------------------------
# evaluate() and watchdog health
# ---------------------------------------------------------------------------
def view(**kw):
    base = dict(stage="vision", stage_started_t=100.0, loop_started_t=100.0, capture_last_frame_t=100.0,
                capture_read_started_t=None, capture_async=True, capture_alive=True, stopping=False,
                capture_failed=False)
    base.update(kw)
    return HeartbeatView(**base)


def kinds(faults):
    return sorted((f.kind, f.critical) for f in faults)


def test_evaluate_healthy():
    assert evaluate(view(), 100.1, limits()) == []


def test_evaluate_runner_stall_in_a_loop_stage():
    assert ("runner_stall", True) in kinds(evaluate(view(capture_last_frame_t=101.4), 101.5, limits()))


def test_evaluate_capture_stage_is_not_a_runner_stall():
    faults = evaluate(view(stage="capture", capture_last_frame_t=101.4), 101.5, limits())
    assert all(f.kind != "runner_stall" for f in faults)


def test_evaluate_capture_stall_and_dead():
    assert kinds(evaluate(view(stage="capture"), 100.3, limits())) == [("capture_stall", False)]
    assert kinds(evaluate(view(stage="capture"), 102.5, limits())) == [("capture_dead", True)]


def test_evaluate_blocked_capture_read():
    faults = evaluate(view(stage="capture", capture_read_started_t=100.0, capture_last_frame_t=102.4),
                      102.5, limits())
    assert ("capture_read_blocked", True) in kinds(faults)


def test_evaluate_capture_thread_died_without_error():
    assert ("capture_thread_died", True) in kinds(evaluate(view(capture_alive=False), 100.1, limits()))
    assert evaluate(view(capture_alive=False, capture_failed=True), 100.1, limits()) == []
    assert evaluate(view(capture_alive=False, stopping=True), 100.1, limits()) == []


def test_evaluate_setup_is_monitored_without_a_timeout_by_default():
    assert evaluate(view(stage="setup:detector", loop_started_t=None), 1e6, limits()) == []


def test_evaluate_setup_stall_only_with_an_approved_limit():
    faults = evaluate(view(stage="setup:detector", loop_started_t=None), 106.0, limits(setup_stage_limit_s=5.0))
    assert kinds(faults) == [("setup_stall", True)]


def test_watchdog_health_checks():
    hb = Heartbeats(0.0)
    alive = SimpleNamespace(alive=lambda: True)
    dead = SimpleNamespace(alive=lambda: False)
    assert watchdog_healthy(None, hb, 1.0, limits()) == (False, "watchdog_dead")
    assert watchdog_healthy(dead, hb, 1.0, limits()) == (False, "watchdog_dead")
    assert watchdog_healthy(alive, hb, 1.0, limits()) == (False, "watchdog_heartbeat_stale")
    hb.watchdog_tick_t = 0.8
    assert watchdog_healthy(alive, hb, 1.0, limits()) == (True, "ok")
    assert watchdog_healthy(alive, hb, 1.4, limits()) == (False, "watchdog_heartbeat_stale")


# ---------------------------------------------------------------------------
# W-A: the recorder and the watchdog only request the S1 stop
# ---------------------------------------------------------------------------
def test_recorder_trips_once_latches_permanently_and_only_requests_stop():
    session = SpySession()
    stream = io.StringIO()
    recorder = FaultRecorder(session, report_stream=stream)
    assert recorder.trip("watchdog", Fault("runner_stall", True, "stage=vision", 1.0)) is True
    assert recorder.trip("runtime", Fault("capture_dead", True, "", 2.0)) is False
    assert session.calls == [("request_stop", ("watchdog:runner_stall",))]
    assert recorder.tripped and recorder.reason == "watchdog:runner_stall"
    assert "GSB RUNTIME FAULT" in stream.getvalue() and stream.getvalue().count("\n") == 1
    assert recorder.critical_counts == {"runner_stall": 1, "capture_dead": 1}
    assert not hasattr(recorder.latch, "clear") or recorder.latch.is_set()


def test_watchdog_tick_on_a_critical_fault_is_w_a_only():
    session = SpySession()
    clock = ManualClock(100.0)
    hb = Heartbeats(clock())
    hb.mark_stage("vision", clock())
    hb.loop_started_t = clock()
    hb.capture_last_frame_t = clock()
    recorder = FaultRecorder(session, report_stream=io.StringIO())
    watchdog = RuntimeWatchdog(recorder, hb, limits(), clock, lambda: {})
    assert watchdog.tick() == []
    clock.advance(1.5)
    hb.capture_last_frame_t = clock()
    faults = watchdog.tick()
    assert ("runner_stall", True) in kinds(faults)
    assert session.calls == [("request_stop", ("watchdog:runner_stall",))]
    assert hb.watchdog_tick_t == clock()
    for _ in range(5):
        watchdog.tick()
    assert [name for name, _args in session.calls] == ["request_stop"]


def test_watchdog_records_setup_progress_without_tripping():
    clock = ManualClock(100.0)
    hb = Heartbeats(clock())
    hb.mark_stage("setup:detector", clock())
    recorder = FaultRecorder(SpySession(), report_stream=io.StringIO())
    watchdog = RuntimeWatchdog(recorder, hb, limits(), clock, lambda: {})
    clock.advance(500.0)
    watchdog.tick()
    assert recorder.progress["setup"] == {"stage": "setup:detector", "elapsed_s": 500.0}
    assert not recorder.tripped


def test_watchdog_thread_starts_ticks_and_stops():
    clock = ManualClock(100.0)
    hb = Heartbeats(clock())
    recorder = FaultRecorder(SpySession(), report_stream=io.StringIO())
    watchdog = RuntimeWatchdog(recorder, hb, limits(), clock, lambda: {})
    watchdog.start()
    assert watchdog.alive() and hb.watchdog_tick_t == clock()
    deadline = threading.Event()
    for _ in range(200):
        if watchdog.ticks >= 3:
            break
        deadline.wait(0.005)
    assert watchdog.ticks >= 3
    assert watchdog.stop(2.0) is True and not watchdog.alive()


def test_a_failing_watchdog_fails_closed(monkeypatch):
    session = SpySession()
    clock = ManualClock(100.0)
    recorder = FaultRecorder(session, report_stream=io.StringIO())
    watchdog = RuntimeWatchdog(recorder, Heartbeats(clock()), limits(), clock, lambda: {})
    watchdog.start()

    def boom(*_a, **_k):
        raise RuntimeError("evaluate exploded")

    monkeypatch.setattr(rg, "evaluate", boom)
    for _ in range(400):
        if recorder.tripped:
            break
        threading.Event().wait(0.005)
    watchdog.stop(2.0)
    assert recorder.reason == "watchdog:watchdog_error"
    assert session.calls == [("request_stop", ("watchdog:watchdog_error",))]


def test_manual_clock_only_moves_when_told():
    clock = ManualClock(5.0)
    assert clock() == 5.0 and clock() == 5.0
    assert clock.advance(0.25) == 5.25


FORBIDDEN_CALLS = {"poll_once", "key_safety", "abandon", "apply", "send", "release_all", "_release",
                   "_release_locked", "_release_with_confirmations", "_poll_release", "atexit_fallback",
                   "SetForegroundWindow", "force_foreground", "keybd_event", "SendInput", "clear"}


def test_runtime_guard_source_calls_no_input_or_release_api():
    tree = ast.parse((ROOT / "live" / "runtime_guard.py").read_text(encoding="utf-8"))
    called = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            called.add(name)
    assert not (called & FORBIDDEN_CALLS), called & FORBIDDEN_CALLS
    assert "request_stop" in called
    assert "safe_control" not in (ROOT / "live" / "runtime_guard.py").read_text(encoding="utf-8").split(
        '"""', 2)[2]  # no import of the S1 control module
