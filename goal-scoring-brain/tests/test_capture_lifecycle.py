"""Capture-thread lifecycle (incident 2026-12-06 19:04: watchdog capture_thread_died at setup).

Root cause: the capture thread was handed to the watchdog before start(), with
the loop already marked started; a watchdog tick in that window saw a
not-yet-started thread as dead.  Fake pipeline only: no BlueStacks, no input.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import live.policy_runner as pr  # noqa: E402
from live import runtime_guard as rg  # noqa: E402
from test_orientation import checkpoint  # noqa: E402,F401
from test_runtime_reliability import TEST_LIMITS, Harness  # noqa: E402

RealThread = threading.Thread


def _race_thread(holder):
    class RaceThread(RealThread):
        def start(self):
            if self.name == "gsb-capture" and "h" in holder:
                guard = holder["h"].runner._runtime
                if guard is not None and guard.watchdog is not None:
                    guard.watchdog.tick()  # the watchdog runs exactly in the start window
            return super().start()

    return RaceThread


def _keys_were_pressed(h):
    return any(down for _vk, down, _fg in h.backend.events)


def test_normal_capture_operation(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, pipeline=True, max_frames=6)
    metrics = h.run()
    assert not metrics.aborted and metrics.control_applies == 6
    assert not h.runner._runtime.recorder.tripped
    assert h.runner._capture_exit["reason"] == "stop_requested" and h.runner._capture_exit["reads"] >= 6
    assert h.backend.down == set()


def test_a_watchdog_tick_in_the_startup_window_is_not_a_fault(tmp_path, checkpoint, monkeypatch):
    holder = {}
    monkeypatch.setattr(threading, "Thread", _race_thread(holder))
    h = Harness(tmp_path, checkpoint, pipeline=True, max_frames=5)
    holder["h"] = h
    metrics = h.run()
    assert not metrics.aborted, metrics.abort_reason
    assert h.runner._runtime.recorder.summary().get("first_fault") is None
    assert metrics.control_applies == 5


def test_the_watchdog_view_distinguishes_unstarted_from_dead():
    limits = rg.RuntimeLimits(**TEST_LIMITS)
    hb = rg.Heartbeats(0.0)
    hb.loop_started_t = 0.0
    hb.capture_last_frame_t = 0.0
    flags = {"stopping": False, "capture_failed": False}
    wd = rg.RuntimeWatchdog(rg.FaultRecorder(SimpleNamespace(request_stop=lambda *a, **k: None)),
                            hb, limits, lambda: 0.01, lambda: flags)
    unstarted = RealThread(target=lambda: None)
    hb.capture_thread = unstarted
    assert wd.view().capture_alive is None
    assert not any(f.kind == "capture_thread_died" for f in rg.evaluate(wd.view(), 0.01, limits))
    finished = RealThread(target=lambda: None)
    finished.start()
    finished.join()
    hb.capture_thread = finished                               # started and ended: a dead worker
    faults = rg.evaluate(wd.view(), 0.01, limits)
    assert any(f.kind == "capture_thread_died" and f.critical for f in faults)
    flags["stopping"] = True                                   # an intentional shutdown is not a fault
    assert not any(f.kind == "capture_thread_died" for f in rg.evaluate(wd.view(), 0.01, limits))


def test_an_unexpected_silent_worker_exit_is_detected(tmp_path, checkpoint, monkeypatch):
    class SilentThread(RealThread):
        def __init__(self, *a, target=None, name=None, **k):
            if name == "gsb-capture":
                target = lambda: None                          # the worker returns at once, no error
            super().__init__(*a, target=target, name=name, **k)

    monkeypatch.setattr(threading, "Thread", SilentThread)
    h = Harness(tmp_path, checkpoint, pipeline=True, max_frames=50)
    metrics = h.run()
    assert metrics.aborted and metrics.abort_reason == "watchdog:capture_thread_died"
    record = metrics.extra["capture_thread"]
    assert record["started"] and not record["alive"] and not record["capture_failed"]
    assert h.backend.down == set() and h.session.stop_reason == "watchdog:capture_thread_died"


def test_an_exception_in_the_capture_worker_releases_every_key(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, pipeline=True, max_frames=500)
    h.read_fail_at = 8
    with pytest.raises(pr.CaptureFailedError):
        h.run()
    assert _keys_were_pressed(h)                               # control was active before the failure
    assert h.backend.down == set()                             # ... and every key is up after it
    assert h.runner._capture_exit["reason"] == "error:RuntimeError"
    assert "PrintWindow failed" in (h.runner._capture_traceback or "")


def test_a_capture_source_disconnect_releases_every_key(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, pipeline=True, max_frames=500)
    make = h.make_source

    def disconnecting():
        src = make()
        read = src.read

        def read_or_none():
            pkt = read()
            return None if src.reads >= 8 else pkt

        src.read = read_or_none
        return src

    h.runner.factories.source = disconnecting
    with pytest.raises(pr.CaptureFailedError):
        h.run()
    assert _keys_were_pressed(h) and h.backend.down == set()
    assert h.runner._capture_exit["reason"] == "error:CaptureFailedError"


def test_stop_bot_is_an_intentional_shutdown_not_a_fault(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, pipeline=True, max_frames=500)
    h.tracker_hooks[10] = lambda: h.runner.request_stop("user_stop")
    h.run()
    assert h.session.stop_reason == "user_stop"
    assert not h.runner._runtime.recorder.tripped
    assert h.backend.down == set()


def test_f10_stops_immediately_without_a_capture_fault(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, pipeline=True, max_frames=500)
    calls = {"n": 0}

    def f10():
        calls["n"] += 1
        return calls["n"] > 12

    h.runner.factories.f10_pressed = f10
    metrics = h.run()
    assert metrics.f10_stop and not h.runner._runtime.recorder.tripped
    assert h.backend.down == set()
