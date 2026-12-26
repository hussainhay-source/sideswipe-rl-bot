"""KICKOFF and STOP BOT launcher buttons (no keyboard shortcut needed).

Offline only: fake capture / detector / backend; no BlueStacks, no game, no
input.  The launcher tests create the launcher's own Tk window (as the existing
launcher tests do) and only call its buttons' commands.
"""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import pytest

import live.policy_runner as pr
from live import approved_values as av
from live.orientation import OrientationEvidenceLimits
from live.run_controls import no_activate
from test_calibration_pipeline import FakeVerified, _scfield_rig
from test_orientation import KEYMAP, checkpoint  # noqa: F401
from test_s9_key_order_and_launcher import _app, _pump, launcher_env  # noqa: F401


def _rig(tmp_path, checkpoint, monkeypatch, *, clicks=None, **kw):
    """S.C. Field rig with the calibration VERIFIED every frame, no key ever
    pressed (F9 / F10 key state always up); ``clicks`` = frame reads at which
    the operator clicks KICKOFF (the launcher calls ``request_kickoff``)."""
    monkeypatch.setattr(pr, "ScFieldCalibration", FakeVerified)
    r = _scfield_rig(tmp_path, checkpoint, kickoff_mark=False, kickoff_pressed=lambda: False, **kw)
    r.results = []
    make = r.runner.factories.source
    clicks = clicks or {}

    def source():
        src = make()
        read = src.read

        def read_and_click():
            pkt = read()
            for _ in range(clicks.get(src.n, 0)):
                r.results.append((src.n, r.runner.request_kickoff("button")))
            return pkt

        src.read = read_and_click
        return src

    r.runner.factories.source = source
    return r


# -- runner: the KICKOFF mark --------------------------------------------------------
def test_kickoff_before_start_and_during_setup_is_refused(tmp_path, checkpoint, monkeypatch):
    r = _rig(tmp_path, checkpoint, monkeypatch, duration_s=0.3, max_frames=0)
    assert r.runner.request_kickoff("button") is False                       # before START
    during_setup = []
    r.runner.factories.keymap = lambda: (during_setup.append(r.runner.request_kickoff("button")), KEYMAP)[1]
    metrics = r.runner.run()
    assert during_setup == [False]                                           # setup: not the intended stage
    assert r.runner._kickoff_mark_t is None and metrics.control_applies == 0
    assert r.runner.status_snapshot()["kickoff_button"] == {"clicks": 2, "accepted": 0, "refused": 2}


def test_kickoff_click_marks_and_control_follows_only_the_evidence(tmp_path, checkpoint, monkeypatch):
    r = _rig(tmp_path, checkpoint, monkeypatch, clicks={3: 1}, max_frames=6)
    metrics = r.runner.run()
    km = metrics.extra["kickoff_mark"]
    assert r.results == [(3, True)] and km["received_via"] == "button" and km["kickoff_button_presses"] == 1
    assert km["f9_presses_seen"] == 0 and not metrics.f10_stop                 # no keyboard involved
    assert r.runner._orientation_monitor.confirmed and metrics.control_applies == 6
    assert r.backend.down == set()


def _approved_evidence() -> OrientationEvidenceLimits:
    if not av.APPROVED_VALUES_PATH.is_file():
        pytest.skip("no operator approval file")
    raw = json.loads(av.APPROVED_VALUES_PATH.read_text(encoding="utf-8"))["orientation_evidence"]
    return OrientationEvidenceLimits(kickoff_frames=raw["kickoff_frames"], kickoff_window_s=raw["kickoff_window_s"])


def test_ten_consecutive_valid_frames_are_still_required_after_kickoff(tmp_path, checkpoint, monkeypatch):
    evidence = _approved_evidence()
    assert evidence.kickoff_frames == 10
    r = _rig(tmp_path, checkpoint, monkeypatch, clicks={2: 1}, max_frames=3, evidence=evidence)
    seen = []
    tracker = r.runner.factories.tracker

    def watching_tracker(*a, **k):
        t = tracker(*a, **k)
        update = t.update

        def look(vision):
            mon = r.runner._orientation_monitor
            seen.append((r.runner._kickoff_mark_t is not None, mon.state, r.runner.metrics.control_applies))
            return update(vision)

        t.update = look
        return t

    r.runner.factories.tracker = watching_tracker
    metrics = r.runner.run()
    after_mark = [s for s in seen if s[0]]
    unconfirmed = [s for s in after_mark if s[1] == "CONFIGURED_UNVERIFIED"]
    assert len(unconfirmed) == 10                                            # 10 evidence frames after the click
    assert all(s[2] == 0 for s in seen if s[1] != "CONFIRMED")               # no control before CONFIRMED
    assert r.runner._orientation_monitor.confirmed and metrics.control_applies == 3


def test_double_clicks_mark_once_and_a_click_after_the_mark_is_refused(tmp_path, checkpoint, monkeypatch):
    r = _rig(tmp_path, checkpoint, monkeypatch, clicks={2: 2, 4: 1}, max_frames=4)
    metrics = r.runner.run()
    assert r.results == [(2, True), (2, True), (4, False)]                   # the 2nd click: the same request
    assert metrics.extra["kickoff_mark"]["kickoff_button_presses"] == 1
    assert r.runner._orientation_monitor.extra_marks == 0
    assert r.runner._orientation_monitor.kickoff_mark_s == r.runner._kickoff_mark_t


def test_a_mirrored_orientation_stays_blocked_after_kickoff(tmp_path, checkpoint, monkeypatch):
    r = _rig(tmp_path, checkpoint, monkeypatch, clicks={2: 1}, duration_s=0.4, max_frames=0)
    r.player_sign = -1
    metrics = r.runner.run()
    assert metrics.extra["kickoff_mark"]["received_via"] == "button"
    assert r.runner._orientation_monitor.contradicted and metrics.control_applies == 0 and r.backend.down == set()


def test_kickoff_without_a_verified_calibration_gives_no_control(tmp_path, checkpoint, monkeypatch):
    from live.scfield_calibration import ScFieldCalibration

    r = _rig(tmp_path, checkpoint, monkeypatch, clicks={2: 1}, duration_s=0.4, max_frames=0)
    monkeypatch.setattr(pr, "ScFieldCalibration", ScFieldCalibration)       # the real model: never verifies here
    metrics = r.runner.run()
    assert r.runner._kickoff_mark_t is not None
    assert not r.runner._orientation_monitor.confirmed and metrics.control_applies == 0


def test_a_kickoff_click_from_the_gui_thread_reaches_the_runner(tmp_path, checkpoint, monkeypatch):
    r = _rig(tmp_path, checkpoint, monkeypatch, max_frames=5)
    clicked = []

    def gui():
        end = time.monotonic() + 5
        while time.monotonic() < end:
            if r.runner.status_snapshot()["awaiting_kickoff_mark"]:          # the button is enabled now
                clicked.append(r.runner.request_kickoff("button"))
                return
            time.sleep(0.002)

    t = threading.Thread(target=gui)
    t.start()
    metrics = r.runner.run()
    t.join()
    assert clicked == [True] and metrics.extra["kickoff_mark"]["received_via"] == "button"
    assert metrics.control_applies == 5


# -- runner: STOP BOT without F10 ----------------------------------------------------------
def test_stop_bot_without_f10_stops_at_once_and_releases_every_key(tmp_path, checkpoint, monkeypatch):
    r = _rig(tmp_path, checkpoint, monkeypatch, clicks={2: 1}, max_frames=500)
    original = r.runner.policy.act
    state = {}

    def act(*a, **k):
        if r.runner.metrics.control_applies >= 3 and "at" not in state:
            state["at"] = r.runner.metrics.control_applies
            state["events"] = len(r.backend.events)
            r.session.request_stop("user_stop")                               # exactly what STOP BOT calls
        return original(*a, **k)

    r.runner.policy = SimpleNamespace(obs_dim=52, act=act)
    metrics = r.runner.run()
    assert any(down for _vk, down, _fg in r.backend.events[:state["events"]])  # keys were held before STOP
    assert not any(down for _vk, down, _fg in r.backend.events[state["events"]:])  # no key-down after STOP
    assert metrics.control_applies == state["at"]                            # no further control
    assert r.backend.down == set() and r.session.stop_reason == "user_stop" and not metrics.f10_stop


# -- the launcher ---------------------------------------------------------------------
class _Runner:
    def __init__(self, awaiting=True, accept=True):
        self.awaiting, self.accept, self.requests = awaiting, accept, []

    def request_kickoff(self, source="button"):
        self.requests.append(source)
        return self.accept

    def status_snapshot(self):
        return {"detector_ready": True, "awaiting_kickoff_mark": self.awaiting, "kickoff_marked": False,
                "frames": 0, "control_applies": 0, "live_input": True, "orientation": None}


def test_the_run_buttons_never_take_the_keyboard_focus(launcher_env):
    app = _app(launcher_env)
    try:
        for b in (app.kickoff_btn, app.stop_btn):
            assert b.winfo_class() == "Button" and str(b.cget("takefocus")) == "0"
        assert app.kickoff_btn.cget("text") == "KICKOFF" and str(app.kickoff_btn.cget("state")) == "disabled"
    finally:
        app.destroy()


def test_during_a_run_the_launcher_window_is_not_activated_by_a_click(launcher_env):
    app = _app(launcher_env)
    try:
        _pump(app, 0.2)
        hwnd = int(app.wm_frame(), 16)
        assert not no_activate(hwnd)
        app._set_run_state(True)
        assert no_activate(hwnd) and app._no_activate_ok is True              # KICKOFF / STOP keep BlueStacks in front
        app._set_run_state(False)
        assert not no_activate(hwnd)                                          # restored after the run
    finally:
        app.destroy()


def test_the_kickoff_button_is_enabled_only_while_the_run_waits_and_sends_the_mark(launcher_env):
    app = _app(launcher_env)
    try:
        runner = _Runner(awaiting=False)
        app.runner, app.is_running = runner, True
        app._poll_metrics()
        assert str(app.kickoff_btn.cget("state")) == "disabled"
        runner.awaiting = True
        app._poll_metrics()
        assert str(app.kickoff_btn.cget("state")) == "normal"
        assert "CLICK KICKOFF" in app.kickoff_var.get()
        app.kickoff_btn.invoke()                                              # the operator's click
        assert runner.requests == ["button"] and str(app.kickoff_btn.cget("state")) == "disabled"
        assert "KICKOFF RECEIVED" in app.kickoff_var.get()
        runner.accept = False
        app._kickoff()
        assert "not accepted" in app.kickoff_var.get()
    finally:
        app.is_running = False
        app.runner = None
        app.destroy()


def test_the_stop_button_requests_the_stop_and_key_lockout(launcher_env):
    app = _app(launcher_env)
    try:
        calls = []
        app.session = SimpleNamespace(request_stop=lambda reason: calls.append(reason) or SimpleNamespace(confirmed=True),
                                      status=lambda: {})
        app.is_running = True
        app.stop_btn.configure(state="normal")
        app.stop_btn.invoke()
        assert calls == ["user_stop"] and app.stop_event.is_set()
        assert str(app.stop_btn.cget("state")) == "disabled"
    finally:
        app.is_running = False
        app.session = None
        app.destroy()
