"""F9 kickoff input (incident 2026-12-06: F9 never registered in 17 runs, F10 did).

The key events are MOCKED (``OperatorKeyEvents.record``): no hook is installed,
no BlueStacks, no game, no launcher window, no input is sent.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import live.launcher as launcher_mod  # noqa: E402
import live.policy_runner as pr  # noqa: E402
from live import approved_values as av  # noqa: E402
from live.kickoff_input import (  # noqa: E402
    VK_F9, VK_F10, KeyEvent, KickoffKeyCheck, OperatorKeyEvents, PressTracker, other_key_hint,
)
from live.launcher_config import load_config  # noqa: E402
from live.orientation import FieldOrientation, OrientationEvidenceLimits, OrientationMonitor  # noqa: E402
from live.run_status import build_panel  # noqa: E402
from live.scfield_calibration import ScFieldCalibration as RealScFieldCalibration  # noqa: E402
from test_calibration_pipeline import FakeVerified, _scfield_rig  # noqa: E402
from test_orientation import KEYMAP, OTHER, RIGHT, checkpoint  # noqa: E402,F401

VK_A, VK_VOLUME_MUTE = 0x41, 0xAD


def _ev(seq, vk, down, injected=False):
    return KeyEvent(seq, vk, down, float(seq), injected)


def _keys_rig(tmp_path, checkpoint, monkeypatch, *, script=None, setup_keys=(), **kw):
    """The S.C. Field rig (calibration VERIFIED every frame) with mocked key
    events: ``script`` = {frame read: [(vk, down), ...]}; ``setup_keys`` are
    recorded while the run is still in setup (before the F9 prompt).  The
    key-state poll is never pressed, so only the event path can mark."""
    monkeypatch.setattr(pr, "ScFieldCalibration", FakeVerified)
    keys = OperatorKeyEvents()
    r = _scfield_rig(tmp_path, checkpoint, kickoff_mark=False, **kw)
    r.keys = keys
    r.runner.factories.operator_keys = keys
    make = r.runner.factories.source
    script = script or {}

    def source():
        src = make()
        read = src.read

        def scripted_read():
            pkt = read()
            for vk, down in script.get(src.n, []):
                keys.record(vk, down)
            return pkt

        src.read = scripted_read
        return src

    r.runner.factories.source = source

    def keymap():
        for vk, down in setup_keys:  # setup:input, before the loop and the prompt
            keys.record(vk, down)
        return KEYMAP

    r.runner.factories.keymap = keymap
    return r


def _press(vk):
    return [(vk, True), (vk, False)]


# -- 1-2 key-down / key-up --------------------------------------------------------
def test_f9_key_down_is_one_press_and_auto_repeat_is_not_another():
    t = PressTracker(VK_F9)
    assert t.feed(_ev(1, VK_F9, True)) is True
    assert t.feed(_ev(2, VK_F9, True)) is False and t.feed(_ev(3, VK_F9, True)) is False   # held: auto-repeat
    assert (t.presses, t.repeats) == (1, 2)
    assert t.feed(_ev(4, VK_F10, True)) is False                                             # another key


def test_f9_key_up_releases_and_a_lone_key_up_is_never_a_press():
    t = PressTracker(VK_F9)
    assert t.feed(_ev(1, VK_F9, False)) is False and t.releases_without_press == 1          # up first: not a press
    assert t.feed(_ev(2, VK_F9, True)) is True
    assert t.feed(_ev(3, VK_F9, False)) is False and t.releases == 1
    assert t.feed(_ev(4, VK_F9, True)) is True and t.presses == 2                            # a second real press
    assert t.feed(_ev(5, VK_F9, True, injected=True)) is False and t.injected == 1           # synthetic: never


def test_only_f9_f10_and_special_keys_are_recorded():
    keys = OperatorKeyEvents()
    for vk in (VK_A, 0x31, 0x20, 0x10):            # a letter, a digit, space, shift: never recorded
        keys.record(vk, True)
    keys.record(VK_F9, True)
    keys.record(VK_VOLUME_MUTE, True)
    evs, cursor = keys.events_after(0)
    assert [e.vk for e in evs] == [VK_F9, VK_VOLUME_MUTE] and cursor == 2


# -- 3-4 focus: the launcher or BlueStacks in front -----------------------------------
@pytest.mark.parametrize("front", ["launcher", "bluestacks"])
def test_the_key_check_sees_f9_whichever_window_is_in_front(front):
    keys = OperatorKeyEvents()
    check = KickoffKeyCheck(keys, poll=lambda: False)
    assert not check.passed and "not detected yet" in check.text()
    keys.record(VK_F9, True)      # a low-level keyboard event is global: no window or focus is involved
    keys.record(VK_F9, False)
    check.update()
    assert check.passed and check.passed_via == "keyboard_event" and "OK" in check.text()


def test_the_key_check_also_passes_from_the_key_state():
    down = {"v": False}
    check = KickoffKeyCheck(OperatorKeyEvents(), poll=lambda: down["v"])
    check.update()
    down["v"] = True
    check.update()
    assert check.passed_via == "key_state"


def test_f9_while_bluestacks_is_in_front_marks_the_kickoff(tmp_path, checkpoint, monkeypatch):
    r = _keys_rig(tmp_path, checkpoint, monkeypatch, script={3: _press(VK_F9)}, max_frames=6)
    metrics = r.runner.run()
    km = metrics.extra["kickoff_mark"]
    assert km["received_via"] == "keyboard_event" and km["f9_event_presses"] == 1 and km["f9_presses_seen"] == 1
    assert km["f9_key_state_presses"] == 0                     # the key-state poll never saw it (as in the incident)
    assert r.runner._orientation_monitor.confirmed and metrics.control_applies == 6
    assert r.backend.down == set()


def test_a_tap_shorter_than_one_loop_iteration_is_not_lost(tmp_path, checkpoint, monkeypatch):
    # down and up inside one frame read: a key-state poll between iterations cannot see it
    r = _keys_rig(tmp_path, checkpoint, monkeypatch, script={2: [(VK_F9, True), (VK_F9, False)]}, max_frames=3)
    metrics = r.runner.run()
    assert metrics.extra["kickoff_mark"]["marked_at_loop_s"] is not None and metrics.control_applies == 3


# -- 5-6 before / after the prompt ---------------------------------------------------
def test_f9_before_the_prompt_is_reported_and_never_used(tmp_path, checkpoint, monkeypatch):
    r = _keys_rig(tmp_path, checkpoint, monkeypatch, setup_keys=_press(VK_F9), duration_s=0.3, max_frames=0)
    r.keys.record(VK_F9, True)                                  # before START: not this run's event at all
    r.keys.record(VK_F9, False)
    snap_before = r.runner.status_snapshot()
    assert not snap_before["awaiting_kickoff_mark"]             # no prompt before the loop
    metrics = r.runner.run()
    km = metrics.extra["kickoff_mark"]
    assert km["f9_presses_before_prompt"] == 1 and km["f9_presses_seen"] == 0 and km["marked_at_loop_s"] is None
    assert r.runner._kickoff_mark_t is None and metrics.control_applies == 0
    assert metrics.safety_gate_reasons.get("orientation_unverified", 0) > 0
    ro = dict(r.runner._orientation_monitor.summary())
    panel = build_panel(launcher_config=load_config(), live_config=r.runner.config, model_info={},
                        orientation_confirmed=True, snapshot={"orientation": ro, "kickoff_mark": km})
    assert "no KICKOFF received yet" in panel["orientation"].text and "not counted" in panel["orientation"].text


def test_the_prompt_shows_exactly_while_f9_would_be_accepted(tmp_path, checkpoint, monkeypatch):
    seen = []
    r = _keys_rig(tmp_path, checkpoint, monkeypatch, script={4: _press(VK_F9)}, max_frames=4)
    detector = r.runner.factories.detector

    def watching_detector(*a, **k):
        d = detector(*a, **k)
        infer = d.infer

        def infer_and_look(packet):
            snap = r.runner.status_snapshot()
            seen.append((snap["awaiting_kickoff_mark"], snap["kickoff_marked"]))
            return infer(packet)

        d.infer = infer_and_look
        return d

    r.runner.factories.detector = watching_detector
    r.runner.run()
    assert seen[0] == (True, False)                             # loop running, not marked: the prompt
    assert seen[-1] == (False, True)                            # after the F9: "F9 received", no prompt
    assert not r.runner.status_snapshot()["awaiting_kickoff_mark"]


# -- 7 duplicates -------------------------------------------------------------------
def test_duplicate_f9_events_mark_once(tmp_path, checkpoint, monkeypatch):
    script = {2: [(VK_F9, True), (VK_F9, True), (VK_F9, True)], 3: [(VK_F9, False)], 5: _press(VK_F9)}
    poll_down = {"v": False}
    r = _keys_rig(tmp_path, checkpoint, monkeypatch, script=script, max_frames=6,
                  kickoff_pressed=lambda: poll_down["v"])
    mark_times = []
    original = r.runner.mark_kickoff

    def mark():
        poll_down["v"] = True                                   # the key-state poll sees the same press too
        ok = original()
        mark_times.append(r.runner._kickoff_mark_t)
        return ok

    r.runner.mark_kickoff = mark
    metrics = r.runner.run()
    km = metrics.extra["kickoff_mark"]
    assert km["f9_presses_seen"] == 1 and km["f9_presses_after_mark"] == 1
    assert len(mark_times) == 1 and r.runner._orientation_monitor.extra_marks == 0
    assert r.runner._orientation_monitor.kickoff_mark_s == mark_times[0]


# -- 8 launcher -> runner ----------------------------------------------------------
def test_the_launcher_runner_uses_no_keyboard_listener(monkeypatch):
    captured = {}

    class FakeRunner:
        def __init__(self, **kw):
            captured.update(kw)
            self.metrics = SimpleNamespace(aborted=False, abort_reason="")

        def run(self):
            pass

        def status_snapshot(self):
            return {}

    monkeypatch.setattr(launcher_mod, "LiveMatchRunner", FakeRunner)
    fake = SimpleNamespace(_run_config=pr.LiveMatchConfig(), _log=lambda *a: None,
                           _ui_queue=SimpleNamespace(put=lambda *a: None), _write_run_record=lambda *a: None,
                           _set_run_state=lambda *a: None, runner=None)
    launcher_mod.GSBLauncher._run_training(fake, SimpleNamespace(key_safety_result=None), None, "ckpt", True)
    # kickoff and stop are launcher buttons: the runner starts no keyboard listener
    f = captured["factories"]
    assert f.keyboard_listener is False and f.operator_keys is None
    assert f.source is None and f.backend is None and f.f10_pressed is None      # everything else: real defaults


def test_one_f9_event_reaches_both_the_launcher_and_the_runner(tmp_path, checkpoint, monkeypatch):
    r = _keys_rig(tmp_path, checkpoint, monkeypatch, script={2: _press(VK_F9)}, max_frames=3)
    check = KickoffKeyCheck(r.keys, poll=None)                  # the launcher's reader, own cursor
    metrics = r.runner.run()
    check.update()
    assert metrics.extra["kickoff_mark"]["received_via"] == "keyboard_event" and check.passed


def test_start_bot_needs_no_f9_key_check():
    approved = av.load_approved_values()
    fake = SimpleNamespace(_config_error=None, approved=approved, config=load_config(),
                           _field_untrained=lambda: True, accept_field_var=SimpleNamespace(get=lambda: True))
    blockers = launcher_mod.GSBLauncher.live_blockers(fake, True)
    assert not any("F9" in b or "key" in b.lower() for b in blockers), blockers


# -- 9 marker persistence -------------------------------------------------------------
def test_the_kickoff_marker_persists_for_the_whole_run(tmp_path, checkpoint, monkeypatch):
    r = _keys_rig(tmp_path, checkpoint, monkeypatch, script={2: _press(VK_F9)}, max_frames=8)
    marks = []
    tracker = r.runner.factories.tracker

    def watching_tracker(*a, **k):
        t = tracker(*a, **k)
        update = t.update

        def update_and_look(vision):
            marks.append((r.runner._kickoff_mark_t, r.runner._orientation_monitor.kickoff_mark_s))
            return update(vision)

        t.update = update_and_look
        return t

    r.runner.factories.tracker = watching_tracker
    r.runner.run()
    after = [m for m in marks if m[0] is not None]
    assert len(after) >= 6 and len({m[0] for m in after}) == 1                 # set once, never reset
    assert all(m[1] in (None, m[0]) for m in after) and after[-1][1] == after[-1][0]


# -- 10-11 orientation evidence --------------------------------------------------------
def _approved_evidence() -> OrientationEvidenceLimits:
    if not av.APPROVED_VALUES_PATH.is_file():
        pytest.skip("no operator approval file")
    raw = json.loads(av.APPROVED_VALUES_PATH.read_text(encoding="utf-8"))["orientation_evidence"]
    return OrientationEvidenceLimits(kickoff_frames=raw["kickoff_frames"], kickoff_window_s=raw["kickoff_window_s"])


def _frame(m, t, *, valid=True, sign=1):
    m.begin_frame(t)
    return m.observe({"calibration_valid": valid, "car_cm": (sign * 1000.0, 0.0), "opponent_cm": (-sign * 1000.0, 0.0)})


def test_f9_alone_never_confirms_ten_consecutive_valid_frames_do():
    limits = _approved_evidence()
    assert limits.kickoff_frames == 10
    o = FieldOrientation(RIGHT, "orange", True)
    m = OrientationMonitor(o, limits)
    sign = o.defended_sign
    m.mark_kickoff(1.0)
    assert m.state == "CONFIGURED_UNVERIFIED"                                   # the mark opens a window only
    for i in range(4):
        _frame(m, 1.1 + i * 0.05, sign=sign)
    _frame(m, 1.35, valid=False, sign=sign)                                     # an invalid frame breaks the run
    for i in range(9):
        assert _frame(m, 1.4 + i * 0.05, sign=sign) == "CONFIGURED_UNVERIFIED"
    assert _frame(m, 1.9, sign=sign) == "CONFIRMED"                              # the 10th consecutive one


def test_a_mirrored_orientation_stays_blocked_even_after_f9(tmp_path, checkpoint, monkeypatch):
    r = _keys_rig(tmp_path, checkpoint, monkeypatch, script={2: _press(VK_F9)}, duration_s=0.4, max_frames=0)
    r.player_sign = -1                                                           # the car is in the other half
    metrics = r.runner.run()
    assert metrics.extra["kickoff_mark"]["received_via"] == "keyboard_event"
    assert r.runner._orientation_monitor.contradicted and metrics.control_applies == 0
    assert r.backend.down == set()


def test_f9_without_a_verified_calibration_gives_no_control(tmp_path, checkpoint, monkeypatch):
    r = _keys_rig(tmp_path, checkpoint, monkeypatch, script={2: _press(VK_F9)}, duration_s=0.4, max_frames=0)
    monkeypatch.setattr(pr, "ScFieldCalibration", RealScFieldCalibration)
    metrics = r.runner.run()                                                     # the real model never verifies
    assert r.runner._kickoff_mark_t is not None
    assert not r.runner._orientation_monitor.confirmed and metrics.control_applies == 0


# -- 12 F10 / STOP ------------------------------------------------------------------
def test_an_f10_keyboard_event_stops_and_releases_every_key(tmp_path, checkpoint, monkeypatch):
    r = _keys_rig(tmp_path, checkpoint, monkeypatch, script={2: _press(VK_F9), 7: _press(VK_F10)}, max_frames=500)
    metrics = r.runner.run()
    assert metrics.f10_stop and metrics.extra["f10_via"] == "keyboard_event"
    assert metrics.control_applies >= 3 and any(down for _vk, down, _fg in r.backend.events)
    assert r.backend.down == set() and metrics.control_applies < 10            # within one iteration


def test_the_f10_key_state_path_is_unchanged(tmp_path, checkpoint, monkeypatch):
    r = _keys_rig(tmp_path, checkpoint, monkeypatch, script={2: _press(VK_F9)}, max_frames=500)
    r.runner.factories.f10_pressed = lambda: r.runner.metrics.control_applies >= 3
    metrics = r.runner.run()
    assert metrics.f10_stop and metrics.extra["f10_via"] == "key_state" and r.backend.down == set()


def test_f9_and_f10_in_one_batch_are_both_handled(tmp_path, checkpoint, monkeypatch):
    r = _keys_rig(tmp_path, checkpoint, monkeypatch, script={2: _press(VK_F9) + _press(VK_F10)}, max_frames=500)
    metrics = r.runner.run()
    km = metrics.extra["kickoff_mark"]
    assert km["received_via"] == "keyboard_event" and metrics.f10_stop and metrics.control_applies == 0
    assert r.backend.down == set()


def test_stop_bot_releases_every_key(tmp_path, checkpoint, monkeypatch):
    r = _keys_rig(tmp_path, checkpoint, monkeypatch, script={2: _press(VK_F9)}, max_frames=500)
    original = r.runner.policy.act

    def act(*a, **k):
        if r.runner.metrics.control_applies >= 3:
            r.runner.request_stop("user_stop")
        return original(*a, **k)

    r.runner.policy = SimpleNamespace(obs_dim=52, act=act)
    r.runner.run()
    assert r.session.stop_reason == "user_stop" and r.backend.down == set()


def test_the_listener_never_swallows_or_blocks_a_key():
    src = (ROOT / "live" / "kickoff_input.py").read_text(encoding="utf-8")
    proc = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "proc")
    returns = [n for n in ast.walk(proc) if isinstance(n, ast.Return)]
    assert len(returns) == 1 and "CallNextHookEx" in ast.unparse(returns[0])
    assert "SendInput" not in src and "keybd_event" not in src                    # it never sends input


# -- diagnostics --------------------------------------------------------------------------
def test_focus_loss_records_which_process_took_the_foreground(tmp_path, checkpoint, monkeypatch):
    r = _keys_rig(tmp_path, checkpoint, monkeypatch, duration_s=2.0, max_frames=0)
    r.runner.factories.foreground_info = lambda: {"process": "HPHotkeyNotification.exe", "window_class": "X"}
    make = r.runner.factories.source

    def source():
        src = make()
        read = src.read

        def read_then_lose_focus():
            pkt = read()
            if src.n == 3:
                r.backend.fg = OTHER
            return pkt

        src.read = read_then_lose_focus
        return src

    r.runner.factories.source = source
    metrics = r.runner.run()
    assert metrics.abort_reason == "focus_lost"
    assert metrics.extra["focus_lost_to"] == {"process": "HPHotkeyNotification.exe", "window_class": "X"}


def test_the_panel_names_a_key_received_instead_of_f9_and_an_unavailable_listener():
    km = {"f9_presses_before_prompt": 0, "other_special_keys": {"VOLUME_MUTE": 2},
          "listener": {"listener": "unavailable", "problem": "x"}}
    ro = {"state": "CONFIGURED_UNVERIFIED", "reason": "orientation_awaiting_kickoff_mark"}
    text = build_panel(launcher_config=load_config(), live_config=pr.LiveMatchConfig(field="scfield"), model_info={},
                       orientation_confirmed=True, snapshot={"orientation": ro, "kickoff_mark": km})["orientation"].text
    assert "VOLUME_MUTE instead of F9" in text and "hold Fn" in text and "key state only" in text
    assert other_key_hint({}) == ""


def test_the_incident_path_poll_only_never_marks_a_press_missing_from_the_key_state(tmp_path, checkpoint,
                                                                                     monkeypatch):
    """The incident reproduced: a press that never shows in GetAsyncKeyState
    (swallowed below the application, or shorter than one iteration) never
    marked with the key-state poll alone; the event path receives it."""
    r = _keys_rig(tmp_path, checkpoint, monkeypatch, script={3: _press(VK_F9)}, duration_s=0.4, max_frames=0)
    r.runner.factories.operator_keys = None                    # the pre-fix input path: key-state poll only
    metrics = r.runner.run()
    km = metrics.extra["kickoff_mark"]
    assert km["f9_presses_seen"] == 0 and r.runner._kickoff_mark_t is None and metrics.control_applies == 0
    assert km["listener"] == {"listener": "not_used"}


def test_focus_loss_pauses_and_the_run_resumes_when_bluestacks_is_back(tmp_path, checkpoint, monkeypatch):
    """GSB-FOCUS-PAUSE.md: with pause_on_focus_loss the run does not end; nothing
    is sent while another window is in front, and control resumes after."""
    r = _keys_rig(tmp_path, checkpoint, monkeypatch, duration_s=3.0, max_frames=0)
    r.runner.config.pause_on_focus_loss = True
    r.runner.factories.foreground_info = lambda: {"process": "claude.exe", "window_class": "X"}
    make = r.runner.factories.source
    fg_home = r.backend.fg

    def source():
        src = make()
        read = src.read

        def read_with_a_focus_gap():
            pkt = read()
            if src.n == 3:
                r.backend.fg = OTHER
            elif src.n == 9:
                r.backend.fg = fg_home
            return pkt

        src.read = read_with_a_focus_gap
        return src

    r.runner.factories.source = source
    metrics = r.runner.run()
    assert metrics.abort_reason != "focus_lost" and not metrics.aborted
    pauses = metrics.extra["focus_pauses"]
    assert pauses["count"] >= 1 and pauses["to"][0]["process"] == "claude.exe"
    assert "focus_regained" in metrics.release_reasons
    # the run ended normally (its own stop), never by a focus lockout
    assert r.runner.controller.session.stop_reason != "focus_lost_pre_send"
