"""Automatic kickoff mark (live/kickoff_detect.py) - unit, real-recording
replay and runner integration.  Offline: fake pipeline, no input."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import live.policy_runner as pr
import test_orientation as to
from live.kickoff_detect import KickoffDetector, KickoffDetectLimits
from test_calibration_pipeline import FakeVerified, _scfield_rig
from test_orientation import checkpoint  # noqa: F401


def _feed(det, seconds, *, ball_x=-110.0, player_x=935.0, valid=True, dt=1 / 30, t0=0.0, jitter=0.0):
    fired = []
    n = int(round(seconds / dt))
    for i in range(n):
        t = t0 + i * dt
        j = jitter * ((-1) ** i)
        if det.update(t, horizontal_valid=valid, ball_x=None if ball_x is None else ball_x + j,
                      player_x=None if player_x is None else player_x + j):
            fired.append(round(t, 3))
    return fired


# -- unit -------------------------------------------------------------------------
@pytest.mark.parametrize("player_x", [935.0, -1155.0, 1770.0, -1990.0])   # near / far, either side of the ball
def test_fires_once_for_a_still_kickoff_configuration(player_x):
    det = KickoffDetector()
    fired = _feed(det, 2.0, player_x=player_x, jitter=5.0)
    assert len(fired) == 1 and 0.45 <= fired[0] <= 0.6                     # after the 0.5 s hold, once


@pytest.mark.parametrize("ball_x", [-110.0, 110.0])
def test_does_not_assume_the_orientation(ball_x):
    assert len(_feed(KickoffDetector(), 1.0, ball_x=ball_x, player_x=ball_x + 1045.0)) == 1
    assert len(_feed(KickoffDetector(), 1.0, ball_x=ball_x, player_x=ball_x - 1045.0)) == 1


@pytest.mark.parametrize("kw", [
    {"ball_x": 400.0, "player_x": 1445.0},       # the ball is not at the centre
    {"player_x": 400.0},                         # not a spawn distance (mid-play)
    {"player_x": 1450.0},                        # between the two spawn distances
    {"ball_x": None},                            # no measured ball
    {"player_x": None},                          # no measured player
    {"valid": False},                            # no horizontal calibration
])
def test_does_not_fire_without_the_kickoff_configuration(kw):
    assert _feed(KickoffDetector(), 3.0, **kw) == []


def test_does_not_fire_while_the_player_or_ball_moves():
    det = KickoffDetector()
    fired = []
    for i in range(90):
        t = i / 30
        if det.update(t, horizontal_valid=True, ball_x=-110.0, player_x=900.0 + 6.0 * i):   # 180 cm/s
            fired.append(t)
    assert fired == []
    det = KickoffDetector()
    assert not any(det.update(i / 30, horizontal_valid=True, ball_x=-200.0 + 4.0 * i, player_x=935.0 + 4.0 * i)
                   for i in range(90))                                       # the ball rolls through the centre


def test_needs_the_full_hold_and_enough_frames():
    assert _feed(KickoffDetector(), 0.4) == []                               # shorter than the hold
    sparse = KickoffDetector(KickoffDetectLimits(min_frames=8))
    assert _feed(sparse, 2.0, dt=0.2) == []                                  # 3 frames per hold: too few


def test_rearms_only_after_the_kickoff_is_over():
    det = KickoffDetector()
    assert len(_feed(det, 2.0)) == 1
    assert _feed(det, 2.0, t0=2.0) == []                                     # same countdown: no second mark
    _feed(det, 0.5, t0=4.0, ball_x=1500.0, player_x=200.0)                   # the ball left the centre
    assert len(_feed(det, 2.0, t0=5.0)) == 1                                 # the next kickoff


# -- real recording -----------------------------------------------------------------
def test_replay_on_the_real_recording_marks_only_kickoffs_and_never_confirms_a_mirror():
    from evaluation import auto_kickoff_replay as rp

    if not rp.RECORDING.is_file():
        pytest.skip("recording not present")
    r = rp.run()
    assert r["evidence_limits"]["kickoff_frames"] == 10
    assert r["false_marks"] == 0 and r["kickoffs_detected"] >= 4
    assert r["mirrored_confirmations"] == 0
    for m in r["marks"]:
        assert m["evidence_correct_orientation"]["state"] == "CONFIRMED"
        assert m["evidence_mirrored_orientation"]["state"] == "CONTRADICTED"


# -- runner -------------------------------------------------------------------------------
CENTER_BALL = (100.0, 263.0, 180.0, 337.0)   # u = 140 -> x = 0 with FakeVerified; player u = 240 -> +1000 cm


def _rig(tmp_path, checkpoint, monkeypatch, *, centered=True, auto=True, **kw):
    monkeypatch.setattr(pr, "ScFieldCalibration", FakeVerified)
    if centered:
        monkeypatch.setattr(to, "BALL", CENTER_BALL)
    r = _scfield_rig(tmp_path, checkpoint, kickoff_mark=False, kickoff_pressed=lambda: False, **kw)
    r.runner.config.auto_kickoff = auto
    return r


def test_the_runner_marks_the_kickoff_automatically_and_controls_after_the_evidence(tmp_path, checkpoint,
                                                                                    monkeypatch):
    r = _rig(tmp_path, checkpoint, monkeypatch, max_frames=4, duration_s=5.0)
    metrics = r.runner.run()
    km = metrics.extra["kickoff_mark"]
    assert km["auto_kickoff_enabled"] and km["received_via"] == "auto" and km["marked_at_loop_s"] >= 0.45
    assert r.runner._orientation_monitor.confirmed and metrics.control_applies == 4
    assert r.runner.status_snapshot()["auto_kickoff"]["fires"] == 1
    assert r.backend.down == set()


def test_without_auto_kickoff_nothing_is_marked(tmp_path, checkpoint, monkeypatch):
    r = _rig(tmp_path, checkpoint, monkeypatch, auto=False, duration_s=0.8, max_frames=0)
    metrics = r.runner.run()
    assert not metrics.extra["kickoff_mark"]["auto_kickoff_enabled"]
    assert r.runner._kickoff_mark_t is None and metrics.control_applies == 0


def test_no_kickoff_configuration_means_no_mark_and_no_control(tmp_path, checkpoint, monkeypatch):
    r = _rig(tmp_path, checkpoint, monkeypatch, centered=False, duration_s=0.8, max_frames=0)   # ball at +600 cm
    metrics = r.runner.run()
    assert r.runner._kickoff_mark_t is None and metrics.control_applies == 0
    assert metrics.safety_gate_reasons.get("orientation_unverified", 0) > 0


def test_an_automatic_mark_never_confirms_a_mirrored_orientation(tmp_path, checkpoint, monkeypatch):
    r = _rig(tmp_path, checkpoint, monkeypatch, duration_s=1.5, max_frames=0)
    r.player_sign = -1                                                        # player at -1000: wrong half
    metrics = r.runner.run()
    assert metrics.extra["kickoff_mark"]["received_via"] == "auto"
    assert r.runner._orientation_monitor.contradicted and metrics.control_applies == 0 and r.backend.down == set()


def test_the_kickoff_button_still_works_with_auto_kickoff_on(tmp_path, checkpoint, monkeypatch):
    r = _rig(tmp_path, checkpoint, monkeypatch, centered=False, max_frames=3, duration_s=5.0)
    make = r.runner.factories.source

    def source():
        src = make()
        read = src.read

        def read_and_click():
            pkt = read()
            if src.n == 3:
                r.runner.request_kickoff("button")
            return pkt

        src.read = read_and_click
        return src

    r.runner.factories.source = source
    metrics = r.runner.run()
    assert metrics.extra["kickoff_mark"]["received_via"] == "button" and metrics.control_applies == 3


def test_the_launcher_turns_auto_kickoff_on_for_scfield_only():
    import live.launcher as L
    from live import approved_values as av

    for field, expected in (("scfield", True), ("basic_legacy", False)):
        fake = SimpleNamespace(config=SimpleNamespace(field=field), accept_field_var=None,
                               approved=av.ApprovedValues(path="x"), _log=lambda *a: None)
        assert L.GSBLauncher._live_match_config(fake, test_run=False).auto_kickoff is expected


# -- retry after an expired kickoff window (opt-in; S.C. Field in the launcher) -------------
def test_the_monitor_rearms_only_after_an_expired_window_and_keeps_nothing():
    from live.orientation import FieldOrientation, OrientationEvidenceLimits, OrientationMonitor

    o = FieldOrientation(to.RIGHT, "orange", True)
    m = OrientationMonitor(o, OrientationEvidenceLimits(kickoff_frames=3, kickoff_window_s=0.5))
    s = o.defended_sign
    m.mark_kickoff(1.0)
    for t in (1.1, 1.2):
        m.begin_frame(t)
        m.observe({"calibration_valid": True, "car_cm": (s * 900.0, 0.0), "opponent_cm": (-s * 900.0, 0.0)})
    m.begin_frame(1.7)                                                        # the window closes: 2 of 3 frames
    assert m.expired and m.rearm_after_expiry()
    assert m.state == "CONFIGURED_UNVERIFIED" and m.kickoff_mark_s is None and m.player_x == []
    m.begin_frame(2.0)
    assert m.reason == "orientation_awaiting_kickoff_mark"                    # a new mark is needed
    m.mark_kickoff(3.0)
    states = []
    for t in (3.1, 3.2, 3.3):
        m.begin_frame(t)
        states.append(m.observe({"calibration_valid": True, "car_cm": (s * 900.0, 0.0),
                                 "opponent_cm": (-s * 900.0, 0.0)}))
    assert states == ["CONFIGURED_UNVERIFIED", "CONFIGURED_UNVERIFIED", "CONFIRMED"]   # 3 new frames
    assert m.summary()["kickoff_window"]["expired_windows"] == 1
    c = OrientationMonitor(o, OrientationEvidenceLimits(kickoff_frames=1, kickoff_window_s=1.0))
    c.mark_kickoff(1.0)
    c.begin_frame(1.1)
    c.observe({"calibration_valid": True, "car_cm": (-s * 900.0, 0.0), "opponent_cm": (s * 900.0, 0.0)})
    assert c.contradicted and not c.rearm_after_expiry()                       # a contradiction stays final


class _BlindFirst(FakeVerified):
    """Horizontal calibration unavailable for the first 0.5 s of the run."""
    t0 = None

    def horizontal_valid_for(self, i):
        import time

        _BlindFirst.t0 = _BlindFirst.t0 or time.perf_counter()
        return time.perf_counter() - _BlindFirst.t0 > 0.5 and super().horizontal_valid_for(i)


def _retry_rig(tmp_path, checkpoint, monkeypatch, *, retry, **kw):
    from live.orientation import OrientationEvidenceLimits

    _BlindFirst.t0 = None
    monkeypatch.setattr(pr, "ScFieldCalibration", _BlindFirst)
    r = _scfield_rig(tmp_path, checkpoint, kickoff_mark=False, kickoff_pressed=lambda: False,
                     evidence=OrientationEvidenceLimits(kickoff_frames=3, kickoff_window_s=0.2), **kw)
    r.runner.config.kickoff_retry_after_expiry = retry
    make = r.runner.factories.source
    clicks = []

    def source():
        import time

        src = make()
        read = src.read

        def read_and_click():
            pkt = read()
            blind = _BlindFirst.t0 is None or time.perf_counter() - _BlindFirst.t0 < 0.5
            if src.n == 3 or (not blind and r.runner.status_snapshot()["awaiting_kickoff_mark"]):
                clicks.append(r.runner.request_kickoff("button"))          # the first click, then the next kickoff
            return pkt

        src.read = read_and_click
        return src

    r.runner.factories.source = source
    return r, clicks


def test_with_retry_an_empty_window_waits_for_the_next_kickoff(tmp_path, checkpoint, monkeypatch):
    r, clicks = _retry_rig(tmp_path, checkpoint, monkeypatch, retry=True, max_frames=3, duration_s=5.0)
    metrics = r.runner.run()
    assert not metrics.aborted and metrics.extra["kickoff_mark"]["expired_windows"] == 1
    assert clicks.count(True) == 2 and r.runner._orientation_monitor.confirmed
    assert metrics.control_applies == 3 and r.backend.down == set()


def test_without_retry_an_empty_window_still_ends_the_run(tmp_path, checkpoint, monkeypatch):
    r, _ = _retry_rig(tmp_path, checkpoint, monkeypatch, retry=False, max_frames=3, duration_s=5.0)
    metrics = r.runner.run()
    assert metrics.abort_reason == "orientation_kickoff_window_expired" and metrics.control_applies == 0


def test_with_retry_a_contradiction_still_ends_the_run(tmp_path, checkpoint, monkeypatch):
    r = _rig(tmp_path, checkpoint, monkeypatch, duration_s=3.0, max_frames=0)
    r.runner.config.kickoff_retry_after_expiry = True
    r.player_sign = -1
    metrics = r.runner.run()
    assert metrics.abort_reason == "orientation_contradicted" and metrics.control_applies == 0
