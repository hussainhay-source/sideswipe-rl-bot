"""ACTIVE / RECOVERY / SAFE HOLD (live/recovery.py and its wiring in the runner).

Every RecoveryLimits value here is a TEST value: nothing validates or approves
recovery movement for the real game (it is disabled by default).
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import live.policy_runner as pr  # noqa: E402
from live import recovery as rc  # noqa: E402
from live import safe_control as sc  # noqa: E402
from live.recovery import RecoveryContext, RecoveryLimits, decide  # noqa: E402
from test_orientation import checkpoint  # noqa: E402,F401
from test_runtime_reliability import BALL_BOX, CAR_BOX, Harness  # noqa: E402

TEST_RECOVERY = RecoveryLimits(max_prediction_age_s=0.5, standoff_cm=300.0, arrival_tolerance_cm=50.0)
VK = {name: vk for vk, name in sc.VK_NAMES.items()}


def ctx(**kw) -> RecoveryContext:
    base = dict(frame_fresh=True, calibration_verified=True, orientation_confirmed=True, defended_sign=1,
                player_ok=True, car_x_cm=1500.0, car_bottom_cm=5.0, ball_status="predicted", ball_age_frames=5,
                ball_since_measured_s=0.15, ball_x_cm=0.0, cm_per_diameter=286.0, half_width_cm=2129.4575,
                car_half_length_cm=85.0)
    base.update(kw)
    return RecoveryContext(**base)


# ---------------------------------------------------------------------------
# the decision (pure)
# ---------------------------------------------------------------------------
def test_recovery_movement_is_disabled_without_validated_limits():
    for limits in (None, RecoveryLimits(), RecoveryLimits(0.5, 300.0, None)):
        d = decide(limits, ctx())
        assert d.action == "release" and d.reason == "recovery_movement_not_validated"
        assert d.state == rc.CONTROL_SAFE_HOLD


def test_temporary_ball_loss_with_valid_player_moves_toward_the_own_goal_side():
    d = decide(TEST_RECOVERY, ctx())
    assert d.action == "move" and d.state == rc.CONTROL_RECOVERY
    assert d.steer == -1.0                                          # toward the target (screen left)
    expected = 0.0 + 1 * (300.0 + 0.28 * 286.0)                     # ball + standoff + p90 uncertainty
    assert abs(d.target_x_cm - expected) < 1e-6
    mirrored = decide(TEST_RECOVERY, ctx(defended_sign=-1, car_x_cm=-1500.0))
    assert mirrored.action == "move" and mirrored.steer == 1.0 and mirrored.target_x_cm < 0


def test_uncertainty_grows_with_prediction_age_and_pushes_the_target_back():
    us, ts = [], []
    for age in (2, 5, 10, 20, 30):
        d = decide(RecoveryLimits(10.0, 300.0, 50.0), ctx(ball_age_frames=age))
        us.append(d.uncertainty_cm)
        ts.append(d.target_x_cm)
    assert us == sorted(us) and len(set(us)) == len(us)
    assert ts == sorted(ts)                                          # further from the ball when less certain
    assert rc.ball_prediction_p90_diam(7) == pytest.approx((0.33 + 0.44) / 2)
    assert rc.ball_prediction_p90_diam(31) is None and rc.ball_prediction_p90_diam(0) is None


def test_the_maximum_prediction_age_ends_recovery():
    assert decide(TEST_RECOVERY, ctx(ball_since_measured_s=0.51)).reason == "prediction_too_old"
    assert decide(RecoveryLimits(10.0, 300.0, 50.0), ctx(ball_age_frames=31)).reason == "prediction_too_old"
    assert decide(TEST_RECOVERY, ctx(ball_status="measured")).reason == "no_ball_prediction"
    assert decide(TEST_RECOVERY, ctx(ball_since_measured_s=None)).reason == "no_ball_prediction"


@pytest.mark.parametrize("override, reason", [
    ({"player_ok": False}, "player_localization_invalid"),
    ({"car_x_cm": None}, "player_localization_invalid"),
    ({"car_bottom_cm": 60.0}, "car_not_grounded"),
    ({"car_bottom_cm": None}, "car_not_grounded"),
    ({"orientation_confirmed": False}, "orientation_not_confirmed"),
    ({"defended_sign": 0}, "orientation_not_confirmed"),
    ({"calibration_verified": False}, "calibration_not_verified"),
    ({"frame_fresh": False}, "frame_not_fresh"),
])
def test_invalid_player_orientation_calibration_or_frame_release_everything(override, reason):
    d = decide(TEST_RECOVERY, ctx(**override))
    assert d.action == "release" and d.reason == reason and d.steer == 0.0


def test_never_drive_through_the_uncertain_ball_and_hold_when_arrived():
    behind = decide(TEST_RECOVERY, ctx(car_x_cm=-800.0))            # car on the attacking side
    assert behind.action == "hold" and behind.reason == "car_not_on_own_goal_side"
    inside_band = decide(TEST_RECOVERY, ctx(car_x_cm=50.0))         # within the ball's uncertainty
    assert inside_band.action == "hold"
    at = decide(TEST_RECOVERY, ctx(car_x_cm=0.28 * 286.0 + 300.0 + 20.0))
    assert at.action == "hold" and at.reason == "at_recovery_position"


def test_the_target_stays_inside_the_field():
    d = decide(RecoveryLimits(10.0, 3000.0, 50.0), ctx(ball_x_cm=1500.0, car_x_cm=1800.0))
    assert d.target_x_cm == pytest.approx(2129.4575 - 85.0)


# ---------------------------------------------------------------------------
# the runner wiring (fake pipeline, real loop, real SafeController and gates)
# ---------------------------------------------------------------------------
class FakeCalibration:
    spec = SimpleNamespace(half_width_cm=2129.4575)
    cm_per_diameter = 286.0

    def valid_for(self, index):
        return True

    @staticmethod
    def world_x_cm(u):
        return (200.0 - u) * 25.0             # ball centre (u=200) -> 0 cm, car (u=140) -> 1500 cm

    def to_cm(self, px, py):
        return self.world_x_cm(px), 5.0       # grounded


def harness(tmp_path, checkpoint, *, recovery=TEST_RECOVERY, confirmed=True, limits=None, max_frames=500,
            ready=5):
    h = Harness(tmp_path, checkpoint, max_frames=max_frames, limits=limits)
    h.runner.config.recovery_limits = recovery
    h.runner.config.required_ready_streak = ready
    monitor = SimpleNamespace(confirmed=confirmed, orientation=SimpleNamespace(defended_sign=1))
    h.runner._recovery_inputs = lambda: (FakeCalibration(), monitor)
    h.intents = []
    original = sc.SafeController.apply

    def spy(controller, intent):
        h.intents.append((h.runner._control_state, intent))
        h.frame_log.append((len(h.frames), h.runner._control_state, intent))
        return original(controller, intent)

    h.frame_log = []

    return h, spy


def _recovery_intents(h):
    return [i for s, i in h.intents if s == rc.CONTROL_RECOVERY and i is not pr._RELEASE_INTENT]


def predicted_ball(h, frames, age=5):
    for n in frames:
        h.track_states[n] = {"ball": ("predicted", age, 5, 1, True)}


def test_runner_recovery_moves_with_steer_only_and_releases_on_the_way_out(tmp_path, checkpoint, monkeypatch):
    h, spy = harness(tmp_path, checkpoint, max_frames=12)
    monkeypatch.setattr(sc.SafeController, "apply", spy)
    predicted_ball(h, range(3, 9))                                   # ~0.2 s of ball-only loss
    metrics = h.run()
    moves = [i for i in h.intents if i[0] == rc.CONTROL_RECOVERY]
    assert metrics.extra["recovery_moves"] >= 4
    for intent in _recovery_intents(h):
        assert intent.steer == -1.0 and intent.move_y == 0.0 and not intent.jump and not intent.boost
    downs = {vk for vk, down, _fg in h.backend.events if down}
    assert VK["A"] in downs
    assert metrics.tracking_rejections.get("ball_predicted_too_many_frames", 0) >= 4
    # the first good frame released the recovery keys before the re-entry streak
    assert metrics.release_reasons.get("recovery_ended") == 1
    assert moves


def test_five_good_frames_are_needed_before_active_resumes(tmp_path, checkpoint, monkeypatch):
    h, spy = harness(tmp_path, checkpoint, max_frames=4)
    monkeypatch.setattr(sc.SafeController, "apply", spy)
    predicted_ball(h, range(7, 10))                                  # frames 7-9: ball-only loss
    h.run()
    log = h.frame_log
    recovery_frames = sorted({n for n, s, i in log if s == rc.CONTROL_RECOVERY and i is not pr._RELEASE_INTENT})
    assert recovery_frames == [7, 8, 9]
    releases = [n for n, s, i in log if i is pr._RELEASE_INTENT]
    assert 10 in releases                                            # first good frame: recovery keys up at once
    policy_after = [n for n, s, i in log if n > 9 and i is not pr._RELEASE_INTENT]
    assert policy_after and min(policy_after) == 14                  # frames 10-14 = 5 good frames, then ACTIVE
    assert all(s == rc.CONTROL_ACTIVE for n, s, i in log if n >= 14 and i is not pr._RELEASE_INTENT)


def test_invalid_player_localization_releases_immediately(tmp_path, checkpoint, monkeypatch):
    h, spy = harness(tmp_path, checkpoint, max_frames=500)
    monkeypatch.setattr(sc.SafeController, "apply", spy)
    for n in range(3, 200):
        h.track_states[n] = {"ball": ("predicted", 5, 5, 1, True), "player": ("predicted", 5, 5, 2, True)}
    metrics = h.run()
    assert "recovery_moves" not in metrics.extra
    assert h.runner._recovery_stats.reasons.get("player_localization_invalid", 0) > 0
    assert metrics.abort_reason == "vision_lost_sustained"


def test_invalid_orientation_releases_immediately(tmp_path, checkpoint, monkeypatch):
    h, spy = harness(tmp_path, checkpoint, confirmed=False)
    monkeypatch.setattr(sc.SafeController, "apply", spy)
    predicted_ball(h, range(3, 200))
    metrics = h.run()
    assert "recovery_moves" not in metrics.extra
    assert h.runner._recovery_stats.reasons.get("orientation_not_confirmed", 0) > 0


def test_the_maximum_prediction_age_ends_recovery_movement(tmp_path, checkpoint, monkeypatch):
    h, spy = harness(tmp_path, checkpoint)
    monkeypatch.setattr(sc.SafeController, "apply", spy)
    predicted_ball(h, range(3, 200))                                  # 0.033 s frames: 0.5 s after ~15 frames
    metrics = h.run()
    moves = metrics.extra["recovery_moves"]
    assert 10 <= moves <= 16
    assert h.runner._recovery_stats.reasons.get("prediction_too_old", 0) > 0
    assert metrics.abort_reason == "vision_lost_sustained"
    assert h.backend.down == set()                                      # every key up at the end


def test_the_run_ends_after_sustained_loss_even_while_recovering(tmp_path, checkpoint, monkeypatch):
    h, spy = harness(tmp_path, checkpoint, recovery=RecoveryLimits(100.0, 300.0, 50.0),
                     limits={"sustained_loss_s": 6.0}, max_frames=1000)
    monkeypatch.setattr(sc.SafeController, "apply", spy)
    predicted_ball(h, range(3, 1000))
    metrics = h.run()
    assert metrics.abort_reason == "vision_lost_sustained"
    lost_frames = metrics.tracking_rejections["ball_predicted_too_many_frames"]
    assert 6.0 / 0.033 - 2 <= lost_frames <= 6.0 / 0.033 + 3            # ~6 s, not longer
    assert metrics.extra["recovery_moves"] > 100 and h.backend.down == set()


def test_f10_stops_immediately_during_recovery(tmp_path, checkpoint, monkeypatch):
    h, spy = harness(tmp_path, checkpoint, recovery=RecoveryLimits(100.0, 300.0, 50.0))
    monkeypatch.setattr(sc.SafeController, "apply", spy)
    predicted_ball(h, range(3, 400))
    calls = {"n": 0}

    def f10():
        calls["n"] += 1
        return h.runner._recovery_engaged and calls["n"] > 8

    h.runner.factories.f10_pressed = f10
    metrics = h.run()
    assert metrics.f10_stop and h.backend.down == set()
    assert metrics.extra["recovery_moves"] >= 1


def test_stop_bot_stops_immediately_during_recovery(tmp_path, checkpoint, monkeypatch):
    h, spy = harness(tmp_path, checkpoint, recovery=RecoveryLimits(100.0, 300.0, 50.0))
    monkeypatch.setattr(sc.SafeController, "apply", spy)
    predicted_ball(h, range(3, 400))
    h.tracker_hooks[12] = lambda: h.runner.request_stop("user_stop")
    metrics = h.run()
    assert h.session.stop_reason == "user_stop" and h.backend.down == set()
    assert metrics.extra["recovery_moves"] >= 1


def test_disabled_recovery_keeps_the_old_behaviour(tmp_path, checkpoint, monkeypatch):
    h, spy = harness(tmp_path, checkpoint, recovery=None)
    monkeypatch.setattr(sc.SafeController, "apply", spy)
    predicted_ball(h, range(3, 200))
    metrics = h.run()
    assert "recovery_moves" not in metrics.extra and metrics.abort_reason == "vision_lost_sustained"
    assert h.runner._recovery_stats.reasons.get("recovery_movement_not_validated", 0) > 0
    assert h.runner.status_snapshot()["recovery_enabled"] is False
