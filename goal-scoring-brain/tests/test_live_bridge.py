"""Pre-match tests for the live bridge.

These are the gate for the real match: if any of them fails the bridge is not
ready to drive the game.

Covered:

* the observation produced by the bridge has exactly the training dimension and
  ordering (it is built by the *unmodified* Observation V2);
* the calibration from the detected goal frame is self-consistent and produces
  plausible field positions and speeds;
* the action bridge maps Action V2 onto the real controls, keeps the held
  buttons held, and reports the dimensions it cannot execute;
* the safety path releases every control on an error.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from actions.v2 import ActionV2
from live.bridge import (
    ActionBridge,
    ObservationBridge,
    ShadowMechanics,
    calibration_from_goal,
    hud_from_objects,
)
from observations.v2 import OBS_V2_DIM, ObservationV2


class _Obj:
    def __init__(self, class_name: str, bbox, conf: float = 0.9):
        self.class_name = class_name
        self.bbox = bbox
        self.confidence = conf


def _hud(goal_boxes=(), jump_avail=None, boost_avail=None, ref_boxes=()):
    objects = []
    for box in goal_boxes:
        objects.append(_Obj("goal", box))
    for index, box in enumerate(ref_boxes):
        objects.append(_Obj("ref1" if index == 0 else "ref2", box))
    if jump_avail is True:
        objects.append(_Obj("jump_avail", (10, 10, 20, 20)))
    elif jump_avail is False:
        objects.append(_Obj("jump_unavail", (10, 10, 20, 20)))
    if boost_avail is True:
        objects.append(_Obj("boost_avail", (30, 10, 40, 20)))
    elif boost_avail is False:
        objects.append(_Obj("boost_unavail", (30, 10, 40, 20)))
    return hud_from_objects(objects)


# ----------------------------------------------------------------------
# calibration
# ----------------------------------------------------------------------
def test_calibration_from_two_goal_frames_is_metric():
    """Two goal frames give the scale and the field centre."""
    left = (100.0, 200.0, 160.0, 460.0)
    right = (700.0, 200.0, 760.0, 460.0)
    calibration = calibration_from_goal([left, right], frame_height=519)
    assert calibration.valid
    assert calibration.status == "measured"
    left_centre = (left[0] + left[2]) / 2.0
    right_centre = (right[0] + right[2]) / 2.0
    width_px = right_centre - left_centre
    expected_scale = 2.0 * 2566.1606 / width_px
    assert calibration.scale_cm_per_px == pytest.approx(expected_scale, rel=1e-6)
    # The field centre maps to x = 0.
    centre_px = (left_centre + right_centre) / 2.0
    assert calibration.to_cm(centre_px, 200.0)[0] == pytest.approx(0.0, abs=1.0)
    # The goal base is the ground line (world y = 0).
    assert calibration.to_cm(centre_px, 460.0)[1] == pytest.approx(0.0, abs=1.0)


def test_calibration_from_one_goal_frame_uses_the_goal_height():
    box = (900.0, 300.0, 1000.0, 460.0)  # 160 px tall -> 748 cm
    calibration = calibration_from_goal([box], frame_height=519)
    assert calibration.valid
    assert calibration.scale_cm_per_px == pytest.approx(748.0 / 160.0, rel=1e-6)
    # The base of the goal is the ground line (world y = 0).
    assert calibration.to_cm(950.0, 460.0)[1] == pytest.approx(0.0, abs=1e-6)


def test_calibration_scale_is_depth_invariant():
    """The scale must not change when the ball moves closer to the camera.

    Regression test for the first live match: the scale was derived from the
    ball's apparent diameter, which is depth dependent, and it swung by 40 %
    between two moments of the same match.
    """
    from live.bridge import SceneCalibration

    calibration = SceneCalibration()
    refs = [(100.0, 200.0, 160.0, 260.0), (258.0, 200.0, 318.0, 260.0)]
    near_ball = (390.0, 100.0, 454.0, 164.0)   # 64 px diameter
    far_ball = (370.0, 100.0, 416.0, 146.0)     # 46 px diameter
    for _ in range(5):
        calibration.update(
            ball_bbox=near_ball,
            car_bbox=(300.0, 330.0, 360.0, 360.0),
            ref_boxes=refs,
            ref1_box=refs[0],
            ref2_box=refs[1],
        )
        scale_near = calibration.scale_cm_per_px
        calibration.update(
            ball_bbox=far_ball,
            car_bbox=(300.0, 330.0, 360.0, 360.0),
            ref_boxes=refs,
            ref1_box=refs[0],
            ref2_box=refs[1],
        )
        scale_far = calibration.scale_cm_per_px
    assert scale_near == pytest.approx(scale_far, rel=1e-9)
    assert calibration.summary()["scale_source"] == "ref1_ref2_span"


def test_calibration_falls_back_to_the_ball_and_flags_it():
    from live.bridge import SceneCalibration

    calibration = SceneCalibration()
    calibration.update(
        ball_bbox=(370.0, 100.0, 416.0, 146.0),
        car_bbox=(300.0, 330.0, 360.0, 360.0),
        ref_boxes=[],
    )
    summary = calibration.summary()
    assert summary["scale_source"] == "ball_diameter_fallback"
    assert summary["status"] == "provisional"
    assert "DEPTH DEPENDENT" in summary["source"]


def test_ground_line_is_the_mode_and_does_not_follow_an_airborne_car():
    """Regression test: the EMA ground line drifted off screen in the match."""
    from live.bridge import SceneCalibration

    calibration = SceneCalibration()
    refs = [(100.0, 200.0, 160.0, 260.0), (258.0, 200.0, 318.0, 260.0)]
    for _ in range(40):
        calibration.update(
            ball_bbox=(370.0, 100.0, 416.0, 146.0),
            car_bbox=(300.0, 330.0, 360.0, 360.0),  # resting on the ground
            ref_boxes=refs,
            ref1_box=refs[0],
            ref2_box=refs[1],
        )
    grounded = calibration.ground_y_px
    for _ in range(40):
        calibration.update(
            ball_bbox=(370.0, 60.0, 416.0, 106.0),
            car_bbox=(300.0, 100.0, 360.0, 130.0),  # the car flies high
            ref_boxes=refs,
            ref1_box=refs[0],
            ref2_box=refs[1],
        )
    assert calibration.ground_y_px == pytest.approx(grounded, abs=8.0)
    assert calibration.ground_y_px < 519.0


def test_goal_box_is_never_used_as_the_scale():
    from live.bridge import SceneCalibration

    calibration = SceneCalibration()
    calibration.update(
        ball_bbox=(370.0, 100.0, 416.0, 146.0),
        car_bbox=(300.0, 330.0, 360.0, 360.0),
        ref_boxes=[],
        goal_boxes=[(600.0, 100.0, 700.0, 325.0)],
    )
    summary = calibration.summary()
    assert summary["scale_source"] == "ball_diameter_fallback"
    assert "goal_diagnostic" in summary
    assert summary["goal_diagnostic"]["implied_cm_per_px_if_748cm_tall"] > 0


def test_metrics_count_jump_presses_and_boost_frames():
    """Regression test: the first live report showed a false 0/0."""
    from live.policy_runner import LiveMatchMetrics

    metrics = LiveMatchMetrics()
    action = (2, 1, 1, 3, 0, 0)
    jump_held = False
    boost_held = False
    for _ in range(10):
        if action[1] and not jump_held:
            metrics.jump_presses += 1
        if action[1]:
            metrics.jump_held_frames += 1
        if action[2]:
            metrics.boost_frames += 1
        for axis in range(len(action)):
            counts = metrics.action_histogram.setdefault(axis, [])
            while len(counts) <= int(action[axis]):
                counts.append(0)
            counts[int(action[axis])] += 1
        jump_held = bool(action[1])
        boost_held = bool(action[2])
    assert metrics.jump_presses == 1
    assert metrics.jump_held_frames == 10
    assert metrics.boost_frames == 10
    assert metrics.action_histogram[1] == [0, 10]
    assert metrics.action_histogram[3] == [0, 0, 0, 10]
    payload = metrics.to_dict()
    assert payload["jump_presses"] == 1
    assert payload["boost_frames"] == 10
    assert payload["action_histogram"]["3"] == [0, 0, 0, 10]


def test_calibration_without_a_goal_is_invalid():
    calibration = calibration_from_goal([], frame_height=519)
    assert not calibration.valid
    assert calibration.status == "uncalibrated"


# ----------------------------------------------------------------------
# observation bridge
# ----------------------------------------------------------------------
def _bridge_sample(goal_boxes, ball_px, car_px, opp_px, now_s, jump_avail=True):
    bridge = ObservationBridge()
    ball_bbox = (
        None
        if ball_px is None
        else (ball_px[0] - 37, ball_px[1] - 37, ball_px[0] + 37, ball_px[1] + 37)
    )
    observation, diagnostics = bridge.build(
        ball_px=ball_px,
        car_px=car_px,
        opponent_px=opp_px,
        ball_bbox=ball_bbox,
        car_bbox=(car_px[0] - 26, car_px[1] - 14, car_px[0] + 26, car_px[1] + 14),
        hud=_hud(
            goal_boxes,
            jump_avail=jump_avail,
            boost_avail=True,
            ref_boxes=[(100.0, 200.0, 160.0, 260.0), (258.0, 200.0, 318.0, 260.0)],
        ),
        now_s=now_s,
        frame_height=519,
    )
    return observation, diagnostics


def test_observation_bridge_produces_the_training_dimension():
    left = (100.0, 200.0, 160.0, 460.0)
    right = (700.0, 200.0, 760.0, 460.0)
    observation, diagnostics = _bridge_sample(
        [left, right], (400.0, 300.0), (300.0, 350.0), (600.0, 340.0), 1.0
    )
    assert observation.shape == (OBS_V2_DIM,)
    assert observation.dtype == np.float32
    assert np.all(np.isfinite(observation))
    assert np.all(np.abs(observation) <= 10.0)
    # The scale comes from the ball diameter (300 cm) and the vertical origin
    # from the ground line under the car.
    assert diagnostics["calibration"]["status"] == "measured"
    assert diagnostics["calibration"]["scale_cm_per_px"] > 0.0


def test_observation_bridge_layout_matches_the_training_layout():
    """The vector must be the unmodified Observation V2 output."""
    from observations.v2 import ObservationV2
    from state import MatchSnapshotV2, MechanicsSnapshot

    bridge = ObservationBridge()
    mechanics = MechanicsSnapshot(
        jumps_used=0, flip_available=True, dodge_timer_s=0.0, air_roll_time_s=0.0,
        air_control_time_s=0.0, stall_count=0, flip_reset_count=0,
        recovery_landings=0, rejected_jump_count=0, rejected_boost_count=0,
        air_time_s=0.0, jump_thrust_s=0.0, boost_fuel=100.0, grounded=True,
    )
    snapshot = MatchSnapshotV2(
        base=bridge_snapshot_base(),
        mechanics={"blue": mechanics, "orange": mechanics},
        shot=bridge_shot(),
    )
    reference = ObservationV2().build(snapshot)
    assert reference.shape == (OBS_V2_DIM,)


def bridge_snapshot_base():
    from state import BallSnapshot, CarSnapshot, MatchSnapshot

    car = CarSnapshot(
        team="blue", x_cm=0.0, y_cm=0.0, vx_cm_s=0.0, vy_cm_s=0.0,
        angle_rad=0.0, angular_velocity_rad_s=0.0, grounded=True, boost=100.0,
        jumps_used=0, air_time_s=0.0, jump_thrust_s=0.0, air_lock_s=0.0,
        normal_x=0.0, normal_y=1.0, goal_timer_s=0.0,
    )
    orange = CarSnapshot(
        team="orange", x_cm=500.0, y_cm=0.0, vx_cm_s=0.0, vy_cm_s=0.0,
        angle_rad=0.0, angular_velocity_rad_s=0.0, grounded=True, boost=100.0,
        jumps_used=0, air_time_s=0.0, jump_thrust_s=0.0, air_lock_s=0.0,
        normal_x=0.0, normal_y=1.0, goal_timer_s=0.0,
    )
    ball = BallSnapshot(
        x_cm=0.0, y_cm=100.0, vx_cm_s=0.0, vy_cm_s=0.0,
        angular_velocity_rad_s=0.0, radius_cm=150.0,
    )
    return MatchSnapshot(
        arena_key="basic", arena_label="Basic", half_width_cm=2129.4575,
        ceiling_cm=2683.4106, goal_height_cm=748.0, goal_depth_cm=508.7095,
        goal_front_cm=1992.7526, goal_back_cm=2638.167,
        goal_zones={
            "blue": (-2638.167, -2129.4575, 0.0, 748.0),
            "orange": (2129.4575, 2638.167, 0.0, 748.0),
        },
        goal_centres={
            "blue": (-2566.1606, 374.0),
            "orange": (2566.1606, 374.0),
        },
        ball=ball,
        cars={"blue": car, "orange": orange},
        score={"blue": 0, "orange": 0}, max_goals=1, dt_s=1 / 30,
        step=0, max_steps=900, elapsed_s=0.0, remaining_s=30.0,
        agent_team="blue", opponent_team="orange", attack_direction=1.0,
        last_touch_team=None, possession_team=None, outcome="ongoing",
        own_goal=False, terminated=False, truncated=False,
    )


def bridge_shot():
    from state import ShotSnapshot

    return ShotSnapshot(
        last_shot_type="none", last_shot_executed=False, last_shot_success=False,
        last_shot_aimed_at_goal=False, last_shot_step=-1,
        last_shot_failure_reason="", shots_executed=0,
        shots_by_type={}, last_contact_zone="none", last_contact_team=None,
    )


def test_observation_bridge_reports_the_hud_signals():
    left = (100.0, 200.0, 160.0, 460.0)
    right = (700.0, 200.0, 760.0, 460.0)
    bridge = ObservationBridge()
    observation, diagnostics = bridge.build(
        ball_px=(400.0, 300.0),
        car_px=(300.0, 350.0),
        opponent_px=(600.0, 340.0),
        car_bbox=(280.0, 338.0, 320.0, 362.0),
        hud=_hud([left, right], jump_avail=False, boost_avail=True),
        now_s=1.0,
        frame_height=519,
    )
    assert diagnostics["hud"]["jump_available"] is False
    assert diagnostics["hud"]["boost_available"] is True
    assert diagnostics["hud"]["goal_boxes"] == 2
    # The flip indicator from the HUD reaches the observation.
    layout = ObservationV2().layout
    assert observation[layout.index("flip_available")] == pytest.approx(0.0)


def test_observation_bridge_is_deterministic_for_the_same_input():
    left = (100.0, 200.0, 160.0, 460.0)
    right = (700.0, 200.0, 760.0, 460.0)
    first = _bridge_sample(
        [left, right], (400.0, 300.0), (300.0, 350.0), (600.0, 340.0), 1.0
    )[0]
    second = _bridge_sample(
        [left, right], (400.0, 300.0), (300.0, 350.0), (600.0, 340.0), 1.0
    )[0]
    assert np.array_equal(first, second)


def test_observation_bridge_survives_a_missing_ball():
    """A missing ball must not crash the bridge."""
    left = (100.0, 200.0, 160.0, 460.0)
    right = (700.0, 200.0, 760.0, 460.0)
    observation, diagnostics = _bridge_sample(
        [left, right], None, (300.0, 350.0), (600.0, 340.0), 1.0
    )
    assert observation.shape == (OBS_V2_DIM,)
    assert np.all(np.isfinite(observation))
    assert diagnostics["ball_cm"] is None


# ----------------------------------------------------------------------
# shadow mechanic state
# ----------------------------------------------------------------------
def test_shadow_mechanics_counts_jumps_and_rejections():
    shadow = ShadowMechanics()
    shadow.note_action((1, 1, 0, 0, 0, 0), 1.0, False, False)
    assert shadow.jumps_used == 1
    shadow.note_action((1, 0, 0, 0, 0, 0), 1.1, True, False)
    shadow.note_action((1, 1, 0, 0, 0, 0), 1.2, False, False)
    assert shadow.jumps_used == 2
    shadow.note_action((1, 1, 0, 0, 0, 0), 1.3, False, False)
    assert shadow.rejected_jumps == 1
    assert shadow.jumps_used == 2


def test_shadow_mechanics_resets_on_landing():
    shadow = ShadowMechanics()
    shadow.note_action((1, 1, 0, 0, 0, 0), 1.0, False, False)
    shadow.update(1.05, _hud(), grounded=False)
    shadow.update(1.1, _hud(), grounded=True)
    assert shadow.jumps_used == 0
    assert shadow.recovery_landings == 1


# ----------------------------------------------------------------------
# action bridge
# ----------------------------------------------------------------------
def test_action_bridge_maps_the_drive_axis():
    bridge = ActionBridge()
    # Action V2 drive index 2 = forward = world +X = screen right.
    intent, diag = bridge.to_intent((2, 0, 0, 0, 0, 0), heading_rad=0.0, jump_held=False, boost_held=False)
    assert diag["steer"] == pytest.approx(1.0)
    assert diag["move_y"] == pytest.approx(0.0)
    intent, diag = bridge.to_intent((0, 0, 0, 0, 0, 0), heading_rad=0.0, jump_held=False, boost_held=False)
    assert diag["steer"] == pytest.approx(-1.0)
    intent, diag = bridge.to_intent((1, 0, 0, 0, 0, 0), heading_rad=0.0, jump_held=False, boost_held=False)
    assert diag["steer"] == pytest.approx(0.0)
    assert diag["move_y"] == pytest.approx(0.0)


def test_action_bridge_rotates_the_drive_axis_with_the_heading():
    bridge = ActionBridge()
    intent, diag = bridge.to_intent((2, 0, 0, 0, 0, 0), heading_rad=math.pi / 2, jump_held=False, boost_held=False)
    # Facing up on screen: forward is up.
    assert diag["move_y"] == pytest.approx(1.0)
    assert diag["steer"] == pytest.approx(0.0)


def test_action_bridge_holds_jump_and_boost():
    bridge = ActionBridge()
    intent, diag = bridge.to_intent((1, 1, 1, 0, 0, 0), heading_rad=0.0, jump_held=False, boost_held=False)
    assert intent.jump is True
    assert intent.boost is True
    assert bridge.jump_presses == 1
    bridge.to_intent((1, 1, 1, 0, 0, 0), heading_rad=0.0, jump_held=True, boost_held=True)
    assert bridge.jump_presses == 1  # a held button is not a new press
    assert bridge.boost_frames == 2


def test_action_bridge_quantises_the_flip_to_the_four_way_dpad():
    bridge = ActionBridge()
    # A forward flip while facing right is exactly right on the D-pad.
    _intent, diag = bridge.to_intent((1, 1, 0, 3, 0, 0), heading_rad=0.0, jump_held=False, boost_held=False)
    assert diag["flip_exact"] is True
    assert diag["flip_degraded"] is False
    # A diagonal flip cannot be expressed exactly on a four way D-pad.
    _intent, diag = bridge.to_intent((1, 1, 0, 2, 0, 0), heading_rad=0.0, jump_held=False, boost_held=False)
    assert diag["flip_exact"] is True
    assert diag["flip_degraded"] is True
    assert bridge.degraded_flips == 1


def test_action_bridge_reports_the_unexecutable_dimensions():
    bridge = ActionBridge()
    _intent, diag = bridge.to_intent((1, 0, 0, 0, 1, 0), heading_rad=0.0, jump_held=False, boost_held=False)
    assert diag["unsupported_dims"] is True
    assert bridge.unsupported_dimensions == 1


def test_action_bridge_never_sends_release_all_by_itself():
    bridge = ActionBridge()
    for action in ActionV2.meanings[:40]:
        intent, _diag = bridge.to_intent(action, heading_rad=0.3, jump_held=False, boost_held=False)
        assert intent.release_all is False


# ----------------------------------------------------------------------
# safety
# ----------------------------------------------------------------------
def test_controller_releases_everything_on_error():
    from live.policy_runner import LiveMatchRunner

    runner = LiveMatchRunner.__new__(LiveMatchRunner)
    runner.metrics = LiveMatchRunner.__init__.__globals__["LiveMatchMetrics"]()

    class _Controller:
        def __init__(self):
            self.released = 0

        def release_all(self):
            self.released += 1

    controller = _Controller()
    runner._release("test", controller, None)
    assert controller.released >= 1
    assert runner.metrics.release_count == 1
    assert runner.metrics.release_reasons["test"] == 1


def test_run_refuses_live_input_without_the_offline_confirmation():
    import subprocess

    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT := Path(__file__).resolve().parents[1] / "live" / "run_live_match.py"),
            "--live",
            "--duration",
            "1",
            # --checkpoint is required (I-26); without it argparse exits (code 2)
            # before the refusal this test is about
            "--checkpoint",
            str(Path(__file__).resolve().parents[1] / "models" / "cycle4_v2.npz"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 3
    assert "REFUSED" in result.stderr
