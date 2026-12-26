"""Shot mechanics tests: Red / Gold / Purple must be *physically executed*.

Every shot test drives a real car into a real ball and then measures the
resulting ball motion.  The tests also verify the negative cases: a shot must
not fire without a contact, out of range, or with the wrong geometry, and the
ball velocity must never be assigned directly.
"""

from __future__ import annotations

import math

import pytest
from Box2D import b2Vec2

from envs.action_v2_env import ActionV2Env
from mechanics.shots import (
    ACTION_SHOT_CANCEL_RATIO,
    DODGE_SHOT_FORCE_SCALER,
    DODGE_SHOT_RANGE_CM,
    JUMP_SHOT_FORCE_SCALER,
    JUMP_SHOT_RANGE_CM,
    SHOT_DEFINITIONS,
    SPEED_DIFFERENCE_TO_CANCEL_IMPULSE_CM_S,
    ShotType,
)


def _env(seed: int = 7) -> ActionV2Env:
    env = ActionV2Env(arena="basic", opponent="none", episode_seconds=30.0)
    env.reset(seed=seed)
    env.cars["orange"].set_pose(1500.0, 100.0, math.pi)
    env.ball.transform = (b2Vec2(0.0, 3.0), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.ball.angularVelocity = 0.0
    env.ball.awake = True
    return env


def _prepare_red(env, x=-235.0, y=300.0, angle=0.0):
    car = env.agent_car
    car.set_pose(x, y, angle, jumps_used=1)
    return car


def _prepare_gold(env, x=235.0, y=300.0, angle=0.0):
    car = env.agent_car
    car.set_pose(x, y, angle, jumps_used=1)
    # One idle step so the rear of the car is touching the ball.
    env.step([1, 0, 0, 0, 0, 0])
    env.shot_layer.reset()
    env._prev_jump = {"blue": False, "orange": False}
    return car


def _prepare_purple(env, x=-175.0, y=300.0, angle=math.pi / 2.0):
    car = env.agent_car
    car.set_pose(x, y, angle, jumps_used=1)
    env.step([1, 0, 0, 0, 0, 0])
    env.shot_layer.reset()
    env._prev_jump = {"blue": False, "orange": False}
    return car


def _shoot(env, flip_index: int, steps: int = 4):
    events = []
    for _ in range(steps):
        obs, reward, terminated, truncated, info = env.step([1, 1, 0, flip_index, 0, 0])
        events.extend(info["shot_events"])
        if events:
            break
    env.shot_layer.flush()
    return events


# ----------------------------------------------------------------------
# Positive execution
# ----------------------------------------------------------------------
def test_red_front_shot_is_executed_from_the_nose():
    env = _env()
    _prepare_red(env)
    events = _shoot(env, 3)  # forward dodge
    assert len(events) == 1
    event = events[0]
    assert event["shot_type"] == "red"
    assert event["executed"] is True
    assert event["success"] is True
    assert event["contact_zone"] == "nose"
    assert event["ball_speed_after_cm_s"] > 1000.0
    assert event["ball_direction_after_deg"] is not None
    # The ball leaves roughly in the direction of the nose (+X).
    assert abs(event["ball_direction_after_deg"]) < 45.0


def test_gold_rear_shot_is_executed_from_the_rear():
    env = _env()
    _prepare_gold(env)
    events = _shoot(env, 3)  # dodge away from the ball
    assert len(events) == 1
    event = events[0]
    assert event["shot_type"] == "gold"
    assert event["executed"] is True
    assert event["success"] is True
    assert event["contact_zone"] == "rear"
    assert event["ball_speed_after_cm_s"] > 800.0
    # The ball is launched backwards, away from the car.
    assert abs(event["ball_direction_after_deg"]) > 135.0


def test_purple_jump_shot_is_executed_from_the_wheels():
    env = _env()
    _prepare_purple(env)
    events = _shoot(env, 0)  # neutral jump, no joystick direction
    assert len(events) == 1
    event = events[0]
    assert event["shot_type"] == "purple"
    assert event["executed"] is True
    assert event["success"] is True
    assert event["contact_zone"] in {"wheels", "underside"}
    assert event["ball_speed_after_cm_s"] > 500.0
    assert abs(event["ball_direction_after_deg"]) < 60.0


# ----------------------------------------------------------------------
# The shot must come from a real collision, not from a velocity assignment
# ----------------------------------------------------------------------
def test_shot_requires_a_real_contact_manifold():
    """No contact means no shot and no ball motion."""
    env = _env()
    car = _prepare_red(env, x=-1200.0, y=300.0)
    ball_before = env.ball_velocity_cm()
    events = _shoot(env, 3)
    assert events == []
    assert env.shot_layer.results[0].executed is False
    assert "no_contact" in env.shot_layer.results[0].reasons
    # Gravity still acts on the ball, but no horizontal shot force was applied.
    assert env.ball_velocity_cm()[0] == pytest.approx(ball_before[0], abs=1e-6)
    assert car.jumps_used == 2  # the dodge itself did happen


def test_shot_outside_the_extracted_range_is_rejected():
    """DodgeShotRange = 200 cm, JumpShotRange = 150 cm."""
    env = _env()
    # The ball is 300 cm away from the car surface: beyond the shot range.
    env.ball.transform = (b2Vec2(-12.0, 3.0), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.ball.awake = True
    car = env.agent_car
    car.set_pose(-600.0, 300.0, 0.0, jumps_used=1)
    events = _shoot(env, 3)
    assert all(e["shot_type"] == "red" for e in events)
    assert all("out_of_range" in e["reasons"] or "out_of_dodge_shot_range" in e["reasons"] for e in events)
    result = env.shot_layer.results[-1]
    assert result.executed is False
    assert result.surface_distance_cm > DODGE_SHOT_RANGE_CM


def test_jump_shot_uses_the_jump_range():
    assert JUMP_SHOT_RANGE_CM == 150.0
    assert DODGE_SHOT_RANGE_CM == 200.0
    env = _env()
    # The ball is far away from the car: beyond the 150 cm jump-shot range.
    env.ball.transform = (b2Vec2(-10.0, 3.0), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.ball.awake = True
    car = env.agent_car
    car.set_pose(-500.0, 300.0, math.pi / 2.0, jumps_used=1)
    env.step([1, 0, 0, 0, 0, 0])
    env.shot_layer.reset()
    env._prev_jump = {"blue": False, "orange": False}
    events = _shoot(env, 0)
    assert all(
        "out_of_range" in e["reasons"] or "out_of_jump_shot_range" in e["reasons"]
        for e in events
    )
    result = env.shot_layer.results[-1]
    assert result.executed is False
    assert result.surface_distance_cm > JUMP_SHOT_RANGE_CM


def test_a_dodge_that_does_not_reach_the_ball_produces_no_shot():
    env = _env()
    car = env.agent_car
    car.set_pose(-800.0, 300.0, 0.0, jumps_used=1)
    events = _shoot(env, 3)
    assert events == []
    assert env.shot_layer.results[0].success is False


# ----------------------------------------------------------------------
# The impulse is applied at the contact and is bounded by the extracted rules
# ----------------------------------------------------------------------
def test_shot_impulse_is_applied_only_while_a_contact_exists():
    env = _env()
    _prepare_gold(env)
    events = _shoot(env, 3)
    assert len(events) == 1
    event = events[0]
    # The impulse is a real Box2D impulse (N*s), not a velocity assignment.
    assert event["impulse_ns"] > 0.0
    assert event["impulse_vector_ns"] != (0.0, 0.0)
    assert event["contact_point_cm"] is not None
    assert event["contact_normal_car_to_ball"] is not None


def test_shot_records_the_full_physical_state_at_contact():
    """The layer must model pose, timing, heading, contact point and momentum."""
    env = _env()
    _prepare_red(env)
    events = _shoot(env, 3)
    assert len(events) == 1
    event = events[0]
    # Car pose at activation and at contact.
    assert event["car_pose_at_activation"]["x_cm"] is not None
    assert event["car_pose_at_contact"]["x_cm"] is not None
    assert event["car_pose_at_contact"]["angular_velocity_rad_s"] != 0.0
    # Heading at contact (the car is flipping, so it differs from activation).
    assert event["heading_at_contact_rad"] is not None
    assert event["heading_at_activation_rad"] is not None
    assert event["heading_at_contact_rad"] != event["heading_at_activation_rad"]
    # Contact point and the local coordinates inside the car frame.
    assert event["contact_point_cm"] is not None
    assert event["contact_local_cm"] is not None
    # Timing: the activation and the contact are both recorded.
    assert event["activation_step"] == 1
    assert event["contact_step"] == 1
    assert event["contact_delay_steps"] == 0
    # Momentum transfer: the impulse and the cancelled car momentum.
    assert event["impulse_ns"] >= 0.0
    assert event["car_action_cancelled_cm_s"] != 0.0
    assert event["ball_speed_delta_cm_s"] > 100.0


def test_ball_velocity_is_never_assigned_by_the_shot_layer():
    """The layer may only apply impulses; it must not set the ball velocity."""
    import inspect

    from mechanics import shots

    source = inspect.getsource(shots)
    assert "ball.linearVelocity =" not in source
    assert "ball.transform =" not in source
    assert "SetLinearVelocity" not in source
    assert "ApplyLinearImpulse" in source


def test_shot_uses_the_extracted_force_scalers():
    assert SHOT_DEFINITIONS[ShotType.RED]["force_scaler"] == DODGE_SHOT_FORCE_SCALER
    assert SHOT_DEFINITIONS[ShotType.GOLD]["force_scaler"] == DODGE_SHOT_FORCE_SCALER
    assert SHOT_DEFINITIONS[ShotType.PURPLE]["force_scaler"] == JUMP_SHOT_FORCE_SCALER


def test_dodge_shot_is_stronger_than_the_jump_shot():
    """The official text: the Dodge Shot has "slightly more force"."""
    gold = _env()
    _prepare_gold(gold)
    gold_events = _shoot(gold, 3)
    purple = _env()
    _prepare_purple(purple)
    purple_events = _shoot(purple, 0)
    assert gold_events and purple_events
    assert (
        gold_events[0]["ball_speed_after_cm_s"]
        > purple_events[0]["ball_speed_after_cm_s"]
    )


def test_action_shot_cancel_ratio_is_applied_to_the_car():
    """ActionShotCancelRatio = 0.75: the car loses most of its shot speed."""
    env = _env()
    _prepare_gold(env)
    events = _shoot(env, 3)
    assert len(events) == 1
    event = events[0]
    cancelled = event["car_action_cancelled_cm_s"]
    assert cancelled != 0.0
    # The cancelled amount is the ratio times the car's velocity component
    # along the contact normal at activation time.
    pose = event["car_pose_at_activation"]
    normal = event["contact_normal_car_to_ball"]
    component = pose["vx_cm_s"] * normal[0] + pose["vy_cm_s"] * normal[1]
    assert cancelled == pytest.approx(ACTION_SHOT_CANCEL_RATIO * component, rel=1e-6)


def test_low_relative_speed_cancels_the_critical_strike_impulse():
    """SpeedDifferenceToCancelImpulse = 700 cm/s."""
    env = _env()
    # The ball travels with the car (dodge speed - 450 cm/s in +X; the dodge is
    # ~980 cm/s since GSB-SIM-MATCH-GAME.md), so the closing speed is only ~450 cm/s.
    from mechanics.vehicle import DEFAULT_PARAMS

    ball_v = DEFAULT_PARAMS.dodge_speed - 450.0
    env.ball.transform = (b2Vec2(0.0, 3.0), 0.0)
    env.ball.linearVelocity = b2Vec2(ball_v / 100.0, 0.0)
    env.ball.awake = True
    car = env.agent_car
    car.set_pose(-235.0, 300.0, 0.0, jumps_used=1)
    events = _shoot(env, 3)
    assert events == [] or all(
        "impulse_cancelled_low_relative_speed" in e["reasons"] for e in events
    )
    result = env.shot_layer.results[-1]
    assert result.executed is False
    assert SPEED_DIFFERENCE_TO_CANCEL_IMPULSE_CM_S == 700.0


# ----------------------------------------------------------------------
# Multi position / multi angle matrix
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "shot_type,positions",
    [
        ("red", [-245.0, -235.0, -225.0]),
        ("gold", [225.0, 230.0, 235.0]),
        ("purple", [-175.0, -170.0, -165.0]),
    ],
)
def test_shot_matrix_over_positions_and_angles(shot_type, positions):
    """Every shot type must work from several positions and several angles."""
    offsets = [-30.0, 0.0, 30.0]
    angles = [-8.0, 0.0, 8.0]

    outcomes = {"success": 0, "fail": 0}
    failures = []
    for px in positions:
        for dy in offsets:
            for deg in angles:
                env = _env()
                if shot_type == "red":
                    _prepare_red(env, px, 300.0 + dy, math.radians(deg))
                elif shot_type == "gold":
                    _prepare_gold(env, px, 300.0 + dy, math.radians(deg))
                else:
                    _prepare_purple(
                        env, px, 300.0 + dy, math.pi / 2 + math.radians(deg)
                    )
                flip = 3 if shot_type in ("red", "gold") else 0
                events = _shoot(env, flip)
                if events and events[0]["success"]:
                    outcomes["success"] += 1
                else:
                    outcomes["fail"] += 1
                    failures.append(
                        (
                            px,
                            dy,
                            deg,
                            events[0]["reasons"] if events else ["no_event"],
                        )
                    )

    total = outcomes["success"] + outcomes["fail"]
    rate = outcomes["success"] / total
    assert rate >= 0.85, (shot_type, outcomes, failures)
    assert outcomes["success"] > 0
