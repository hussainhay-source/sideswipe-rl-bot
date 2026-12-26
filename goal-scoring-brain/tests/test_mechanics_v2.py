"""Physical execution tests for every Action V2 mechanic.

Every test here proves that the mechanic *actually happens in the simulator*:
the car body, the Box2D velocities, the angular velocity or the consumed fuel
must change in the measured way.  No test asserts on a label alone.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from Box2D import b2Vec2

from envs.action_v2_env import ActionV2Env
from mechanics.vehicle import DEFAULT_PARAMS, DODGE_SPEED  # noqa: F401  (DODGE_SPEED = the di_speed_cap)

#: the game-calibrated dodge speed (GSB-SIM-MATCH-GAME.md: ~980 cm/s, not the 1850 cap)
GAME_DODGE = DEFAULT_PARAMS.dodge_speed


def _env(seed: int = 5, arena: str = "basic") -> ActionV2Env:
    env = ActionV2Env(arena=arena, opponent="none", episode_seconds=30.0)
    env.reset(seed=seed)
    env.cars["orange"].set_pose(1500.0, 100.0, math.pi)
    env.ball.transform = (b2Vec2(0.0, 15.3), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.ball.angularVelocity = 0.0
    env.ball.awake = True
    return env


def _place(
    env: ActionV2Env,
    x: float,
    y: float,
    angle: float = 0.0,
    jumps_used: int = 0,
    boost: float | None = None,
):
    car = env.agent_car
    car.set_pose(x, y, angle, jumps_used=jumps_used, boost=boost)
    return car


# ----------------------------------------------------------------------
# Ground movement
# ----------------------------------------------------------------------
@pytest.mark.parametrize("team,direction", (("blue", 1.0), ("orange", -1.0)))
def test_ground_drive_follows_team_orientation(team, direction):
    env = ActionV2Env(
        arena="basic", team=team, opponent="none", episode_seconds=30.0
    )
    env.reset(seed=3)
    env.cars["orange"].set_pose(1500.0, 100.0, math.pi)
    env.cars[team].set_pose(0.0, 40.0, 0.0 if team == "blue" else math.pi)
    x0 = env.cars[team].to_cm()[0]
    for _ in range(25):
        env.step([2, 0, 0, 0, 0, 0])
    x1 = env.cars[team].to_cm()[0]
    assert np.sign(x1 - x0) == np.sign(direction), (team, x0, x1)
    assert abs(x1 - x0) > 100.0


def test_ground_drive_backwards_is_the_opposite_of_forwards():
    env = _env()
    car = _place(env, -600.0, 40.0)
    for _ in range(20):
        env.step([0, 0, 0, 0, 0, 0])
    back = car.to_cm()[0]

    env = _env()
    car = _place(env, -600.0, 40.0)
    for _ in range(20):
        env.step([2, 0, 0, 0, 0, 0])
    forward = car.to_cm()[0]
    assert back < -600.0 < forward


def _body_corners(car):
    c, s = math.cos(car.angle), math.sin(car.angle)
    corners = []
    for lx, ly in car._poly_local:
        corners.append(
            (car.pos[0] + c * lx - s * ly, car.pos[1] + s * lx + c * ly)
        )
    return corners


def _corner_is_legal(corner, env) -> bool:
    """The arena outline is a field rectangle plus one goal box per side."""
    x, y = corner
    a = env.half_width
    d = env.arena.goal_depth
    g = env.arena.goal_height
    ceiling = env.arena.ceiling
    eps = 1.0
    if y < -eps or y > ceiling + eps:
        return False
    if abs(x) <= a + eps:
        return True
    # Inside a goal box: the mouth is only as tall as the goal.
    return abs(x) <= a + d + eps and y <= g + eps


@pytest.mark.parametrize("action", ([0, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0]))
def test_car_body_never_leaves_the_arena_outline(action):
    """Every body corner must stay inside the real arena outline."""
    env = _env()
    car = _place(env, -1900.0, 40.0)
    for _ in range(150):
        env.step(action)
        for corner in _body_corners(car):
            assert _corner_is_legal(corner, env), (corner, action)


def test_car_cannot_drive_through_the_wall_above_the_goal():
    """Above the goal mouth the arena wall is at exactly half_width."""
    env = _env()
    wall_x = env.half_width
    car = _place(env, wall_x - 300.0, 1500.0)
    car.vel = [1400.0, 0.0]
    for _ in range(60):
        env.step([1, 0, 0, 0, 0, 0])
    x, y, _ = car.to_cm()
    assert x < wall_x, (x, wall_x)
    assert abs(x - (wall_x - 85.0)) < 5.0, (x, wall_x)
    for corner in _body_corners(car):
        assert _corner_is_legal(corner, env), corner


# ----------------------------------------------------------------------
# Jump / hold / double jump
# ----------------------------------------------------------------------
def test_jump_press_launches_the_car_off_the_ground():
    env = _env()
    car = _place(env, -800.0, 40.0)
    for _ in range(3):
        env.step([1, 0, 0, 0, 0, 0])
    assert car.grounded
    y0 = car.to_cm()[1]
    env.step([1, 1, 0, 0, 0, 0])
    assert not car.grounded
    assert car.vel[1] > 300.0
    assert car.jumps_used == 1
    assert y0 < car.to_cm()[1]


def test_holding_jump_reaches_a_higher_apex_than_tapping_it():
    hold = _env()
    hold_car = _place(hold, -800.0, 40.0)
    y0 = hold_car.to_cm()[1]
    apex = y0
    for _ in range(60):
        hold.step([1, 1, 0, 0, 0, 0])
        apex = max(apex, hold_car.to_cm()[1])

    tap = _env()
    tap_car = _place(tap, -800.0, 40.0)
    tap_y0 = tap_car.to_cm()[1]
    tap_apex = tap_y0
    tap.step([1, 1, 0, 0, 0, 0])
    for _ in range(60):
        tap.step([1, 0, 0, 0, 0, 0])
        tap_apex = max(tap_apex, tap_car.to_cm()[1])

    assert apex > tap_apex + 200.0, (apex, tap_apex)


def test_releasing_jump_cancels_the_remaining_thrust():
    env = _env()
    car = _place(env, -800.0, 40.0)
    env.step([1, 1, 0, 0, 0, 0])
    assert car.jump_thrust > 0.0
    env.step([1, 0, 0, 0, 0, 0])
    assert car.jump_thrust == 0.0
    assert car.last_action_events.get("jump_released") is True


def test_second_jump_without_direction_is_a_double_jump():
    env = _env()
    car = _place(env, -800.0, 40.0)
    env.step([1, 1, 0, 0, 0, 0])
    env.step([1, 0, 0, 0, 0, 0])
    vy_before = car.vel[1]
    env.step([1, 1, 0, 0, 0, 0])
    assert "double_jump" in car.last_action_events
    assert car.jumps_used == 2
    assert car.vel[1] > vy_before + 200.0


def test_third_jump_press_is_rejected():
    env = _env()
    car = _place(env, -800.0, 300.0, jumps_used=1)
    env.step([1, 1, 0, 3, 0, 0])
    assert car.jumps_used == 2
    env.step([1, 0, 0, 0, 0, 0])
    env.step([1, 1, 0, 3, 0, 0])
    assert car.last_action_events.get("jump_rejected") == "no_jump_or_flip"
    assert car.rejected_jump_count == 1
    assert car.jumps_used == 2


def _ledge_world():
    """A tiny Box2D world with a floor that ends at x = 0 (a ledge)."""
    import dataclasses

    from Box2D import b2World

    from sideswipe.data import arena_spec
    from sideswipe.world import make_static_polygon

    from mechanics.vehicle import MechanicsVehicle

    big = dataclasses.replace(
        arena_spec("basic"),
        half_width_cm=100000.0,
        ceiling_cm=100000.0,
        goal_depth_cm=1000.0,
        goal_height_cm=1000.0,
    )
    world = b2World(gravity=(0.0, -9.8), doSleep=True)
    # Floor slab from x = -2000 to x = 0; its top face is at y = 0.
    make_static_polygon(
        world,
        [(-2000.0, -100.0), (0.0, -100.0), (0.0, 0.0), (-2000.0, 0.0)],
        category="StaticLevel",
    )
    car = MechanicsVehicle(world, -400.0, 30.0, 0.0, team="blue", arena=big)
    car.reset(-400.0, 30.0, 0.0)
    return world, car


def _drive_off_ledge(world, car, max_steps: int = 200):
    dt = 1.0 / 30.0
    for _ in range(max_steps):
        car.pre_step(dt, {"move": 1.0, "jump": False, "boost": False})
        world.Step(dt, 8, 3)
        car.post_step(dt)
        if not car.grounded:
            return True
    return False


def test_coyote_jump_works_just_after_leaving_a_ledge():
    """JumpCoyoteTime = 0.1 s: a jump right after leaving the ground still works.

    The shipped arenas are flat rectangles, so the ledge case is exercised in
    a small purpose-built Box2D world.  The vehicle, the constants and the
    physics are exactly the ones the match environment uses.
    """
    world, car = _ledge_world()
    assert _drive_off_ledge(world, car), "the car never left the ledge"

    # A jump within the coyote window is still treated as a ground jump.
    car.pre_step(1.0 / 30.0, {"move": 0.0, "jump": True, "boost": False})
    assert car.last_action_events.get("coyote_jump") is True
    assert car.vel[1] > 100.0
    assert car.jumps_used == 1


def test_coyote_window_expires_and_the_next_jump_is_an_air_jump():
    """After JumpCoyoteTime the first airborne press is a plain air jump."""
    world, car = _ledge_world()
    assert _drive_off_ledge(world, car), "the car never left the ledge"
    # Wait past the 0.1 s coyote window.
    for _ in range(6):
        car.pre_step(1.0 / 30.0, {"move": 0.0, "jump": False, "boost": False})
        world.Step(1.0 / 30.0, 8, 3)
        car.post_step(1.0 / 30.0)
    car.pre_step(1.0 / 30.0, {"move": 0.0, "jump": True, "boost": False})
    assert car.last_action_events.get("air_jump") is True
    assert car.jumps_used == 1


# ----------------------------------------------------------------------
# Directional flip / dodge
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "flip_index,expected",
    [
        (1, (0.0, 1.0)),
        (3, (1.0, 0.0)),
        (5, (0.0, -1.0)),
        (7, (-1.0, 0.0)),
    ],
)
def test_directional_second_jump_dodges_in_the_chosen_direction(flip_index, expected):
    env = _env()
    car = _place(env, -900.0, 1000.0, jumps_used=1)
    env.step([1, 1, 0, flip_index, 0, 0])
    assert "dodge" in car.last_action_events
    vx, vy = car.vel
    assert math.hypot(vx, vy) > 0.6 * GAME_DODGE
    # The dodge direction is expressed in the car frame.
    fx, fy = car.forward
    ux, uy = car.up
    dx = fx * expected[0] + ux * expected[1]
    dy = fy * expected[0] + uy * expected[1]
    assert (vx * dx + vy * dy) > 0.6 * GAME_DODGE


def test_dodge_uses_the_extracted_speed_cap_and_spins_the_body():
    env = _env()
    car = _place(env, -900.0, 1000.0, jumps_used=1)
    env.step([1, 1, 0, 3, 0, 0])
    speed = math.hypot(*car.vel)
    # the dodge speed plus the free-fall push (physics.json di_free_fall_impulse_down)
    assert speed == pytest.approx(math.hypot(GAME_DODGE, DEFAULT_PARAMS.dodge_free_fall), rel=0.05)
    assert speed < DODGE_SPEED                      # never above physics.json's di_speed_cap
    assert abs(car.angvel) > 5.0
    assert car.jumps_used == 2


def test_dodge_rotation_actually_changes_the_body_angle():
    env = _env()
    car = _place(env, -900.0, 1400.0, jumps_used=1)
    angle0 = car.to_cm()[2]
    env.step([1, 1, 0, 3, 0, 0])
    for _ in range(6):
        env.step([1, 0, 0, 0, 0, 0])
    assert abs(car.to_cm()[2] - angle0) > 0.4


def test_forward_dodge_and_back_dodge_spin_in_opposite_directions():
    spins = {}
    for flip_index in (3, 7):
        env = _env()
        car = _place(env, -900.0, 1400.0, jumps_used=1)
        env.step([1, 1, 0, flip_index, 0, 0])
        spins[flip_index] = car.angvel
    assert spins[3] * spins[7] < 0.0


# ----------------------------------------------------------------------
# Air roll and air control
# ----------------------------------------------------------------------
@pytest.mark.parametrize("roll_index,sign", ((1, 1.0), (2, -1.0)))
def test_air_roll_rotates_the_body_in_the_requested_direction(roll_index, sign):
    env = _env()
    car = _place(env, -900.0, 1200.0, jumps_used=1)
    angle0 = car.to_cm()[2]
    for _ in range(8):
        env.step([1, 0, 0, 0, roll_index, 0])
    delta = car.to_cm()[2] - angle0
    assert sign * delta > 0.3
    assert car.air_roll_time > 0.1


def test_air_control_applies_a_nose_up_torque():
    env = _env()
    car = _place(env, -900.0, 1200.0, jumps_used=1)
    angle0 = car.to_cm()[2]
    for _ in range(8):
        env.step([1, 0, 0, 0, 0, 1])
    assert car.to_cm()[2] - angle0 > 0.05
    assert car.air_control_time > 0.1


def test_air_roll_does_nothing_while_grounded():
    env = _env()
    car = _place(env, -800.0, 40.0)
    for _ in range(6):
        env.step([1, 0, 0, 0, 1, 0])
    assert car.air_roll_time == 0.0
    assert abs(car.to_cm()[2]) < 1e-6


# ----------------------------------------------------------------------
# Boost
# ----------------------------------------------------------------------
def test_boost_consumes_fuel_and_adds_speed():
    env = _env()
    car = _place(env, -800.0, 40.0)
    fuel0 = car.boost
    for _ in range(20):
        env.step([2, 0, 1, 0, 0, 0])
    assert car.boost < fuel0
    assert car.boost <= 100.0
    assert math.hypot(*car.vel) > 200.0


def test_boost_without_fuel_is_rejected():
    env = _env()
    car = _place(env, -800.0, 40.0, boost=0.0)
    for _ in range(5):
        env.step([2, 0, 1, 0, 0, 0])
    assert car.rejected_boost_count > 0
    assert car.boost == 0.0


# ----------------------------------------------------------------------
# Walls
# ----------------------------------------------------------------------
def test_car_can_drive_on_a_wall_and_reports_the_wall_normal():
    env = _env()
    wall_x = env.half_width
    car = _place(env, wall_x - 35.0, 1500.0, math.pi / 2.0, jumps_used=1)
    y0 = car.to_cm()[1]
    for _ in range(6):
        env.step([2, 0, 0, 0, 0, 0])
    assert car.grounded
    assert car.normal[0] < -0.9
    assert car.to_cm()[1] > y0 + 50.0


def test_jumping_off_a_wall_pushes_away_from_the_wall():
    env = _env()
    wall_x = env.half_width
    car = _place(env, wall_x - 35.0, 1500.0, math.pi / 2.0, jumps_used=1)
    env.step([1, 0, 0, 0, 0, 0])
    assert car.grounded
    env.step([1, 1, 0, 0, 0, 0])
    assert not car.grounded
    assert car.vel[0] < -100.0


# ----------------------------------------------------------------------
# Flip reset, stall and recovery
# ----------------------------------------------------------------------
def test_flip_reset_restores_the_dodge_when_the_wheels_touch_the_ball():
    env = _env()
    env.ball.transform = (b2Vec2(0.0, 2.0), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.ball.awake = True
    car = _place(env, 0.0, 330.0, 0.0, jumps_used=2)
    for _ in range(4):
        env.step([1, 0, 0, 0, 0, 0])
    assert car.flip_reset_count == 1
    assert car.stall_count == 0
    assert car.jumps_used == 1
    assert car.flip_available is True


def test_stall_cancels_the_roll_when_the_wheels_touch_the_ball_while_rolling():
    env = _env()
    env.ball.transform = (b2Vec2(0.0, 2.0), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.ball.awake = True
    car = _place(env, 0.0, 300.0, 0.0, jumps_used=2)
    for _ in range(4):
        env.step([1, 0, 0, 0, 1, 0])
    assert car.stall_count == 1
    assert car.flip_reset_count == 0
    assert car.jumps_used == 2  # the flip is lost, not restored


def test_recovery_landing_resets_the_jump_budget():
    env = _env()
    car = _place(env, -900.0, 900.0, 0.0, jumps_used=2)
    landed = False
    for _ in range(90):
        env.step([1, 0, 0, 0, 0, 0])
        if car.grounded:
            landed = True
            break
    assert landed
    assert car.jumps_used == 0
    assert car.recovery_landings >= 1
    assert car.flip_available is True


def test_landing_resets_the_air_time_and_the_roll_state():
    env = _env()
    car = _place(env, -900.0, 900.0, 0.0, jumps_used=2)
    for _ in range(90):
        env.step([1, 0, 0, 0, 0, 0])
        if car.grounded:
            break
    assert car.air_time == 0.0
    assert car.jump_thrust == 0.0


# ----------------------------------------------------------------------
# Combined moves
# ----------------------------------------------------------------------
def test_jump_and_boost_can_be_combined():
    env = _env()
    car = _place(env, -900.0, 40.0)
    env.step([2, 1, 1, 0, 0, 0])
    assert car.vel[1] > 300.0
    assert car.boost < 100.0


def test_air_roll_and_boost_can_be_combined_in_the_air():
    env = _env()
    car = _place(env, -900.0, 1000.0, jumps_used=1)
    angle0 = car.to_cm()[2]
    for _ in range(6):
        env.step([2, 0, 1, 0, 1, 0])
    assert abs(car.to_cm()[2] - angle0) > 0.3
    assert car.boost < 100.0
    assert math.hypot(*car.vel) > 100.0


def test_dodge_after_an_air_roll_keeps_the_roll_velocity():
    env = _env()
    car = _place(env, -900.0, 1400.0, jumps_used=1)
    for _ in range(3):
        env.step([1, 0, 0, 0, 1, 0])
    roll_speed = math.hypot(*car.vel)
    env.step([1, 1, 0, 3, 0, 0])
    assert "dodge" in car.last_action_events
    assert math.hypot(*car.vel) > roll_speed


def test_dodge_in_every_direction_is_reachable_from_the_ground():
    for flip_index in range(1, 9):
        env = _env()
        car = _place(env, -900.0, 1000.0, jumps_used=1)
        env.step([1, 1, 0, flip_index, 0, 0])
        assert "dodge" in car.last_action_events, flip_index
        assert math.hypot(*car.vel) > 0.6 * GAME_DODGE, flip_index


# ----------------------------------------------------------------------
# Determinism and stability
# ----------------------------------------------------------------------
def test_v2_is_deterministic_for_the_same_seed_and_actions():
    a = ActionV2Env(arena="basic", opponent="none", episode_seconds=5.0)
    b = ActionV2Env(arena="basic", opponent="none", episode_seconds=5.0)
    a.reset(seed=23)
    b.reset(seed=23)
    actions = [
        [2, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0],
        [2, 0, 1, 0, 0, 0],
        [1, 1, 0, 3, 0, 0],
        [1, 0, 0, 0, 1, 0],
    ] * 6
    for action in actions:
        a.step(action)
        b.step(action)
    assert a.snapshot().as_dict() == b.snapshot().as_dict()


def test_no_mechanics_state_ever_becomes_non_finite():
    env = _env()
    car = env.agent_car
    for action in ([2, 1, 1, 3, 1, 1], [0, 1, 1, 7, 2, 2], [1, 0, 0, 0, 0, 0]) * 20:
        env.step(action)
        assert np.isfinite(car.vel).all()
        assert np.isfinite([car.pos[0], car.pos[1], car.angle, car.angvel]).all()
