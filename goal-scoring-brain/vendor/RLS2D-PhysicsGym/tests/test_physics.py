"""Physics tests: every assertion checks a value extracted from the game."""

import math

import numpy as np
import pytest
from Box2D import b2Vec2

from sideswipe.data import CFG
from sideswipe.env import SideswipeEnv

NOOP = {
    "move": np.array([0.0], dtype=np.float32),
    "jump": 0,
    "boost": 0,
    "roll": np.array([0.0], dtype=np.float32),
}


def throttle(value=1.0, boost=0):
    return {
        "move": np.array([value], dtype=np.float32),
        "jump": 0,
        "boost": boost,
        "roll": np.array([0.0], dtype=np.float32),
    }


def make_env(arena=None):
    env = SideswipeEnv(arena=arena)
    env.reset(seed=0)
    env.car.reset(-1900.0, 30.0, 0.0)
    return env


def test_constants_match_game():
    assert CFG["ball"]["radius_cm"] == 150.0
    assert CFG["ball"]["hard_velocity_cap_cm_s"] == 2800.0
    assert CFG["ball"]["soft_velocity_cap_cm_s"] == 1380.0
    assert CFG["ball"]["gravity_scale"] == 0.9
    assert CFG["engine"]["gravity_cm_s2"] == -980.0
    assert abs(CFG["engine"]["fixed_timestep"] - 1.0 / 30.0) < 1e-4
    assert CFG["vehicle"]["drive"]["max_drive_speed_cm_s"] == 1450.0
    assert CFG["vehicle"]["default_physics_data"]["suspension_length_cm"] == 65.0


def test_ball_bounce_uses_static_level_override():
    """Ball.StaticLevelRestitutionOverride = 0.7 -> h'/h = e^2 = 0.49."""
    env = make_env()
    env.ball.transform = (b2Vec2(0.0, 4.0), 0.0)  # centre at 400 cm
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    heights = []
    vy_prev = 0.0
    impact = None
    for i in range(120):
        env.step(NOOP)
        heights.append(env.ball_cm()[1])
        vy = env.ball_velocity_cm()[1]
        if impact is None and vy_prev < -50.0 and vy > 50.0:
            impact = i
        vy_prev = vy
    assert impact is not None, "ball never bounced"
    rebound = max(heights[impact:])
    ratio = (rebound - 150.0) / (400.0 - 150.0)
    assert 0.35 < ratio < 0.70, f"restitution ratio {ratio}"


def test_ball_hard_cap():
    env = make_env()
    env.ball.linearVelocity = b2Vec2(60.0, 0.0)  # 6000 cm/s
    env.step(NOOP)
    speed = math.hypot(*env.ball_velocity_cm())
    assert speed <= 2800.0 + 1.0, speed


def test_ball_soft_cap_decays():
    env = make_env()
    env.ball.transform = (b2Vec2(0.0, 10.0), 0.0)
    env.ball.linearVelocity = b2Vec2(28.0, 0.0)  # 2800 cm/s
    for _ in range(45):
        env.step(NOOP)
    vx, _ = env.ball_velocity_cm()
    assert vx < 1700.0, vx


def test_jump_arc_and_landing():
    env = make_env()
    for _ in range(10):
        env.step(NOOP)
    rest_y = env.car.to_cm()[1]
    assert abs(rest_y - 30.0) < 3.0, rest_y

    env.step({**NOOP, "jump": 1})
    apex = 0.0
    landed = False
    for _ in range(120):
        env.step(NOOP)
        apex = max(apex, env.car.to_cm()[1])
        if env.car.grounded and apex > 100:
            landed = True
            break
    assert apex > 300.0, apex          # jump must clear the 300 cm ball
    assert landed
    assert abs(env.car.to_cm()[1] - 30.0) < 4.0


def test_car_reaches_max_drive_speed():
    env = make_env()
    for _ in range(90):
        env.step(throttle(1.0))
    vx, _ = env.car.velocity_cm()
    assert vx > 1200.0, vx
    assert vx <= 1450.0 + 1.0


@pytest.mark.parametrize("arena", ["basic", "longfield"])
def test_car_cannot_leave_arena(arena):
    env = make_env(arena)
    for _ in range(400):
        env.step(throttle(1.0, boost=1))
    x, y, _ = env.car.to_cm()
    limit = env.spec.goal_back_cm
    assert abs(x) <= limit, x
    assert y >= 0.0
    # and it must actually use the selected arena, not a global default
    assert abs(x) > env.spec.half_width_cm


def test_goal_scored_and_rewarded():
    env = make_env()
    env.ball.transform = (b2Vec2(20.0, 1.5), 0.0)
    env.ball.linearVelocity = b2Vec2(20.0, 0.0)
    total = 0.0
    for _ in range(120):
        _, reward, terminated, truncated, info = env.step(NOOP)
        total += reward
        if terminated or truncated:
            break
    assert terminated
    assert info["score"]["blue"] == 1
    assert total > 5.0


def test_own_goal_is_penalised():
    env = make_env()
    env.ball.transform = (b2Vec2(-20.0, 1.5), 0.0)
    env.ball.linearVelocity = b2Vec2(-20.0, 0.0)
    total = 0.0
    for _ in range(120):
        _, reward, terminated, truncated, info = env.step(NOOP)
        total += reward
        if terminated or truncated:
            break
    assert terminated
    assert info["score"]["orange"] == 1
    assert total < -5.0


def test_observation_bounds_and_space():
    env = make_env()
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    assert env.observation_space.contains(obs)

    rng = np.random.default_rng(0)
    for _ in range(30):
        action = {
            "move": np.array([rng.uniform(-1, 1)], dtype=np.float32),
            "jump": int(rng.integers(0, 2)),
            "boost": int(rng.integers(0, 2)),
            "roll": np.array([rng.uniform(-1, 1)], dtype=np.float32),
        }
        obs, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)


def test_determinism():
    a = SideswipeEnv()
    b = SideswipeEnv()
    a.reset(seed=7)
    b.reset(seed=7)
    actions = []
    rng = np.random.default_rng(1)
    for _ in range(20):
        actions.append(
            {
                "move": np.array([rng.uniform(-1, 1)], dtype=np.float32),
                "jump": int(rng.integers(0, 2)),
                "boost": int(rng.integers(0, 2)),
                "roll": np.array([rng.uniform(-1, 1)], dtype=np.float32),
            }
        )
    for act in actions:
        a.step(act)
        b.step(act)
    assert np.allclose(a.ball_cm(), b.ball_cm())
    assert np.allclose(a.car.to_cm(), b.car.to_cm())


def test_collision_matrix_categories():
    cats = CFG["collision"]["categories"]
    assert "Ball" in cats["Car"]
    assert "Car" in cats["Ball"]
    assert "StaticLevel" in cats["Ball"]
    assert cats["AudioSurface"] == []
