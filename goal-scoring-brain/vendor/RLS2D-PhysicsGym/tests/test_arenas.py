"""Arena-profile tests.

The point of this file is to prove that ``basic`` and ``longfield`` are two
*real* simulations, not one simulation with different colours.  Every system
that consumes geometry is checked against the selected profile.
"""

import math

import numpy as np
import pytest
from Box2D import b2Vec2

from sideswipe.baseline import ScriptedBot
from sideswipe.data import ARENAS, DEFAULT_ARENA, arena_spec
from sideswipe.env import SideswipeEnv

NOOP = {
    "move": np.array([0.0], dtype=np.float32),
    "jump": 0,
    "boost": 0,
    "roll": np.array([0.0], dtype=np.float32),
}


def make_env(arena, **kwargs):
    env = SideswipeEnv(arena=arena, **kwargs)
    env.reset(seed=0)
    return env


# ---------------------------------------------------------------------------
# profiles
# ---------------------------------------------------------------------------
def test_profiles_are_internally_consistent():
    assert set(ARENAS) == {"basic", "longfield"}
    for key, spec in ARENAS.items():
        assert spec.key == key
        # depth is sideline -> back plane, so back is derived from it
        assert spec.goal_back_cm == pytest.approx(
            spec.half_width_cm + spec.goal_depth_cm, abs=1e-3
        )
        # the goal mesh pokes into the pitch, so its front face is inside
        assert spec.goal_front_cm < spec.half_width_cm
        assert spec.goal_frame_x_cm < spec.goal_back_cm
        assert 0.0 < spec.goal_height_cm < spec.ceiling_cm
        assert spec.width_cm == pytest.approx(2.0 * spec.half_width_cm)


def test_profile_numbers():
    basic = arena_spec("basic")
    assert basic.half_width_cm == pytest.approx(2129.4575)
    assert basic.goal_depth_cm == pytest.approx(508.7095)
    assert basic.goal_back_cm == pytest.approx(2638.167, abs=1e-3)

    long = arena_spec("longfield")
    assert long.half_width_cm == pytest.approx(3408.002)
    assert long.goal_depth_cm == pytest.approx(506.661)
    assert long.goal_front_cm == pytest.approx(3269.249)
    assert long.goal_back_cm == pytest.approx(3914.663)
    assert long.ceiling_cm == pytest.approx(2683.411)
    assert long.goal_height_cm == pytest.approx(747.6)

    # the old bug: using the full mesh length (645) as depth
    assert basic.goal_mesh_length_cm == pytest.approx(645.414, abs=1e-2)
    assert long.goal_mesh_length_cm == pytest.approx(645.414, abs=1e-2)


def test_longfield_is_the_default():
    assert DEFAULT_ARENA == "longfield"
    env = SideswipeEnv()
    assert env.spec.key == "longfield"
    assert env.half_width == pytest.approx(3408.002)


def test_aliases_and_errors():
    assert arena_spec("LF").key == "longfield"
    assert arena_spec("bsc").key == "basic"
    assert arena_spec(None).key == DEFAULT_ARENA
    assert arena_spec(ARENAS["basic"]).key == "basic"
    with pytest.raises(KeyError):
        arena_spec("nope")


# ---------------------------------------------------------------------------
# every consumer follows the selected spec
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("arena", ["basic", "longfield"])
def test_env_wires_the_spec_into_every_system(arena):
    env = make_env(arena)
    spec = arena_spec(arena)

    assert env.spec is spec
    assert env.arena.spec is spec
    assert env.arena.key == arena
    assert env.arena.half_width == pytest.approx(spec.half_width_cm)
    assert env.arena.goal_depth == pytest.approx(spec.goal_depth_cm)
    assert env.car.arena is spec
    if env.opponent is not None:
        assert env.opponent.arena is spec

    # collision chains come from the spec: outer wall is the goal back plane
    xs = [p[0] for chain in env.arena.chains for p in chain]
    assert max(xs) == pytest.approx(spec.goal_back_cm)
    assert min(xs) == pytest.approx(-spec.goal_back_cm)

    # scoring zones and aiming centres
    x0, x1, y0, y1 = env.arena.goal_zones["orange"]
    assert (x0, x1) == pytest.approx((spec.half_width_cm, spec.goal_back_cm))
    assert (y0, y1) == pytest.approx((0.0, spec.goal_height_cm))
    gx, gy = env.arena.goal_centres["orange"]
    assert gx == pytest.approx(0.5 * (spec.half_width_cm + spec.goal_back_cm))
    assert gy == pytest.approx(0.5 * spec.goal_height_cm)

    # kickoff positions scale with the arena
    assert abs(env.car.pos[0]) == pytest.approx(spec.half_width_cm * 0.55)


@pytest.mark.parametrize("arena", ["basic", "longfield"])
def test_observations_are_normalised_by_the_selected_arena(arena):
    env = make_env(arena)
    spec = arena_spec(arena)
    env.car.reset(spec.half_width_cm, 30.0)
    assert env._obs()[0] == pytest.approx(1.0, abs=1e-4)
    env.car.reset(0.0, spec.ceiling_cm)
    assert env._obs()[1] == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("arena", ["basic", "longfield"])
def test_car_clamp_uses_selected_goal_depth(arena):
    env = make_env(arena)
    spec = arena_spec(arena)

    # on the ground: the car may enter the goal notch up to the back wall
    env.car.reset(spec.goal_back_cm + 500.0, 30.0)
    env.car._resolve_bounds()
    assert env.car.pos[0] == pytest.approx(spec.goal_back_cm - env.car.half_len)

    # a car that is too high for the goal mouth is pushed down to fit it
    env.car.reset(spec.goal_back_cm - 100.0, spec.goal_height_cm)
    env.car._resolve_bounds()
    assert env.car.pos[1] == pytest.approx(
        spec.goal_height_cm - env.car.top, abs=1e-3
    )


def test_longfield_does_not_reuse_basic_geometry():
    basic = make_env("basic")
    long = make_env("longfield")

    # the long field is ~12.8 m wider on each side, so a Basic coordinate must
    # not be a wall there
    assert long.half_width - basic.half_width == pytest.approx(1278.5445, abs=1e-3)
    assert basic.half_width < long.half_width

    # the car can physically reach a place that is outside Basic
    long.car.reset(basic.goal_back + 400.0, 30.0)
    long.car._resolve_bounds()
    assert long.car.pos[0] > basic.goal_back

    # and the long field's own wall still stops it
    long.car.reset(long.goal_back + 400.0, 30.0)
    long.car._resolve_bounds()
    assert long.car.pos[0] < long.goal_back

    # the Basic simulation must not know about that place
    basic.car.reset(long.goal_back - 10.0, 30.0)
    basic.car._resolve_bounds()
    assert basic.car.pos[0] == pytest.approx(
        basic.goal_back - basic.car.half_len
    )


@pytest.mark.parametrize("arena", ["basic", "longfield"])
def test_ball_bounces_off_the_goal_back_wall(arena):
    env = make_env(arena)
    spec = arena_spec(arena)
    # start inside the goal, 350 cm from the back wall, moving at it fast
    env.ball.transform = (
        b2Vec2((spec.goal_back_cm - 350.0) / 100.0, 1.5),
        0.0,
    )
    env.ball.linearVelocity = b2Vec2(25.0, 0.0)

    peak = -1e9
    for _ in range(60):
        env.step(NOOP)
        peak = max(peak, env.ball_cm()[0])
        if env.ball_cm()[0] > spec.goal_back_cm:
            break

    # the centre may never pass the wall; the ball radius keeps it 150 cm away
    assert peak <= spec.goal_back_cm - 150.0 + 6.0, (arena, peak)
    assert peak > spec.half_width_cm, "ball never entered the goal notch"


@pytest.mark.parametrize("arena", ["basic", "longfield"])
def test_ball_inside_the_notch_scores(arena):
    env = make_env(arena)
    spec = arena_spec(arena)
    env.ball.transform = (
        b2Vec2((spec.half_width_cm + 40.0) / 100.0, 1.5),
        0.0,
    )
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    _, reward, terminated, _, info = env.step(NOOP)
    assert terminated
    assert info["arena"] == arena
    assert info["score"]["blue"] == 1
    assert reward > 5.0


@pytest.mark.parametrize("arena", ["basic", "longfield"])
def test_scripted_bot_scores_on_each_arena(arena):
    env = make_env(arena)
    bot = ScriptedBot("blue")
    scored = False
    for _ in range(int(45.0 * 30)):
        _, _, terminated, truncated, info = env.step(bot.act(env))
        if terminated:
            scored = info["score"]["blue"] >= 1
            break
        if truncated:
            break
    assert scored, f"scripted bot failed to score on {arena}"


@pytest.mark.parametrize("arena", ["basic", "longfield"])
def test_ascii_render_covers_the_whole_arena(arena):
    env = make_env(arena, render_mode="ansi")
    frame = env.render()
    assert isinstance(frame, str)
    assert "B" in frame and "O" in frame


def test_shaping_is_normalised_by_selected_arena():
    basic = make_env("basic")
    long = make_env("longfield")

    rewards = {}
    for env in (basic, long):
        env.ball.transform = (b2Vec2(0.0, 1.5), 0.0)
        env.ball.linearVelocity = b2Vec2(0.0, 0.0)
        # zero the approach term so only the width-normalised potential remains
        bx, by = env.ball_cm()
        cx, cy = env.car.pos
        env._prev_phi = 0.0
        env._prev_car_dist = math.hypot(bx - cx, by - cy)
        rewards[env.arena.key] = env._shaping()

    # same physical position -> larger |potential| on the smaller field
    assert rewards["basic"] < rewards["longfield"] < 0.0


def test_unknown_arena_cannot_silently_fall_back():
    with pytest.raises(KeyError):
        SideswipeEnv(arena="stadium")
