"""Blue / orange mirror symmetry of the training simulator (Basic, LongField, S.C. Field).

The live bot is always ORANGE in the simulator, so any physics or control
difference between the two colours trains and evaluates the wrong thing.
Evidence and the root cause: docs/handoff/GSB-SIM-FIDELITY-REPORT.md, section 7.

* World mirror: a state mirrored x -> -x (positions, velocities, angles,
  angular velocities) with the colours swapped, driven by the same
  car-frame Action V2 controls, must evolve as the exact mirror image.
* Screen control (Action V3 / ScreenEnv): a screen-frame stick direction moves
  and dodges the car toward that screen direction for BOTH colours, as in the
  game (the D-pad is absolute).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Box2D import b2Vec2  # noqa: E402

from envs.action_v2_env import ActionV2Env  # noqa: E402
from envs.screen_env import ScreenEnv  # noqa: E402
from sideswipe.world import vec_to_m  # noqa: E402

ARENAS = ("basic", "longfield", "scfield")


def _ball(env, x, y, vx, vy, w=0.0):
    env.ball.transform = (vec_to_m(x, y), 0.0)
    env.ball.linearVelocity = b2Vec2(vx / 100.0, vy / 100.0)
    env.ball.angularVelocity = w
    env.ball.awake = True


def _mirror_action(a):
    """Car-frame controls mirror onto themselves; only the world-labelled air
    roll (counter-clockwise / clockwise) swaps."""
    a = np.asarray(a, dtype=np.int64).copy()
    a[4] = {0: 0, 1: 2, 2: 1}[int(a[4])]
    return a


def _hold(n, a, b):
    return lambda k: a if k < n else b


PLANS = {
    "drive_boost_into_ball": lambda k: [2, 0, 1, 0, 0, 0],
    "jump_held": lambda k: [1, int(k < 8), 0, 0, 0, 0],
    "double_jump": lambda k: [1, int(k < 3 or 5 <= k < 9), 0, 0, 0, 0],
    "dodge_forward_into_ball": lambda k: [2, int(k < 3 or 5 <= k < 7), 0, 3 if k >= 5 else 0, 0, 0],
    "dodge_up_forward": lambda k: [2, int(k < 3 or 5 <= k < 7), 0, 2 if k >= 5 else 0, 0, 0],
    "dodge_back": lambda k: [1, int(k < 3 or 5 <= k < 7), 0, 7 if k >= 5 else 0, 0, 0],
    "air_control_nose_up": lambda k: [1, int(k < 8), 0, 0, 0, 1],
    "air_control_nose_down": lambda k: [1, int(k < 8), 0, 0, 0, 2],
    "air_roll_ccw": lambda k: [1, int(k < 8), 0, 0, 1, 0],
}


def _mirrored_pair(arena):
    a = ActionV2Env(arena=arena, team="blue", opponent="none", episode_seconds=60.0, max_goals=99)
    b = ActionV2Env(arena=arena, team="orange", opponent="none", episode_seconds=60.0, max_goals=99)
    a.reset(seed=0)
    b.reset(seed=0)
    car, opp, ball = (-1100.0, 30.0, 0.0), (1500.0, 30.0, math.pi), (-600.0, 153.0, 0.0, 0.0)
    a.cars["blue"].set_pose(car[0], car[1], car[2], jumps_used=0, grounded=True, boost=100.0)
    a.cars["orange"].set_pose(opp[0], opp[1], opp[2], jumps_used=0, grounded=True, boost=100.0)
    b.cars["orange"].set_pose(-car[0], car[1], math.pi - car[2], jumps_used=0, grounded=True, boost=100.0)
    b.cars["blue"].set_pose(-opp[0], opp[1], math.pi - opp[2], jumps_used=0, grounded=True, boost=100.0)
    _ball(a, *ball)
    _ball(b, -ball[0], ball[1], -ball[2], ball[3])
    return a, b


@pytest.mark.parametrize("arena", ARENAS)
@pytest.mark.parametrize("plan", sorted(PLANS))
def test_the_world_mirror_evolves_as_the_mirror_image(arena, plan):
    a, b = _mirrored_pair(arena)
    worst = 0.0
    for k in range(40):
        act = np.asarray(PLANS[plan](k), dtype=np.int64)
        _o, _r, _t, _tr, ia = a.step(act)
        _o, _r, _t, _tr, ib = b.step(_mirror_action(act))
        assert not ia.get("goal") and not ib.get("goal")
        ca, cb = a.cars["blue"], b.cars["orange"]
        (xa, ya, la), (xb, yb, lb) = ca.to_cm(), cb.to_cm()
        (bxa, bya), (bxb, byb) = a.ball_cm(), b.ball_cm()
        worst = max(worst, abs(xa + xb), abs(ya - yb), abs(bxa + bxb), abs(bya - byb))
        # mirrored attitude: body angle -> -body angle, spin -> -spin
        assert abs(math.remainder(ca.angle + cb.angle, 2 * math.pi)) < 1e-3, (k, ca.angle, cb.angle)
        assert abs(ca.angvel + cb.angvel) < 1e-3, (k, ca.angvel, cb.angvel)
    assert worst < 1.0, worst


@pytest.mark.parametrize("team", ("blue", "orange"))
def test_dodge_spin_is_relative_to_the_cars_nose(team):
    """A forward dodge pitches the nose DOWN, an up dodge pitches it UP, for both colours."""
    env = ActionV2Env(arena="scfield", team=team, opponent="none", episode_seconds=20.0, max_goals=9)
    env.reset(seed=0)
    car = env.cars[team]
    facing = 1.0 if team == "blue" else -1.0           # the nose's world x direction at angle 0 / pi
    for flip, nose_down in ((3, True), (1, False)):
        car.set_pose(0.0, 800.0, 0.0 if team == "blue" else math.pi, jumps_used=1, grounded=False)
        _ball(env, 1500.0 * -facing, 1500.0, 0.0, 0.0)
        env.step(np.asarray([1, 0, 0, 0, 0, 0]))
        env.step(np.asarray([1, 1, 0, flip, 0, 0]))
        # nose height rate = angular velocity x (nose lever along forward): d(nose_y)/dt = w * fx
        nose_rate = car.angvel * car.forward[0]
        assert (nose_rate < 0) == nose_down, (team, flip, car.angvel)


@pytest.mark.parametrize("arena", ARENAS)
@pytest.mark.parametrize("team", ("blue", "orange"))
def test_the_screen_stick_moves_and_dodges_the_car_toward_the_stick(arena, team):
    """Action V3 is screen-frame: right means +x, left means -x, whatever the colour."""
    for heading, drive, expect in ((0.0, 2, +1.0), (math.pi, 2, -1.0), (0.0, 0, -1.0)):
        env = ScreenEnv(arena=arena, team=team, opponent="none", episode_seconds=20.0, max_goals=9)
        env.reset(seed=5)
        car = env.agent_car
        car.set_pose(0.0, 30.0, 0.0 if team == "blue" else math.pi, jumps_used=0, grounded=True)
        _ball(env, 0.0, 2000.0, 0.0, 0.0)
        # the game has no reverse: a stick against the nose turns the car
        # around first (GSB-SIM-MATCH-GAME.md), so give it a few frames
        for _ in range(8):
            env._heading_rad = heading              # the bridge's heading estimate for this step
            env.step((drive, 0, 0, 0))
        assert math.copysign(1.0, car.vel[0]) == expect and abs(car.vel[0]) > 50.0, (heading, drive, car.vel)
    for flip, expect in ((2, +1.0), (4, -1.0)):           # V3 dodge: 2 = screen right, 4 = screen left
        env = ScreenEnv(arena=arena, team=team, opponent="none", episode_seconds=20.0, max_goals=9)
        env.reset(seed=5)
        car = env.agent_car
        car.set_pose(0.0, 600.0, 0.0 if team == "blue" else math.pi, jumps_used=1, grounded=False)
        _ball(env, 0.0, 2000.0, 0.0, 0.0)
        env._jump_held = False
        # frame 1 puts the direction on the stick, frame 2 presses Jump
        # (the game reads the direction already held - GSB-PHYSICS-PROBE.md)
        from live.bridge import FLIP_PREPRESS_FRAMES
        for _ in range(FLIP_PREPRESS_FRAMES):
            env.step((1, 1, 0, flip))
            assert not car.last_action_events.get("dodge"), car.last_action_events
        env.step((1, 1, 0, flip))
        assert car.last_action_events.get("dodge"), car.last_action_events
        assert math.copysign(1.0, car.vel[0]) == expect and abs(car.vel[0]) > 900.0, (flip, car.vel)


@pytest.mark.parametrize("arena", ARENAS)
def test_kickoff_layout_is_the_same_in_each_teams_frame(arena):
    """Per seed, the kickoff seen from the agent is the same for both colours:
    identical car distances (and S.C. Field near/far layout); the ball's
    offset toward the attacked goal is the same base value (98 cm on S.C.
    Field, 0 elsewhere) with the world jitter drawn once, so the two colours
    see +j and -j around it (a symmetric distribution, not a bias)."""
    from envs.scfield_arena import KICKOFF
    base = KICKOFF.ball_offset_toward_attacked_goal_cm if arena == "scfield" else 0.0
    rows = {}
    for team in ("blue", "orange"):
        env = ActionV2Env(arena=arena, team=team, opponent="none", episode_seconds=10.0, max_goals=1)
        out = []
        for seed in range(100):
            env.reset(seed=seed)
            d = env.attack_dir
            bx = env.ball_cm()[0]
            out.append((d * bx - base, d * (bx - env.cars[team].to_cm()[0]),
                        d * (env.cars[env.opponent_team].to_cm()[0] - bx)))
        rows[team] = np.asarray(out)
    blue, orange = rows["blue"], rows["orange"]
    if arena == "scfield":       # cars are placed relative to the ball
        np.testing.assert_allclose(blue[:, 1:], orange[:, 1:], atol=1e-3)
    else:                         # cars at +-0.55 a: the jitter swaps the two distances
        np.testing.assert_allclose(blue[:, 1], orange[:, 2], atol=1e-3)
        np.testing.assert_allclose(blue[:, 2], orange[:, 1], atol=1e-3)
    np.testing.assert_allclose(blue[:, 0], -orange[:, 0], atol=1e-3)
    assert np.all(np.abs(blue[:, 0]) <= 30.0 + 1e-6)
