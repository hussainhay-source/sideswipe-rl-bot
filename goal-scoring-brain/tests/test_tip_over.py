"""A car that lands standing on its nose / tail tips onto its wheels (as in the game).

Before the fix the simulated car stood on its nose forever and never counted
as grounded (GSB-SIM-MATCH-GAME.md, remaining difference 4).
"""

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.screen_env import ScreenEnv  # noqa: E402


def _run(env, sx, sy, jump, n):
    env._control_for = lambda _a, _c=(sx, sy, jump, False): env.raw_control(*_c)
    for _ in range(n):
        env.step((1, 0, 0, 0))


@pytest.mark.parametrize("team", ["orange", "blue"])
@pytest.mark.parametrize("stick_y", [-1, 1])
def test_a_car_landing_on_its_nose_or_tail_tips_onto_its_wheels(team, stick_y):
    env = ScreenEnv(arena="scfield", team=team, opponent="none", episode_seconds=60.0, max_goals=9)
    env.reset(seed=0)
    car = env.agent_car
    _run(env, 0, 0, False, 30)
    _run(env, 0, 0, True, 12)          # jump
    _run(env, 0, stick_y, False, 36)   # nose down / up in the air
    standing = abs(math.sin(car.angle)) > 0.9
    assert standing, math.degrees(car.angle)
    _run(env, 0, 0, False, 30)         # release: it lands and tips over
    assert car.grounded
    assert abs(math.sin(car.angle)) < 0.2, math.degrees(car.angle)


def test_a_held_stick_keeps_air_control_instead_of_tipping():
    env = ScreenEnv(arena="scfield", team="orange", opponent="none", episode_seconds=60.0, max_goals=9)
    env.reset(seed=0)
    car = env.agent_car
    _run(env, 0, 0, False, 30)
    _run(env, 0, 0, True, 12)
    _run(env, 0, -1, False, 60)        # still holding the stick down after landing
    assert not car.last_action_events.get("tip_over")
