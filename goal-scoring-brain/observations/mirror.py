"""Colour mirror (GSB-TRAINING-V5.md).

The 52-value observation describes the world in a fixed frame (x grows to
the right) plus ``attack_dir``.  A policy therefore sees the two seats as two
different, mirrored games and learns the one it plays more often (the "own
goal right" seat, sim orange, = every live match) much better.  In self-play
its opponent sits in the other seat - its weak one.

With the mirror, a car whose own goal is on the LEFT (sim blue) sees the
world reflected left-right, exactly as if its own goal were on the right,
and its screen-frame dodge left/right is swapped back.  Both seats are then
the same game: one skill, full-strength self-play opponents.  The "own goal
right" seat - the live one - is never changed.
"""

from __future__ import annotations

import numpy as np

from observations.v3 import KEEP_FIELDS

#: fields that change sign under x -> -x (positions, x velocities, cosines of
#: directions, the attack direction); everything else is unchanged
MIRRORED_FIELDS = (
    "car_x", "car_vx", "car_cos",
    "ball_x", "ball_vx", "ball_cos", "ball_dx",
    "opp_x", "opp_vx", "opp_ball_dx",   # opp_cos/opp_sin are constants (the
                                       # opponent's heading is not observed)
    "goal_cos", "own_goal_cos", "attack_dir",
)
MIRROR_SIGN = np.array([-1.0 if f in MIRRORED_FIELDS else 1.0 for f in KEEP_FIELDS], dtype=np.float32)

#: Action V3 dodge index in the screen frame: 2 = right, 4 = left
DODGE_SWAP = {2: 4, 4: 2}


def mirror_observation(obs: np.ndarray) -> np.ndarray:
    return (np.asarray(obs, dtype=np.float32) * MIRROR_SIGN).astype(np.float32)


def mirror_action(values: list[int]) -> list[int]:
    out = list(values)
    if len(out) >= 4:
        out[3] = DODGE_SWAP.get(int(out[3]), int(out[3]))
    return out


def mirrored_seat(team: str) -> bool:
    """The seat that is reflected: own goal on the left (sim blue)."""
    return team == "blue"
