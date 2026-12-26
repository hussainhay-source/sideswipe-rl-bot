"""Action V3: the action space the real BlueStacks controls can execute.

What the keyboard can really do
-------------------------------
The game's own InputMapper (``com.Psyonix.RL2D.cfg``, scheme ``Default``)
binds exactly five things:

=========  =============================  ===========================
key        game control                   support
=========  =============================  ===========================
W / S      the virtual stick, up / down   supported
A / D      the virtual stick, left/right  supported
Space      the Jump button (held)        supported
Shift      the Boost button               supported
C / Q      emote / reset                  not needed
=========  =============================  ===========================

There is **no** binding for an air roll and **none** for an air control, and
the stick is four-way, so eight directions are impossible.

Two proven defects of the Action V2 -> control mapping (fixed here)
------------------------------------------------------------------
1. **The flip direction was computed and thrown away.**  The old bridge built
   the flip's world direction, reduced it to the nearest D-pad axis, counted it
   as "degraded" - and then sent the *drive* direction to the controller.  The
   game reads the stick direction at the moment of the jump press as the dodge
   direction, so **every dodge in the first live match was executed in the
   drive's direction**, not the requested one.
2. **The drive and the flip were rotated twice.**  The bridge rotated the
   car's frame direction into the screen frame with its estimated heading and
   then sent a screen-absolute key; the game itself already interprets the
   stick relative to the car ("The car will point in the direction you are
   pointing with the joystick").  The rotation is kept - it is the only way to
   turn a car-frame intent into a screen key - but it is now applied **once**,
   and the *training environment executes the action through the very same
   conversion*, so the policy learns against the real quantisation.

The new space
-------------
=========  =====  ==================================================
axis      size   meaning
=========  =====  ==================================================
0         3      drive: -1 (reverse), 0, +1 (forward) in the car frame
1         2      jump held
2         2      boost held
3         5      dodge direction in the **screen** frame: neutral + the
                  four directions the four-way stick can express exactly
=========  =====  ==================================================

The dodge direction is expressed in the screen frame on purpose: the four
stick directions are then reproduced **exactly** by the keyboard, while the
four diagonals - which the four-way stick can only approximate - are removed
from the space instead of being requested and silently degraded.

``air_roll`` and ``air_control`` are gone: they have no binding, so a policy
that uses them is a policy that cannot be played.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

DRIVE_VALUES: tuple[float, float, float] = (-1.0, 0.0, 1.0)
JUMP_VALUES: tuple[int, int] = (0, 1)
BOOST_VALUES: tuple[int, int] = (0, 1)

#: the dodge directions in the screen frame: neutral + the four exact stick
#: directions.  The screen frame's y points up, like the arena's.
FLIP_SCREEN_DIRECTIONS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),    # 0 neutral -> the Double Jump
    (0.0, 1.0),    # 1 up
    (1.0, 0.0),    # 2 right
    (0.0, -1.0),   # 3 down
    (-1.0, 0.0),   # 4 left
)
FLIP_SCREEN_LABELS: tuple[str, ...] = ("neutral", "up", "right", "down", "left")

N_VEC: tuple[int, ...] = (
    len(DRIVE_VALUES),
    len(JUMP_VALUES),
    len(BOOST_VALUES),
    len(FLIP_SCREEN_DIRECTIONS),
)
ACTION_COUNT = int(np.prod(N_VEC))

ACTION_MEANINGS: tuple[tuple[int, int, int, int], ...] = tuple(
    itertools.product(
        range(N_VEC[0]), range(N_VEC[1]), range(N_VEC[2]), range(N_VEC[3])
    )
)
ACTION_LABELS: tuple[str, ...] = tuple(
    "drive={:+.0f}, jump_held={}, boost={}, dodge={}".format(
        DRIVE_VALUES[d], j, b, FLIP_SCREEN_LABELS[f]
    )
    for d, j, b, f in ACTION_MEANINGS
)

#: the axes that were dropped compared with Action V2, and why
DROPPED_AXES: dict[str, str] = {
    "air_roll": (
        "No binding exists in the game's InputMapper.  The game can only "
        "rotate the car 180 degrees with a raw touch on empty screen space, "
        "which this project has never validated and must not enable."
    ),
    "air_control": (
        "No binding exists in the game's InputMapper and no HUD element "
        "reports it, so it can neither be executed nor observed."
    ),
}


class ActionV3:
    """The executable Action V3 space."""

    n_vec = N_VEC
    action_count = ACTION_COUNT

    @staticmethod
    def space() -> Any:
        from gymnasium import spaces

        return spaces.MultiDiscrete(N_VEC)

    # ------------------------------------------------------------------
    @staticmethod
    def drive_value(index: int) -> float:
        return DRIVE_VALUES[int(index)]

    @staticmethod
    def flip_screen_direction(index: int) -> tuple[float, float]:
        return FLIP_SCREEN_DIRECTIONS[int(index)]

    @staticmethod
    def describe(action: Any) -> dict[str, Any]:
        values = [int(v) for v in np.asarray(action).reshape(-1)[:4]]
        while len(values) < 4:
            values.append(0)
        return {
            "label": ACTION_LABELS[
                ACTION_MEANINGS.index(tuple(values))  # type: ignore[arg-type]
            ],
            "drive": DRIVE_VALUES[values[0]],
            "jump_held": values[1],
            "boost_held": values[2],
            "dodge_screen_direction": FLIP_SCREEN_DIRECTIONS[values[3]],
            "dodge_label": FLIP_SCREEN_LABELS[values[3]],
        }
