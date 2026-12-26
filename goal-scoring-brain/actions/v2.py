"""Action V2: a real, simulator-backed mechanics action space.

Why ``MultiDiscrete`` and not a ``Box``
---------------------------------------
Sideswipe's touch controls are buttons and an eight-way joystick.  A padded
``Box`` would invent analog values the extracted game does not expose and would
let a policy request, for example, 0.37 of a jump.  ``MultiDiscrete`` represents
the actual discrete controls without hiding their semantics:

===========  ============================================================
index  size  meaning
===========  ============================================================
0      3     longitudinal drive: -1, 0, +1
1      2     jump held: released, held
2      2     boost held: off, on
3      9     flip/dodge direction in the car frame: neutral + 8 directions
4      3     air roll: none, counter-clockwise, clockwise
5      3     air control: none, nose-up torque, nose-down torque
===========  ============================================================

This yields 3 * 2 * 2 * 9 * 3 * 3 = 972 syntactically valid combinations.  Many
combinations are *semantically gated* by the simulator rather than forbidden by
the space: air roll does nothing while grounded, a flip direction is ignored
unless a jump edge is available, and a boost request with no fuel does nothing.
The vehicle rejects those requests explicitly instead of silently using them.

Jump is represented as a **held button**, not a one-frame edge.  The vehicle
turns a rising edge into a jump/dodge and applies the extracted ``JumpForceTime``
only while the button remains held.  Releasing cancels the remaining thrust.
This is the only way to make jump timing/hold testable.

The continuous ``roll`` input of the vendored PhysicsGym ``Vehicle`` is *not*
reused as a fake air-roll button.  V2 owns a separate air-roll channel and a
separate air-control channel.
"""

from __future__ import annotations

import itertools
from typing import Any, Iterable

import numpy as np
from gymnasium import spaces

DRIVE_VALUES: tuple[float, float, float] = (-1.0, 0.0, 1.0)
JUMP_VALUES: tuple[int, int] = (0, 1)          # released, held
BOOST_VALUES: tuple[int, int] = (0, 1)         # off, on
FLIP_DIRECTIONS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),                                  # 0 neutral = double jump
    (0.0, 1.0),                                  # 1 up
    (0.7071067811865476, 0.7071067811865476),    # 2 up-forward
    (1.0, 0.0),                                  # 3 forward
    (0.7071067811865476, -0.7071067811865476),   # 4 down-forward
    (0.0, -1.0),                                 # 5 down
    (-0.7071067811865476, -0.7071067811865476),  # 6 down-back
    (-1.0, 0.0),                                 # 7 back
    (-0.7071067811865476, 0.7071067811865476),   # 8 up-back
)
FLIP_LABELS: tuple[str, ...] = (
    "neutral",
    "up",
    "up-forward",
    "forward",
    "down-forward",
    "down",
    "down-back",
    "back",
    "up-back",
)
AIR_ROLL_VALUES: tuple[int, int, int] = (0, 1, 2)   # none, CCW, CW
AIR_ROLL_LABELS: tuple[str, str, str] = ("none", "ccw", "cw")
AIR_CONTROL_VALUES: tuple[int, int, int] = (0, 1, 2)  # none, nose-up, nose-down
AIR_CONTROL_LABELS: tuple[str, str, str] = ("none", "nose-up", "nose-down")

N_VEC: tuple[int, ...] = (
    len(DRIVE_VALUES),
    len(JUMP_VALUES),
    len(BOOST_VALUES),
    len(FLIP_DIRECTIONS),
    len(AIR_ROLL_VALUES),
    len(AIR_CONTROL_VALUES),
)
ACTION_COUNT = int(np.prod(N_VEC))

# Materialised only for documentation/tests.  Environment spaces use N_VEC.
ACTION_MEANINGS: tuple[tuple[int, int, int, int, int, int], ...] = tuple(
    itertools.product(
        range(N_VEC[0]),
        range(N_VEC[1]),
        range(N_VEC[2]),
        range(N_VEC[3]),
        range(N_VEC[4]),
        range(N_VEC[5]),
    )
)
ACTION_LABELS: tuple[str, ...] = tuple(
    "drive={:+.0f}, jump_held={}, boost={}, flip={}, air_roll={}, air_control={}".format(
        DRIVE_VALUES[d],
        j,
        b,
        FLIP_LABELS[f],
        AIR_ROLL_LABELS[r],
        AIR_CONTROL_LABELS[a],
    )
    for d, j, b, f, r, a in ACTION_MEANINGS
)

UNAVAILABLE_CONTROLS: dict[str, str] = {
    "analog_joystick": (
        "The extracted game exposes an eight-way joystick; V2 uses neutral + "
        "8 discrete directions rather than inventing arbitrary analog angles."
    ),
    "analog_throttle": "Drive is three-way (back / neutral / forward).",
    "analog_boost": "Boost is binary in PhysicsGym.",
    "separate_air_roll_axis": (
        "Air roll is a three-state button (none / CCW / CW), not an analog axis."
    ),
    "true_3d_axes": (
        "PhysicsGym is a 2D side-view simulator: there is no yaw or 3D air roll "
        "axis.  'Air roll' rotates the 2D body about Z."
    ),
}


def action_space() -> spaces.MultiDiscrete:
    """Return a fresh space so callers cannot mutate a shared instance."""
    return spaces.MultiDiscrete(list(N_VEC))


class ActionV2:
    """Validate and decode Action V2 into the mechanics controller dictionary."""

    space = action_space
    action_space = staticmethod(action_space)
    nvec = N_VEC
    action_count = ACTION_COUNT
    meanings = ACTION_MEANINGS
    labels = ACTION_LABELS
    flip_directions = FLIP_DIRECTIONS

    @staticmethod
    def validate(action: Any) -> np.ndarray:
        arr = np.asarray(action)
        if arr.shape != (6,):
            raise ValueError(f"Action V2 must have shape (6,), got {arr.shape}")
        if not np.issubdtype(arr.dtype, np.integer):
            if not np.all(np.equal(arr, np.floor(arr))):
                raise ValueError(f"Action V2 requires integer components, got {arr!r}")
        values = arr.astype(np.int64, copy=False)
        for index, (value, size) in enumerate(zip(values, N_VEC)):
            if not (0 <= int(value) < int(size)):
                raise ValueError(
                    f"Action V2 component {index}={int(value)} out of range 0..{size - 1}"
                )
        return values

    @classmethod
    def to_control(cls, action: Any) -> dict[str, Any]:
        drive_i, jump_i, boost_i, flip_i, roll_i, control_i = (
            int(v) for v in cls.validate(action)
        )
        flip_x, flip_y = FLIP_DIRECTIONS[flip_i]
        return {
            "move": float(DRIVE_VALUES[drive_i]),
            "jump": bool(jump_i),                 # held state
            "boost": bool(boost_i),
            "flip_dir": (float(flip_x), float(flip_y)),
            "flip_index": flip_i,
            "air_roll": -1.0 if roll_i == 2 else float(roll_i),  # 0, +1 CCW, -1 CW
            "air_control": -1.0 if control_i == 2 else float(control_i),
        }

    @classmethod
    def from_v1(cls, action: Any) -> np.ndarray:
        """Map a V1 action into the V2 space without changing its meaning.

        V1 has no flip direction, so it becomes V2's neutral direction.  The
        mapped V2 jump value is a *one-frame hold* because V1 jump was an edge
        request; a caller that wants a long hold must repeat the value.
        """
        v1 = np.asarray(action, dtype=np.int64)
        if v1.shape != (3,):
            raise ValueError(f"Action V1 must have shape (3,), got {v1.shape}")
        return np.asarray(
            [v1[0], v1[1], v1[2], 0, 0, 0],
            dtype=np.int64,
        )

    @classmethod
    def describe(cls, action: Any) -> dict[str, Any]:
        values = cls.validate(action)
        d, j, b, f, r, a = (int(v) for v in values)
        return {
            "action": values.tolist(),
            "drive": DRIVE_VALUES[d],
            "jump_held": bool(j),
            "boost_held": bool(b),
            "flip_direction": FLIP_LABELS[f],
            "flip_local": list(FLIP_DIRECTIONS[f]),
            "air_roll": AIR_ROLL_LABELS[r],
            "air_control": AIR_CONTROL_LABELS[a],
            "label": cls.labels[ACTION_MEANINGS.index(tuple(int(v) for v in values))],
        }

    @classmethod
    def all_controls(cls) -> Iterable[dict[str, Any]]:
        for meaning in ACTION_MEANINGS:
            yield cls.to_control(meaning)
