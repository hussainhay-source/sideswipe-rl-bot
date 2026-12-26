"""Action V1: exactly 12 discrete controls via ``MultiDiscrete([3, 2, 2])``.

Layout
------
dimension 0 (3 values): longitudinal drive
    0 -> backward  (move = -1)
    1 -> neutral   (move =  0)
    2 -> forward   (move = +1)
dimension 1 (2 values): jump press
    0 -> no jump request
    1 -> jump request (the environment converts a held request into one edge)
dimension 2 (2 values): boost
    0 -> no boost
    1 -> boost while fuel remains

The vendored PhysicsGym ``Vehicle.pre_step`` also accepts a continuous ``roll``
input.  Action V1 deliberately does **not** expose it: the required discrete
space has no third action dimension.  The adapter therefore sends ``roll=0``.
This missing degree of freedom is documented instead of being replaced by a
fake value.  Analog steering, analog throttle and a separate jump-release
button are likewise unavailable by design in V1.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
from gymnasium import spaces

MOVE_VALUES: tuple[float, float, float] = (-1.0, 0.0, 1.0)
ACTION_MEANINGS: tuple[tuple[int, int, int], ...] = tuple(
    (move_index, jump, boost)
    for move_index in range(3)
    for jump in range(2)
    for boost in range(2)
)

# Human-readable documentation used by tests and the final report.
ACTION_LABELS: tuple[str, ...] = tuple(
    f"move={MOVE_VALUES[move]:+.0f}, jump={jump}, boost={boost}"
    for move, jump, boost in ACTION_MEANINGS
)

UNAVAILABLE_CONTROLS: dict[str, str] = {
    "roll": "No third action dimension exists in MultiDiscrete([3,2,2]).",
    "analog_move": "Move is quantized to backward / neutral / forward.",
    "analog_boost": "Boost is binary in PhysicsGym.",
    "separate_jump_release": "Jump is an edge request; release is implicit.",
}


def action_space() -> spaces.MultiDiscrete:
    """Return a fresh action space so callers cannot mutate a shared instance."""
    return spaces.MultiDiscrete([3, 2, 2])


class ActionV1:
    """Convert between Action V1 and PhysicsGym's control dictionary."""

    space = action_space
    meanings = ACTION_MEANINGS
    labels = ACTION_LABELS

    @staticmethod
    def validate(action: Any) -> np.ndarray:
        arr = np.asarray(action)
        if arr.shape != (3,):
            raise ValueError(f"Action V1 must have shape (3,), got {arr.shape}")
        if not np.issubdtype(arr.dtype, np.integer):
            # Lists of plain Python ints become int64; floats are a caller bug.
            if not np.all(np.equal(arr, np.floor(arr))):
                raise ValueError(f"Action V1 requires integer components, got {arr!r}")
        values = arr.astype(np.int64, copy=False)
        if not (0 <= values[0] <= 2 and 0 <= values[1] <= 1 and 0 <= values[2] <= 1):
            raise ValueError(f"Action V1 component out of range: {values.tolist()}")
        return values

    @classmethod
    def to_control(cls, action: Any) -> dict[str, Any]:
        move_index, jump, boost = (int(v) for v in cls.validate(action))
        return {
            "move": float(MOVE_VALUES[move_index]),
            "roll": 0.0,
            "jump": bool(jump),
            "boost": bool(boost),
        }

    @staticmethod
    def from_box_action(action: Any) -> np.ndarray:
        """Quantize a PhysicsGym box/dict action to Action V1.

        This is used only for the evaluation harness's ScriptedBot reference.
        The continuous move component is thresholded, jump/boost become binary
        requests and the continuous ``roll`` component is intentionally dropped.
        """
        if isinstance(action, dict):
            move = float(np.asarray(action.get("move", [0.0])).reshape(-1)[0])
            jump = bool(np.asarray(action.get("jump", 0)).reshape(-1)[0])
            boost = bool(np.asarray(action.get("boost", 0)).reshape(-1)[0])
        else:
            arr = np.asarray(action, dtype=float).reshape(-1)
            move = float(arr[0]) if arr.size > 0 else 0.0
            jump = bool(arr[2] > 0.5) if arr.size > 2 else False
            boost = bool(arr[3] > 0.5) if arr.size > 3 else False

        if move > 0.15:
            move_index = 2
        elif move < -0.15:
            move_index = 0
        else:
            move_index = 1
        return np.asarray([move_index, int(jump), int(boost)], dtype=np.int64)

    @classmethod
    def describe(cls, action: Any) -> dict[str, Any]:
        values = cls.validate(action)
        move_index, jump, boost = (int(v) for v in values)
        return {
            "action": values.tolist(),
            "move": MOVE_VALUES[move_index],
            "jump_requested": bool(jump),
            "boost_requested": bool(boost),
            "roll": 0.0,
            "label": cls.labels[ACTION_MEANINGS.index((move_index, jump, boost))],
        }

    @classmethod
    def all_controls(cls) -> Iterable[dict[str, Any]]:
        for meaning in ACTION_MEANINGS:
            yield cls.to_control(meaning)
