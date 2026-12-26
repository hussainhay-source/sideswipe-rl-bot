"""Observation V3: the screen-observation the policy is allowed to see.

Why this exists
---------------
Observation V2 (73 fields) is *built* by the same code in the simulator and in
the live bridge, but the **values** are not comparable: in the simulator they
are exact, in the live game they come from pixels.  The compatibility audit
classified the 73 fields like this:

===========================  ==========================================
class                        count
===========================  ==========================================
Measured (exact)             11
Measured (partial)            1
Derived                      29
Estimated (shadow)           11
Unavailable                  21
===========================  ==========================================

The 21 unavailable fields are **not** removed from the builder - the builder is
protected and the live bridge still produces the full 73 values - but they are
**not given to the policy**.  Feeding a policy a field that is a constant in
the live game teaches it that the constant carries information, and it is the
single largest source of the train/live gap.

The policy input of Training V2 is therefore the 73-value bridge observation
restricted to the **52 fields the live game can actually deliver**:

* 41 fields (11 measured + 1 partial + 29 derived) are computed by the very
  same ``ObservationBridge.build()`` from the very same pixels,
* 11 fields are the bridge's *shadow* estimates, which are reproduced by the
  same shadow state machine, and
* 21 fields are dropped entirely.

Nothing is invented: a dropped field is absent, not zero-filled.  A dropped
field cannot be mistaken for information because it is not in the vector at
all, and the mapping below is a projection, not a re-ordering, so the shared
fields keep their exact names, order, units and normalisation.

The same projection is used by the live runner, so the training and the live
path cannot drift apart.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

from observations.v2 import OBS_V2_DIM, ObservationV2

# --- the fields the live game cannot deliver ------------------------------
# They are absent from the policy input; they are NOT zero filled.
DROPPED_FIELDS: tuple[str, ...] = (
    # shot: there is no HUD element for a shot type
    "shot_none", "shot_red", "shot_gold", "shot_purple",
    # contact zone: there is no HUD element for the contact zone
    "zone_none", "zone_nose", "zone_rear", "zone_wheels", "zone_other",
    # the score is HUD text: it is read by OCR outside the control loop
    "score_for", "score_against", "score_diff",
    # the last touch, the possession and the own-goal flag are not on the screen
    "last_touch_agent", "possession_agent", "own_goal_flag",
    # the body's spin rate is not observable in a 2D side view
    "car_angvel",
    # the opponent's wheel contact is not tracked
    "opp_grounded",
    # the air roll and the air control have no HUD element and no binding
    "air_roll_time", "air_control_time",
    # a stall and a flip reset have no HUD element
    "stall_count", "flip_reset_count",
)

# --- the fields the bridge reconstructs from a shadow ---------------------
# They stay in the input, but only because the *same* shadow state machine
# drives them in training and in the live game.
SHADOW_FIELDS: tuple[str, ...] = (
    "car_air_time",
    "car_jump_thrust",
    "jumps_used",
    "dodge_timer",
    "recovery_landings",
    "rejected_jumps",
    "rejected_boosts",
    "car_cos",
    "car_sin",
    "opp_cos",
    "opp_sin",
)

#: the policy input keeps the **bridge's own order**: the projection is a
#: strict subsequence of the 73 values, so every shared field keeps its name,
#: its position, its unit and its normalisation.
KEEP_FIELDS: tuple[str, ...] = tuple(
    name
    for name in ObservationV2().layout
    if name not in DROPPED_FIELDS
)


class ObservationV3:
    """The policy-facing projection of the 73-value bridge observation."""

    def __init__(self) -> None:
        self.layout = ObservationV2().layout
        self.source_dim = OBS_V2_DIM
        self.index_map: tuple[int, ...] = tuple(
            self.layout.index(name) for name in KEEP_FIELDS
        )
        self.dim = len(self.index_map)
        if self.dim != 52:  # pragma: no cover - defensive
            raise RuntimeError(
                f"Observation V3 kept {self.dim} fields, expected 52"
            )

    # ------------------------------------------------------------------
    def project(self, observation: np.ndarray | Sequence[float]) -> np.ndarray:
        """Project the 73-value bridge observation onto the 52 kept fields."""
        values = np.asarray(observation, dtype=np.float64)
        if values.shape[-1] != self.source_dim:
            raise ValueError(
                f"expected a {self.source_dim}-value observation, "
                f"got {values.shape[-1]}"
            )
        return values[..., list(self.index_map)].astype(np.float32)

    # ------------------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        measured = [n for n in KEEP_FIELDS if n not in SHADOW_FIELDS]
        return {
            "source_dim": self.source_dim,
            "dim": self.dim,
            "measured_or_derived": len(measured),
            "shadow": len(SHADOW_FIELDS),
            "dropped": len(DROPPED_FIELDS),
            "fields": list(KEEP_FIELDS),
            "shadow_fields": list(SHADOW_FIELDS),
            "dropped_fields": list(DROPPED_FIELDS),
        }


OBS_V3_DIM = ObservationV3().dim


def project(observation: np.ndarray) -> np.ndarray:
    """Module level convenience wrapper around :meth:`ObservationV3.project`."""
    return ObservationV3().project(observation)
