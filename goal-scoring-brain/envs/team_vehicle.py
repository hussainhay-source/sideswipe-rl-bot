"""Team-aware adapter around PhysicsGym's Vehicle.

PhysicsGym's ``Vehicle`` was written for the blue car.  It keeps a car at body
angle 0 and treats the ground tangent as +X.  Simply placing an orange car at
``angle=pi`` makes its suspension probes point upward (the car is interpreted
as upside down), so it falls and flips on the first tick.

This subclass keeps the vendored body upright at angle 0 for physics/probes and
keeps a separate *logical* heading for the team (0 for blue, pi for orange).
Action V1's forward/backward is mapped from that logical heading to the world
tangent.  The vendor copy is not modified.
"""

from __future__ import annotations

import math
from typing import Any

from project_paths import ensure_vendor_on_path

ensure_vendor_on_path()

from sideswipe.vehicle import Vehicle  # noqa: E402


class TeamVehicle(Vehicle):
    """Vehicle with a logical team heading and upright physics body."""

    def __init__(self, world, x_cm: float, y_cm: float, angle: float = 0.0,
                 team: str = "blue", arena=None):
        self._facing_sign = 1.0 if team == "blue" else -1.0
        self.logical_angle = 0.0 if team == "blue" else math.pi
        self._local_move = 0.0
        self._boost_direction = self._heading_vector()
        # Vehicle.__init__ calls reset(); the override below keeps body angle 0.
        super().__init__(world, x_cm, y_cm, angle, team=team, arena=arena)

    def _heading_vector(self) -> tuple[float, float]:
        return (math.cos(self.logical_angle), math.sin(self.logical_angle))

    def reset(self, x_cm: float, y_cm: float, angle: float = 0.0) -> None:
        # Both team bodies stay upright for the vendor's downward probes.  The
        # requested angle is represented by logical_angle, not by the Box2D body.
        super().reset(x_cm, y_cm, 0.0)
        self.logical_angle = 0.0 if getattr(self, "team", "blue") == "blue" else math.pi
        self._boost_direction = self._heading_vector()
        self._local_move = 0.0

    def to_cm(self) -> tuple[float, float, float]:
        p = self.body.position
        return p.x * 100.0, p.y * 100.0, self.logical_angle

    def _apply_boost(self, direction, dt: float) -> None:
        # Ignore the vendor's sign-derived direction; Action V1 forward/backward
        # is local to the team's logical heading.
        super()._apply_boost(self._boost_direction, dt)

    def pre_step(self, dt: float, action: dict[str, Any]) -> None:
        local_move = float(action.get("move", 0.0))
        self._local_move = local_move
        heading = self._heading_vector()
        if local_move < 0.0:
            self._boost_direction = (-heading[0], -heading[1])
        else:
            self._boost_direction = heading

        # The vendor's ground tangent is +X.  Convert the local move into that
        # world tangent; blue is identity, orange is inverted.
        mapped = dict(action)
        mapped["move"] = local_move * self._facing_sign
        super().pre_step(dt, mapped)
