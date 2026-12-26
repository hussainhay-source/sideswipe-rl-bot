"""Geometry of the two playable Sideswipe arenas.

Every number here comes from ``physics.json -> arena.profiles``, which was in
turn read from the cooked static-mesh bounds of the shipped game.

Important: ``goal_depth_cm`` is the distance from the sideline
(``x = +/- half_width_cm``) to the goal *back* plane.  It is **not** the full
length of the goal mesh -- the mesh is ~645 cm long on both arenas and pokes
~137 cm into the pitch.  Using the mesh length as a depth double-counts that
overlap, which is why the old 645/2774 numbers were wrong.

The two layouts are genuinely different (not cosmetic):

===========  ==============  ================  ==============
arena        half width      goal depth        full width
===========  ==============  ================  ==============
``basic``    2129.4575 cm    508.7095 cm       4258.915 cm
``longfield`` 3408.002 cm    506.661 cm        6816.004 cm
===========  ==============  ================  ==============
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ArenaSpec:
    """One arena layout, in centimetres, in the game's world coordinates."""

    key: str
    label: str
    half_width_cm: float
    ceiling_cm: float
    goal_height_cm: float
    goal_depth_cm: float
    goal_front_cm: float
    goal_back_cm: float
    goal_frame_x_cm: float
    corner_radius_cm: float
    meshes: dict[str, Any] = field(default_factory=dict)

    # -- construction ---------------------------------------------------
    @classmethod
    def from_dict(cls, key: str, data: dict[str, Any]) -> "ArenaSpec":
        half = float(data["pitch_half_width_cm"])
        depth = float(data["goal_depth_cm"])
        back = float(data.get("goal_back_cm", half + depth))
        if abs((half + depth) - back) > 1e-3:
            raise ValueError(
                f"arena {key!r}: pitch_half_width_cm + goal_depth_cm = "
                f"{half + depth:.4f} but goal_back_cm = {back:.4f}"
            )
        return cls(
            key=key,
            label=str(data.get("label", key)),
            half_width_cm=half,
            ceiling_cm=float(data["ceiling_height_cm"]),
            goal_height_cm=float(data["goal_height_cm"]),
            goal_depth_cm=depth,
            goal_front_cm=float(data.get("goal_front_cm", half - 136.7)),
            goal_back_cm=back,
            goal_frame_x_cm=float(data.get("goal_frame_x_cm", back - 72.0)),
            corner_radius_cm=float(data.get("corner_radius_cm", 0.0)),
            meshes=dict(data.get("meshes") or {}),
        )

    # -- derived geometry -----------------------------------------------
    @property
    def width_cm(self) -> float:
        return 2.0 * self.half_width_cm

    @property
    def goal_mesh_length_cm(self) -> float:
        """Length of the goal mesh itself (it overlaps the pitch)."""
        return self.goal_back_cm - self.goal_front_cm

    def goal_zone(self, team: str) -> tuple[float, float, float, float]:
        """(x_min, x_max, y_min, y_max) of the goal defended by ``team``."""
        a = self.half_width_cm
        b = self.goal_back_cm
        g = self.goal_height_cm
        if team == "blue":
            return (-b, -a, 0.0, g)
        if team == "orange":
            return (a, b, 0.0, g)
        raise ValueError(f"unknown team {team!r}")

    def goal_centre(self, team: str) -> tuple[float, float]:
        x0, x1, y0, y1 = self.goal_zone(team)
        return (0.5 * (x0 + x1), 0.5 * (y0 + y1))

    def outline(self) -> list[list[tuple[float, float]]]:
        """Closed collision outline in centimetres (one chain)."""
        a = self.half_width_cm
        d = self.goal_depth_cm
        g = self.goal_height_cm
        c = self.ceiling_cm
        return [[
            (a, 0.0),
            (a + d, 0.0),
            (a + d, g),
            (a, g),
            (a, c),
            (-a, c),
            (-a, g),
            (-a - d, g),
            (-a - d, 0.0),
            (-a, 0.0),
        ]]

    # -- helpers ---------------------------------------------------------
    def summary(self) -> dict[str, float | str]:
        return {
            "arena": self.key,
            "label": self.label,
            "half_width_cm": self.half_width_cm,
            "width_cm": self.width_cm,
            "ceiling_cm": self.ceiling_cm,
            "goal_height_cm": self.goal_height_cm,
            "goal_depth_cm": self.goal_depth_cm,
            "goal_front_cm": self.goal_front_cm,
            "goal_back_cm": self.goal_back_cm,
        }
