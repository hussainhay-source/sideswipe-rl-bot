"""S.C. Field: the Basic horizontal layout with the REAL elevated goal.

Evidence: docs/handoff/GSB-SCFIELD-GEOMETRY-ORIGIN-SCALE.md and
docs/handoff/GSB-SCFIELD-TRAINING-ENV-AUDIT.md.

* The game loads S.C. Field as ``/Game/RL2D/Maps/Arenas/SC_Field/Stadium_Basic_P``
  (game log); the scale-free goal-spacing / goal-elevation ratio matches only
  the Basic mesh family.  Every horizontal number below is therefore the
  ``basic`` profile of ``physics.json`` (read, not copied).
* The vendored arena (``ArenaSpec.outline``) has a GROUND-LEVEL goal notch
  (y 0 .. 748).  On S.C. Field that region is a SOLID BLOCK
  (``SM_BSC_Field_GoalLower``, top 747.6 cm); the opening sits on top of it:
  - block:   x in [a, b], y in [0, 748]           (a = 2129.46, b = 2638.17)
  - opening: x in [a, b], y in [748, 1796.31]     (``SM_BSC_Field_GoalOutline`` top)
  Measured on the S.C. Field TEST RUN record: the car inside the goal stands at
  764 cm (p5-p95 736-790); at ground level ball and car never pass x = a.
* Scoring keeps the vendor rule (ball centre inside the goal zone); the zone is
  the opening, so a ball can only get there through it.

The vendored simulator is not edited: this is a subclass in the project layer.
Only ``ActionV2Env`` / ``ScreenEnv`` (MechanicsVehicle clamp) support it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any

from project_paths import ensure_vendor_on_path

ensure_vendor_on_path()

from sideswipe.arena_spec import ArenaSpec  # noqa: E402

SCFIELD_KEY = "scfield"
GOAL_FLOOR_CM = 748.0        # top of the solid block (GoalLower top 747.57; measured goal floor 764 +- 27)
GOAL_TOP_CM = 1796.31        # top of the opening (GoalOutline top; measured box top 1740 at D = 281 cm, +-2 %)
#: Rounded corners (GSB-SIM-MATCH-GAME.md section B).  Floor-wall: physics.json
#: ``corner_radius_cm`` 390 = the 390 cm tall SM_BSC_Field_QtrPipe; the car-centre
#: envelope of every live trace near the walls fits a 360 cm centre path (= 390
#: surface).  Wall-ceiling: the flat SM_BSC_Field_CeilingCircle ends at
#: |x| = 1790.11, so the upper corners are a - 1790.11 = 339.35 cm (the probe's
#: wall-to-ceiling drive fits 280-340 cm).
FLOOR_CORNER_RADIUS_CM = 390.0
CEILING_CORNER_RADIUS_CM = 2129.4575 - 1790.1099
ARC_SEGMENTS = 16            # polyline segments per 90 deg arc (sagitta < 0.5 cm)


@dataclass(frozen=True)
class KickoffLayout:
    """Measured S.C. Field kickoffs (5 kickoffs of run_20261205-233946, D = 281 cm +- 2 %).

    Distances are from the BALL.  The agent's car never moves in a TEST RUN, so
    its two distances are real spawns.  The opponent was measured at rest only
    in the near layout (-1045 cm, 2 kickoffs); in the far layout it was only
    seen already driving, so its far spawn is an ASSUMPTION (mirror of the
    agent), flagged by ``opponent_far_is_assumption``.
    """

    # 2026-12-10 (GSB-LIVE-CALIBRATION-SCALE.md): 13 recorded kickoffs re-read with the
    # corrected live scale (x 262 cm per ball diameter): player-to-ball 866 (near) /
    # 1733 (far), ball offset 31-40 (near) / 62-75 (far) cm toward the attacked goal.
    # The earlier 1045 / 1880 / 98 were measured with the old, ~9 % wide scale.
    ball_offset_toward_attacked_goal_cm: float = 50.0     # mean of the near / far readings
    agent_near_cm: float = 866.0
    agent_far_cm: float = 1733.0
    opponent_near_cm: float = 866.0
    opponent_far_cm: float = 1733.0                       # ASSUMPTION: mirror of the agent
    opponent_far_is_assumption: bool = True
    far_probability: float = 0.5                          # observed 3 far / 2 near: frequency NOT established


KICKOFF = KickoffLayout()


@dataclass(frozen=True)
class ScFieldSpec(ArenaSpec):
    """Basic layout + an elevated goal opening on top of a solid block."""

    goal_floor_cm: float = GOAL_FLOOR_CM
    goal_top_cm: float = GOAL_TOP_CM
    floor_corner_radius_cm: float = FLOOR_CORNER_RADIUS_CM
    ceiling_corner_radius_cm: float = CEILING_CORNER_RADIUS_CM

    def goal_zone(self, team: str) -> tuple[float, float, float, float]:
        a, b = self.half_width_cm, self.goal_back_cm
        if team == "blue":
            return (-b, -a, self.goal_floor_cm, self.goal_top_cm)
        if team == "orange":
            return (a, b, self.goal_floor_cm, self.goal_top_cm)
        raise ValueError(f"unknown team {team!r}")

    @staticmethod
    def _arc(cx: float, cy: float, r: float, a0: float, a1: float, n: int = ARC_SEGMENTS):
        """Points of an arc from angle a0 to a1 (radians), both ends included."""
        return [(cx + r * math.cos(a0 + (a1 - a0) * k / n), cy + r * math.sin(a0 + (a1 - a0) * k / n))
                for k in range(n + 1)]

    def corner_arcs(self) -> list[tuple[float, float, float, float, float]]:
        """(cx, cy, r, sx, sy) of the four rounded corners (see the vehicle clamp)."""
        a, c = self.half_width_cm, self.ceiling_cm
        rf, rc = self.floor_corner_radius_cm, self.ceiling_corner_radius_cm
        out = []
        for side in (1.0, -1.0):
            if rf > 0.0:
                out.append((side * (a - rf), rf, rf, side, -1.0))
            if rc > 0.0:
                out.append((side * (a - rc), c - rc, rc, side, 1.0))
        return out

    def outline(self) -> list[list[tuple[float, float]]]:
        """One closed chain: floor -> quarter pipe -> block face -> block top ->
        back wall -> goal roof -> wall -> rounded upper corner -> ceiling, mirrored."""
        a, b = self.half_width_cm, self.goal_back_cm
        f, t, c = self.goal_floor_cm, self.goal_top_cm, self.ceiling_cm
        rf, rc = self.floor_corner_radius_cm, self.ceiling_corner_radius_cm
        hp = math.pi / 2.0
        right: list[tuple[float, float]] = []
        # floor -> right wall (centre (a - rf, rf), from straight down to straight right)
        right += self._arc(a - rf, rf, rf, -hp, 0.0) if rf > 0 else [(a, 0.0)]
        right += [(a, f), (b, f), (b, t), (a, t)]
        # right wall -> ceiling (centre (a - rc, c - rc))
        right += self._arc(a - rc, c - rc, rc, 0.0, hp) if rc > 0 else [(a, c)]
        # the left side is the mirror image, walked in the same (clockwise) sense
        left = [(-x, y) for x, y in reversed(right)]
        return [right + left]

    def summary(self) -> dict[str, Any]:
        out = super().summary()
        out.update(goal_floor_cm=self.goal_floor_cm, goal_top_cm=self.goal_top_cm,
                   floor_corner_radius_cm=self.floor_corner_radius_cm,
                   ceiling_corner_radius_cm=self.ceiling_corner_radius_cm,
                   goal_centre_orange=list(self.goal_centre("orange")))
        return out


def scfield_spec() -> ScFieldSpec:
    """Build the S.C. Field spec from physics.json's ``basic`` profile."""
    from sideswipe.data import arena_spec

    basic = arena_spec("basic")
    base = {f.name: getattr(basic, f.name) for f in fields(ArenaSpec)}
    base.update(
        key=SCFIELD_KEY,
        label="S.C. Field (Stadium_Basic_P: Basic layout, elevated goal)",
        goal_height_cm=GOAL_TOP_CM - GOAL_FLOOR_CM,   # height of the opening
    )
    return ScFieldSpec(**base, goal_floor_cm=GOAL_FLOOR_CM, goal_top_cm=GOAL_TOP_CM)


def is_scfield(spec: Any) -> bool:
    return isinstance(spec, ScFieldSpec)


def resolve_arena(arena: Any) -> Any:
    """``"scfield"`` -> the S.C. Field spec; anything else is passed through unchanged."""
    if isinstance(arena, str) and arena.strip().lower() in {SCFIELD_KEY, "sc_field", "sc field"}:
        return scfield_spec()
    return arena
