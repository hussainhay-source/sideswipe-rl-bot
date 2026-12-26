"""The 2D arena built from Box2D chain shapes.

Geometry source
---------------
Every number comes from :class:`sideswipe.arena_spec.ArenaSpec`, loaded from
``physics.json -> arena.profiles``.  That file was populated from the cooked
static-mesh bounds of the shipped game (``SM_BSC_Field_*`` for ``basic`` and
``SM_LongField_*`` for ``longfield``).

The exact collision splines are authored inside the cooked level package
(``BP_World`` -> ``MakeSplineCompsFromChains`` -> ``b2ChainShape``) and that
package's export data is obfuscated, so the outline here is the standard
rectangle-with-goal-notch reconstruction built from the real mesh bounds.

Nothing in this module hard-codes an arena size: pass a spec in, or let it
fall back to ``physics.json -> arena.default``.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from Box2D import b2World

from .arena_spec import ArenaSpec
from .data import arena_spec
from .world import GameContactListener, make_static_chain


def default_arena(spec: ArenaSpec | str | None = None) -> list[list[tuple[float, float]]]:
    """Closed outline of the selected field, in centimetres."""
    return arena_spec(spec).outline()


class Arena:
    def __init__(
        self,
        world: b2World,
        spec: ArenaSpec | str | None = None,
        chains: Iterable[Sequence[tuple[float, float]]] | None = None,
    ):
        # Backwards compatibility: ``Arena(world, chains)`` used to be legal.
        if spec is not None and not isinstance(spec, (ArenaSpec, str)):
            chains = spec  # type: ignore[assignment]
            spec = None

        self.spec: ArenaSpec = arena_spec(spec)
        self.half_width = self.spec.half_width_cm
        self.ceiling = self.spec.ceiling_cm
        self.goal_height = self.spec.goal_height_cm
        self.goal_depth = self.spec.goal_depth_cm
        self.goal_front = self.spec.goal_front_cm
        self.goal_back = self.spec.goal_back_cm

        chains = list(chains) if chains is not None else self.spec.outline()
        self.chains = [list(map(tuple, c)) for c in chains]
        self.bodies = [
            make_static_chain(world, c, category="StaticLevel", friction=1.0)
            for c in self.chains
        ]

        self.goal_zones = {
            "blue": self.spec.goal_zone("blue"),
            "orange": self.spec.goal_zone("orange"),
        }
        self.goal_centres = {
            "blue": self.spec.goal_centre("blue"),
            "orange": self.spec.goal_centre("orange"),
        }

    @property
    def key(self) -> str:
        return self.spec.key

    # -- helpers ---------------------------------------------------------
    def ball_in_goal(self, x: float, y: float) -> str | None:
        for team, (x0, x1, y0, y1) in self.goal_zones.items():
            if x0 <= x <= x1 and y0 - 200.0 <= y <= y1 + 100.0:
                return team
        return None

    def outline(self) -> list[tuple[float, float]]:
        """Flat list of points for debug drawing."""
        pts: list[tuple[float, float]] = []
        for chain in self.chains:
            pts.extend(chain)
        return pts


def attach_contact_listener(world: b2World) -> GameContactListener:
    listener = GameContactListener()
    world.contactListener = listener
    return listener
