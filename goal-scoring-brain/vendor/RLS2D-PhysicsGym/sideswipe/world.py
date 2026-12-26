"""Box2D glue: unit conversion, collision filters, raycasts, contact overrides.

The game ships ``Box2DIntegration`` as a UE4 plugin and simulates at a fixed
30 Hz tick.  The simulation here therefore uses Box2D with the exact same
fixture values (friction / restitution / density / shape) but expressed in
metres so that Box2D's internal tolerances (``b2_linearSlop`` etc.) behave.
"""

from __future__ import annotations

import math
from typing import Optional

from Box2D import (
    b2BodyDef,
    b2ChainShape,
    b2CircleShape,
    b2ContactListener,
    b2FixtureDef,
    b2PolygonShape,
    b2RayCastCallback,
    b2Vec2,
    b2World,
    b2_dynamicBody,
    b2_kinematicBody,
    b2_staticBody,
)

from .data import CFG

CM = 0.01  # metres per centimetre


def to_m(v: float) -> float:
    return v * CM


def to_cm(v: float) -> float:
    return v / CM


def vec_to_m(x_cm: float, y_cm: float) -> b2Vec2:
    return b2Vec2(x_cm * CM, y_cm * CM)


def to_cm_tuple(v: b2Vec2) -> tuple[float, float]:
    return (v.x * 100.0, v.y * 100.0)


# --- collision categories (2DCollisionDefs) --------------------------------
CATEGORY_BITS: dict[str, int] = {
    name: 1 << i for i, name in enumerate(CFG["collision"]["categories"].keys())
}


def mask_for(category: str) -> int:
    mask = 0
    for other in CFG["collision"]["categories"][category]:
        mask |= CATEGORY_BITS[other]
    return mask


def category_bit(category: str) -> int:
    return CATEGORY_BITS[category]


# --- raycasting -------------------------------------------------------------
def raycast(world: b2World, p1: b2Vec2, p2: b2Vec2, mask: int = 0xFFFF,
            ignore_body=None) -> Optional[tuple[float, b2Vec2, b2Vec2]]:
    """Return ``(fraction, point, normal)`` for the closest hit, or ``None``."""
    best: list = []

    class _CB(b2RayCastCallback):
        def ReportFixture(self, fixture, point, normal, fraction):  # noqa: N802
            if mask and not (int(fixture.filterData.categoryBits) & mask):
                return -1.0
            if ignore_body is not None and fixture.body is ignore_body:
                return -1.0
            if not best or fraction < best[0]:
                best[:] = [fraction, b2Vec2(point), b2Vec2(normal)]
            return fraction

    world.RayCast(_CB(), p1, p2)
    if not best:
        return None
    return best[0], best[1], best[2]


# --- contact overrides ------------------------------------------------------
class GameContactListener(b2ContactListener):
    """Applies the game's per-category restitution/friction overrides."""

    def PreSolve(self, contact, oldManifold):  # noqa: N802 (Box2D casing)
        fa, fb = contact.fixtureA, contact.fixtureB
        ca = int(fa.filterData.categoryBits)
        cb = int(fb.filterData.categoryBits)
        ball = category_bit("Ball")
        static = category_bit("StaticLevel") | category_bit("StaticLevel_CarOnly")
        car = category_bit("Car")

        if (ca == ball and cb & static) or (cb == ball and ca & static):
            # Ball.StaticLevelRestitutionOverride = 0.7
            self._set(contact, "restitution", CFG["ball"]["static_level_restitution_override"])
        elif (ca == ball and cb & car) or (cb == ball and ca & car):
            # Ball.VehicleFrictionOverride = 0.5
            self._set(contact, "friction", CFG["ball"]["vehicle_friction_override"])

    @staticmethod
    def _set(contact, what: str, value: float) -> None:
        try:
            setattr(contact, what, float(value))
        except Exception:
            pass


# --- factory helpers --------------------------------------------------------
def make_static_chain(world: b2World, points_cm, category: str = "StaticLevel",
                      friction: float = 0.5, restitution: float = 0.0):
    """Create a static Box2D chain body from a polyline given in centimetres."""
    body_def = b2BodyDef(type=b2_staticBody)
    body = world.CreateBody(body_def)
    shape = b2ChainShape(vertices=[vec_to_m(x, y) for x, y in points_cm])
    fd = b2FixtureDef(
        shape=shape,
        friction=friction,
        restitution=restitution,
        categoryBits=category_bit(category),
        maskBits=mask_for(category),
    )
    body.CreateFixture(fd)
    return body


def make_static_polygon(world: b2World, points_cm, category: str = "StaticLevel",
                        friction: float = 0.5, restitution: float = 0.0):
    body = world.CreateBody(b2BodyDef(type=b2_staticBody))
    shape = b2PolygonShape(vertices=[vec_to_m(x, y) for x, y in points_cm])
    fd = b2FixtureDef(
        shape=shape,
        friction=friction,
        restitution=restitution,
        categoryBits=category_bit(category),
        maskBits=mask_for(category),
    )
    body.CreateFixture(fd)
    return body


def make_circle(world: b2World, radius_cm: float, x_cm: float, y_cm: float,
                density: float = 1.0, friction: float = 0.5, restitution: float = 0.5,
                category: str = "Dynamic", body_type=b2_dynamicBody, bullet: bool = False,
                gravity_scale: float = 1.0):
    body = world.CreateBody(b2BodyDef(
        type=body_type, position=vec_to_m(x_cm, y_cm), bullet=bullet,
        gravityScale=gravity_scale,
    ))
    fd = b2FixtureDef(
        shape=b2CircleShape(radius=radius_cm * CM),
        density=density,
        friction=friction,
        restitution=restitution,
        categoryBits=category_bit(category),
        maskBits=mask_for(category),
    )
    body.CreateFixture(fd)
    return body


def clip_speed(vx: float, vy: float, limit: float) -> tuple[float, float]:
    s = math.hypot(vx, vy)
    if s <= limit or s == 0.0:
        return vx, vy
    k = limit / s
    return vx * k, vy * k
