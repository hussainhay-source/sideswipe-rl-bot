"""Export a pybox2d world (as the env builds it) into a gsbsim.Sim.

The bodies are re-created in the Python world's creation order, the fixtures
in each body's creation order, with the same shapes, materials and filters,
so the two solvers see the same world (milestone A,
docs/handoff/GSB-PHASE3-PLAN.md).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import gsbsim  # noqa: E402

import Box2D  # noqa: E402


def _pts(vs) -> list[tuple[float, float]]:
    return [(float(v[0]), float(v[1])) for v in vs]


def export_world(env: Any) -> tuple[Any, dict[str, int]]:
    """A gsbsim.Sim with the env's world; returns (sim, {name: body index})."""
    from sideswipe.data import CFG
    from sideswipe.world import category_bit

    w = env.world
    g = w.gravity
    sim = gsbsim.Sim(float(g.x), float(g.y), True)
    sim.flags(bool(w.continuousPhysics), bool(w.warmStarting), bool(w.subStepping), bool(w.autoClearForces))
    static = category_bit("StaticLevel") | category_bit("StaticLevel_CarOnly")
    sim.materials(category_bit("Ball"), static, category_bit("Car"),
                  float(CFG["ball"]["static_level_restitution_override"]),
                  float(CFG["ball"]["vehicle_friction_override"]))
    names: dict[str, int] = {}
    for b in list(w.bodies):          # pybox2d lists them in creation order
        v = b.linearVelocity
        i = sim.add_body(int(b.type), float(b.position.x), float(b.position.y), float(b.angle),
                         float(v.x), float(v.y), float(b.angularVelocity), bool(b.bullet),
                         float(b.gravityScale), bool(b.fixedRotation), float(b.linearDamping),
                         float(b.angularDamping), bool(b.awake), bool(b.sleepingAllowed))
        for f in list(b.fixtures):
            s = f.shape
            fd = f.filterData
            common = (float(f.friction), float(f.restitution), float(f.density), bool(f.sensor),
                      int(fd.categoryBits), int(fd.maskBits), int(fd.groupIndex))
            if isinstance(s, Box2D.b2CircleShape):
                sim.add_fixture(i, "circle", (float(s.radius), float(s.pos[0]), float(s.pos[1])), *common)
            elif isinstance(s, Box2D.b2PolygonShape):
                sim.add_fixture(i, "polygon", (_pts(s.vertices), float(s.radius)), *common)
            elif isinstance(s, Box2D.b2ChainShape):
                prev = _pts([s.m_prevVertex])[0] if s.m_hasPrevVertex else None
                nxt = _pts([s.m_nextVertex])[0] if s.m_hasNextVertex else None
                sim.add_fixture(i, "chain", (_pts(s.vertices), prev, nxt), *common)
            else:
                raise ValueError(f"unsupported shape {type(s).__name__}")
        ud = b.userData
        if ud is not None:
            names[str(ud)] = i
        names.setdefault(f"body{i}", i)
    if "ball" in names:
        sim.set_ball(names["ball"])
    lst = getattr(env, "listener", None)
    sim.ball_static_override(getattr(lst, "ball_static_restitution", None))
    return sim, names
