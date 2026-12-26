"""Loads the extracted physics constants.

Every value in ``physics.json`` was read from the cooked game packages of
Rocket League Sideswipe 1.12.5 unless the entry carries ``"calibrated": true``
or the ``meta.notes`` say otherwise.
"""

from __future__ import annotations

import json
import os
from typing import Any

from .arena_spec import ArenaSpec

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_PATH = os.path.join(_ROOT, "physics.json")

with open(_PATH, "r", encoding="utf-8") as _f:
    CFG: dict[str, Any] = json.load(_f)


def get(path: str, default: Any = None) -> Any:
    """Fetch a nested value with a dotted path, e.g. ``get("ball.radius_cm")``."""
    node: Any = CFG
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


# --- convenience shortcuts -------------------------------------------------
CM_PER_M = 100.0
DT = float(CFG["engine"]["fixed_timestep"])
GRAVITY = float(CFG["engine"]["gravity_cm_s2"])

BALL_RADIUS = float(CFG["ball"]["radius_cm"])
BALL_SOFT_CAP = float(CFG["ball"]["soft_velocity_cap_cm_s"])
BALL_HARD_CAP = float(CFG["ball"]["hard_velocity_cap_cm_s"])

CAR_MAX_SPEED = float(CFG["vehicle"]["drive"]["max_drive_speed_cm_s"])
CAR_HARD_CAP = float(CFG["vehicle"]["drive"]["hard_velocity_cap_cm_s"])

# --- arena profiles --------------------------------------------------------
# Two complete collision layouts ship with the game.  Every system (env, car
# clamp, ball collisions, goal zones, aiming, rendering, tests) must read the
# *selected* spec -- never a module-level default -- or the systems drift apart.
_ARENA_CFG = CFG["arena"]
DEFAULT_ARENA = str(_ARENA_CFG.get("default", "longfield")).strip().lower()

_ARENA_ALIASES = {
    "long": "longfield",
    "long_field": "longfield",
    "lf": "longfield",
    "longfield": "longfield",
    "basic": "basic",
    "bsc": "basic",
}

ARENAS: dict[str, ArenaSpec] = {
    key: ArenaSpec.from_dict(key, value)
    for key, value in _ARENA_CFG["profiles"].items()
}


def arena_spec(name: str | ArenaSpec | None = None) -> ArenaSpec:
    """Resolve an arena name (``"basic"`` / ``"longfield"``) to its spec."""
    if isinstance(name, ArenaSpec):
        return name
    key = str(name if name is not None else DEFAULT_ARENA).strip().lower()
    key = _ARENA_ALIASES.get(key, key)
    try:
        return ARENAS[key]
    except KeyError:
        raise KeyError(
            f"unknown arena {name!r}; available: {sorted(ARENAS)}"
        ) from None
