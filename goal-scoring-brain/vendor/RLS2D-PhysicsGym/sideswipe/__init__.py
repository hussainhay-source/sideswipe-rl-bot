"""Sideswipe training environment.

Physics constants are extracted from Rocket League Sideswipe 1.12.5 (build 504379).
See ``physics.json`` and ``docs/PHYSICS.md`` for provenance of every value.

Two arena layouts are supported and fully simulated:
``SideswipeEnv(arena="longfield")`` (default) and ``SideswipeEnv(arena="basic")``.
"""

from .arena_spec import ArenaSpec
from .baseline import ScriptedBot
from .data import ARENAS, CFG, DEFAULT_ARENA, arena_spec
from .env import SideswipeEnv

__all__ = [
    "ARENAS",
    "ArenaSpec",
    "CFG",
    "DEFAULT_ARENA",
    "ScriptedBot",
    "SideswipeEnv",
    "arena_spec",
]
__version__ = "0.2.0"
