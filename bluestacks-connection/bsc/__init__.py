"""BlueStacks live-connection interfaces for Sideswipe.

Capture, vision, tracking, game state, brain, and controller are independent.
The package never starts the game and never sends input unless a live controller
is explicitly enabled after approval.
"""

from .types import (
    BBox,
    ControlIntent,
    EntityState,
    FramePacket,
    MeasurementStatus,
    ScreenGameState,
    TrackSnapshot,
    TrackingFrame,
    VisionFrame,
    VisionObject,
)

__all__ = [
    "BBox",
    "ControlIntent",
    "EntityState",
    "FramePacket",
    "MeasurementStatus",
    "ScreenGameState",
    "TrackSnapshot",
    "TrackingFrame",
    "VisionFrame",
    "VisionObject",
]
