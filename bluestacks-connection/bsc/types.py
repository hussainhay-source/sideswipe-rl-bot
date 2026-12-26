"""Shared contracts for the BlueStacks live connection.

The contracts deliberately separate capture, vision, tracking, game state,
brain, and controller.  Positions are screen pixels; no metric calibration or
physics claim is made.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import numpy as np


BBox = tuple[float, float, float, float]


class MeasurementStatus(str, Enum):
    MEASURED = "measured"
    PREDICTED = "predicted"
    MISSING = "missing"


@dataclass(frozen=True)
class FramePacket:
    """One RAM-only captured frame plus the PC monotonic arrival timestamp."""

    frame_index: int
    timestamp_s: float
    frame_bgr: np.ndarray
    source: str
    width: int
    height: int
    device_timestamp_s: float | None = None


@dataclass(frozen=True)
class VisionObject:
    class_id: int
    class_name: str
    confidence: float
    bbox: BBox

    @property
    def center_px(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


@dataclass(frozen=True)
class VisionFrame:
    frame_index: int
    timestamp_s: float
    frame_width: int
    frame_height: int
    objects: tuple[VisionObject, ...]
    inference_ms: float
    model_path: str

    def by_class(self, class_name: str) -> tuple[VisionObject, ...]:
        return tuple(obj for obj in self.objects if obj.class_name == class_name)


@dataclass(frozen=True)
class TrackSnapshot:
    track_id: int
    namespace: Literal["ball", "car"]
    bbox: BBox
    confidence: float
    status: MeasurementStatus
    age_frames: int
    hits: int
    role: str | None = None

    @property
    def track_key(self) -> str:
        return f"{self.namespace}:{self.track_id}"

    @property
    def center_px(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def present(self) -> bool:
        return self.status is not MeasurementStatus.MISSING


@dataclass(frozen=True)
class TrackingFrame:
    frame_index: int
    timestamp_s: float
    frame_width: int
    frame_height: int
    ball: TrackSnapshot | None
    player: TrackSnapshot | None
    opponent: TrackSnapshot | None
    all_ball_ids: tuple[int, ...]
    all_car_ids: tuple[int, ...]
    player_opponent_same: bool
    tracking_ms: float
    detection_count: int


@dataclass(frozen=True)
class EntityState:
    role: Literal["ball", "player", "opponent"]
    track_key: str | None
    track_id: int | None
    bbox: BBox | None
    center_px: tuple[float, float] | None
    confidence: float | None
    status: MeasurementStatus
    age_frames: int | None
    present: bool


@dataclass(frozen=True)
class ScreenGameState:
    """Causal screen-space state for a future brain.

    ``coordinate_space`` is always ``screen_px`` for this phase.  There is no
    arena transform and no physics validity claim.
    """

    timestamp_s: float
    frame_index: int
    dt_s: float | None
    frame_width: int
    frame_height: int
    ball: EntityState
    player: EntityState
    opponent: EntityState
    player_opponent_same: bool
    screen_control_ready: bool
    source: str
    coordinate_space: Literal["screen_px"] = "screen_px"
    arena: str | None = None
    calibration_status: str = "not_applicable_screen_control"
    valid_for_physics: bool = False

    def to_dict(self) -> dict:
        def entity(value: EntityState) -> dict:
            return {
                "role": value.role,
                "track_key": value.track_key,
                "track_id": value.track_id,
                "bbox": value.bbox,
                "center_px": value.center_px,
                "confidence": value.confidence,
                "status": value.status.value,
                "age_frames": value.age_frames,
                "present": value.present,
            }

        return {
            "timestamp_s": self.timestamp_s,
            "frame_index": self.frame_index,
            "dt_s": self.dt_s,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "ball": entity(self.ball),
            "player": entity(self.player),
            "opponent": entity(self.opponent),
            "player_opponent_same": self.player_opponent_same,
            "screen_control_ready": self.screen_control_ready,
            "source": self.source,
            "coordinate_space": self.coordinate_space,
            "arena": self.arena,
            "calibration_status": self.calibration_status,
            "valid_for_physics": self.valid_for_physics,
        }


@dataclass(frozen=True)
class ControlIntent:
    """Controller-independent command from a future brain.

    ``steer`` is -1.0 (left) .. 1.0 (right) and ``move_y`` is -1.0
    (backward/down) .. 1.0 (forward/up).  Jump/boost are held buttons.
    ``release_all`` is an emergency release of every held control.
    """

    steer: float = 0.0
    move_y: float = 0.0
    jump: bool = False
    boost: bool = False
    release_all: bool = False
    timestamp_s: float | None = None

    def __post_init__(self) -> None:
        if not -1.0 <= float(self.steer) <= 1.0:
            raise ValueError("steer must be in [-1, 1]")
        if not -1.0 <= float(self.move_y) <= 1.0:
            raise ValueError("move_y must be in [-1, 1]")
