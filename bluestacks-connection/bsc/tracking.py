"""Read-only adapter around the project's existing tracker_core.py.

The original Kalman filter, Hungarian assignment, and identity hysteresis are
preserved.  This adapter only maps YOLO output to the tracker's Detection type
and exposes a measured/predicted view for the live state.
"""

from __future__ import annotations

import importlib.util
import sys
import time
from collections.abc import Iterable
from pathlib import Path

from .config import TRACKER_CORE
from .types import MeasurementStatus, TrackSnapshot, TrackingFrame, VisionFrame


CLASS_BALL = 0
CLASS_BOOST = 1
CLASS_CAR = 4
CLASS_FULL_TANK = 5
CLASS_NAMETAG = 10


def _bbox_area(bbox: tuple[float, float, float, float]) -> float:
    return max(0.0, float(bbox[2]) - float(bbox[0])) * max(
        0.0, float(bbox[3]) - float(bbox[1])
    )


def _bbox_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = _bbox_area(a) + _bbox_area(b) - inter
    return inter / union if union > 0 else 0.0


def count_car_clusters(objects: Iterable[object], iou_threshold: float = 0.35) -> int:
    """Count distinct car boxes, merging duplicate/overlapping detections."""

    boxes = [
        obj.bbox
        for obj in objects  # type: ignore[attr-defined]
        if getattr(obj, "class_name", "") == "car"
    ]
    representatives: list[tuple[float, float, float, float]] = []
    for box in sorted(boxes, key=_bbox_area, reverse=True):
        if not any(_bbox_iou(box, rep) > iou_threshold for rep in representatives):
            representatives.append(box)
    return len(representatives)




# Values copied from the existing offline tracker runner; the live adapter does
# not rewrite the tracker's association logic.
BALL_CONFIG = dict(
    gate_base=0.06,
    gate_cap=0.15,
    max_age=30,
    min_hits=2,
    size_ratio_max=3.0,
    chi2_gate=500.0,
    gate_growth_per_miss=0.015,
)
CAR_CONFIG = dict(
    gate_base=0.06,
    gate_cap=0.15,
    max_age=60,
    min_hits=2,
    size_ratio_max=2.5,
    chi2_gate=500.0,
    gate_growth_per_miss=0.015,
)
SWITCH_STREAK = 3
SWITCH_HOLD = 2

# Primary-ball selection (GSB fix, 2026-12-06; docs/handoff/GSB-BALL-SELECTION-FIX.md).
# When the constant-velocity prediction of the primary ball track drifts out of
# its association gate, the tracker starts a NEW track for the real ball while the
# old one coasts for up to max_age frames.  The primary may hand over to a
# measured track only if ALL hold:
#   * the primary is not measured this frame (a measured primary is never replaced);
#   * exactly one OTHER ball track is measured this frame and it is confirmed
#     (hits >= min_hits): a one-frame false ball, or two competing candidates,
#     never cause a switch;
#   * the jump from the primary's LAST MEASURED position is physically possible
#     in the elapsed time: at most (ball hard cap 2800 cm/s + car hard cap
#     2300 cm/s, because the camera follows the car) / 286 cm (the S.C. Field
#     drawn ball diameter) = 17.8 ball diameters per second, plus one diameter
#     for detection noise (physics.json; GSB-SCFIELD-GEOMETRY-ORIGIN-SCALE.md);
#   * a frame timestamp exists (no time -> no switch).
BALL_MAX_SCREEN_SPEED_DIAM_PER_S = (2800.0 + 2300.0) / 286.0
SWITCH_JUMP_MARGIN_DIAM = 1.0
#   * hysteresis: the primary must have missed at least this many consecutive
#     frames (a single missed frame of a duplicate track is not a hand-over);
#   * no hand-back: a track that was replaced never becomes the primary again by
#     a hand-over (duplicate tracks of one ball would otherwise ping-pong); it
#     stays available to the original fallback when the new primary dies.
#     3 missed frames: chosen on the S.C. Field replay (best controllable share,
#     lowest position error, 2 hand-backs avoided -> 2 reversions in 155 s)
HANDOVER_MIN_PRIMARY_MISSES = 3


class TrackerError(RuntimeError):
    pass


def _load_core(path: Path):
    if not path.is_file():
        raise TrackerError(f"tracker_core.py not found: {path}")
    module_name = "_bsc_existing_tracker_core"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise TrackerError(f"cannot load tracker_core.py: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _snapshot(core, track, namespace: str, role: str | None = None) -> TrackSnapshot:
    status = MeasurementStatus.MEASURED if bool(track.updated) else MeasurementStatus.PREDICTED
    return TrackSnapshot(
        track_id=int(track.id),
        namespace=namespace,
        bbox=tuple(float(value) for value in track.bbox()),
        confidence=float(track.last_conf),
        status=status,
        age_frames=int(track.time_since_update),
        hits=int(track.hits),
        role=role,
    )


class ExistingTrackerAdapter:
    """Use the existing tracker on live YOLO detections, without modification."""

    def __init__(
        self,
        width: int,
        height: int,
        tracker_core_path: Path = TRACKER_CORE,
    ):
        if width <= 0 or height <= 0:
            raise TrackerError("width and height must be positive")
        self.core = _load_core(tracker_core_path)
        self.width = int(width)
        self.height = int(height)
        self._new_trackers()
        self._next_frame = 1

    def _new_trackers(self) -> None:
        self.ball_tracker = self.core.MultiObjectTracker(
            CLASS_BALL, self.core.TrackerConfig(**BALL_CONFIG), self.width
        )
        self.car_tracker = self.core.MultiObjectTracker(
            CLASS_CAR, self.core.TrackerConfig(**CAR_CONFIG), self.width
        )
        self.identity = self.core.IdentityManager(
            switch_streak=SWITCH_STREAK, switch_hold=SWITCH_HOLD
        )
        self._primary_ball_id: int | None = None
        # last measured (timestamp, centre) of every live ball track
        self._ball_last_measured: dict[int, tuple[float, tuple[float, float]]] = {}
        # numbers only (diagnostics): hand-overs and refused hand-overs by reason
        self.ball_handovers = 0
        self.ball_handover_refusals: dict[str, int] = {}
        self._replaced_ball_ids: set[int] = set()

    def _reset_for_frame_size(self, width: int, height: int) -> None:
        """Reset rather than silently mixing gate widths across orientation/size."""

        self.width = int(width)
        self.height = int(height)
        self._new_trackers()

    def update(self, vision: VisionFrame) -> TrackingFrame:
        if (vision.frame_width, vision.frame_height) != (self.width, self.height):
            self._reset_for_frame_size(vision.frame_width, vision.frame_height)
        started = time.perf_counter()
        core_detections = [
            self.core.Detection(
                cls=int(obj.class_id),
                conf=float(obj.confidence),
                bbox=tuple(float(value) for value in obj.bbox),
            )
            for obj in vision.objects
        ]
        ball_detections = [detection for detection in core_detections if detection.cls == CLASS_BALL]
        car_detections = [detection for detection in core_detections if detection.cls == CLASS_CAR]

        frame = self._next_frame
        self._next_frame += 1
        self.ball_tracker.step(ball_detections, frame)
        self.car_tracker.step(car_detections, frame)

        evidence = self.core.build_identity_evidence(
            self.car_tracker.active_tracks,
            core_detections,
            self.width,
            self.height,
        )
        self.identity.update(self.car_tracker.active_tracks, evidence, frame)
        snapshot = self.identity.snapshot(self.car_tracker.active_tracks)

        self._note_ball_measurements(vision.timestamp_s)
        ball = self._choose_ball(vision.timestamp_s)
        player = self._from_snapshot(snapshot.get("player"), "player")
        opponent = self._from_snapshot(snapshot.get("opponent"), "opponent")
        player_opponent_same = bool(snapshot.get("player_opponent_same", False))
        if player_opponent_same:
            opponent = None

        return TrackingFrame(
            frame_index=vision.frame_index,
            timestamp_s=vision.timestamp_s,
            frame_width=vision.frame_width,
            frame_height=vision.frame_height,
            ball=ball,
            player=player,
            opponent=opponent,
            all_ball_ids=tuple(int(track.id) for track in self.ball_tracker.active_tracks if track.active()),
            all_car_ids=tuple(int(track.id) for track in self.car_tracker.active_tracks if track.active()),
            player_opponent_same=player_opponent_same,
            tracking_ms=(time.perf_counter() - started) * 1000.0,
            detection_count=len(vision.objects),
        )

    def _note_ball_measurements(self, timestamp_s: float | None) -> None:
        live = {int(track.id) for track in self.ball_tracker.active_tracks if track.active()}
        for key in [k for k in self._ball_last_measured if k not in live]:
            del self._ball_last_measured[key]
        self._replaced_ball_ids &= live
        if timestamp_s is None:
            return
        for track in self.ball_tracker.active_tracks:
            if track.active() and track.updated:
                cx, cy = self.core.center_of(track.bbox())
                self._ball_last_measured[int(track.id)] = (float(timestamp_s), (float(cx), float(cy)))

    def _refuse(self, reason: str) -> None:
        self.ball_handover_refusals[reason] = self.ball_handover_refusals.get(reason, 0) + 1

    def _measured_handover(self, primary, active: list, timestamp_s: float | None):
        """The single confirmed, measured ball track the coasting primary may hand
        over to, or None (see the selection rules above)."""
        if primary.updated or int(primary.time_since_update) < HANDOVER_MIN_PRIMARY_MISSES:
            return None
        measured = [t for t in active if t.updated and int(t.id) != int(primary.id)
                    and int(t.id) not in self._replaced_ball_ids]
        if not measured:
            return None
        confirmed = [t for t in measured if t.confirmed]
        if not confirmed:
            self._refuse("candidate_unconfirmed")
            return None
        if len(confirmed) > 1:
            self._refuse("ambiguous_candidates")
            return None
        candidate = confirmed[0]
        last = self._ball_last_measured.get(int(primary.id))
        if timestamp_s is None or last is None:
            self._refuse("no_timing")
            return None
        dt = float(timestamp_s) - last[0]
        if not dt > 0.0:
            self._refuse("no_timing")
            return None
        x1, y1, x2, y2 = candidate.bbox()
        diameter = max(1.0, 0.5 * ((x2 - x1) + (y2 - y1)))
        cx, cy = self.core.center_of(candidate.bbox())
        jump = ((cx - last[1][0]) ** 2 + (cy - last[1][1]) ** 2) ** 0.5 / diameter
        if jump > BALL_MAX_SCREEN_SPEED_DIAM_PER_S * dt + SWITCH_JUMP_MARGIN_DIAM:
            self._refuse("implausible_jump")
            return None
        return candidate

    def _choose_ball(self, timestamp_s: float | None = None) -> TrackSnapshot | None:
        active = [track for track in self.ball_tracker.active_tracks if track.active()]
        if not active:
            self._primary_ball_id = None
            return None
        by_id = {int(track.id): track for track in active}
        track = by_id.get(self._primary_ball_id) if self._primary_ball_id is not None else None
        if track is not None:
            handover = self._measured_handover(track, active, timestamp_s)
            if handover is not None:
                self._replaced_ball_ids.add(int(track.id))
                track = handover
                self._primary_ball_id = int(track.id)
                self.ball_handovers += 1
        if track is None:
            confirmed = [track for track in active if track.confirmed] or active
            track = max(
                confirmed,
                key=lambda item: (
                    int(item.hits),
                    float(item.last_conf),
                    -int(item.time_since_update),
                    -int(item.id),
                ),
            )
            self._primary_ball_id = int(track.id)
        return _snapshot(self.core, track, "ball")

    def _from_snapshot(self, item: dict | None, role: str) -> TrackSnapshot | None:
        if not item or item.get("track_id") is None or item.get("bbox") is None:
            return None
        track = next(
            (track for track in self.car_tracker.active_tracks if int(track.id) == int(item["track_id"])),
            None,
        )
        if track is None:
            return None
        return _snapshot(self.core, track, "car", role=role)
