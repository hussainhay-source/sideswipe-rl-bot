"""Build the causal screen-space GameState consumed by a future brain."""

from __future__ import annotations

from .types import (
    EntityState,
    MeasurementStatus,
    ScreenGameState,
    TrackSnapshot,
    TrackingFrame,
)


def _missing(role: str) -> EntityState:
    return EntityState(
        role=role,  # type: ignore[arg-type]
        track_key=None,
        track_id=None,
        bbox=None,
        center_px=None,
        confidence=None,
        status=MeasurementStatus.MISSING,
        age_frames=None,
        present=False,
    )


def _entity(role: str, track: TrackSnapshot | None) -> EntityState:
    if track is None:
        return _missing(role)
    return EntityState(
        role=role,  # type: ignore[arg-type]
        track_key=track.track_key,
        track_id=track.track_id,
        bbox=track.bbox,
        center_px=track.center_px,
        confidence=track.confidence,
        status=track.status,
        age_frames=track.age_frames,
        present=track.present,
    )


class GameStateBuilder:
    """Convert one TrackingFrame into one causal ScreenGameState.

    Only already-arrived frames are used.  The previous timestamp is kept to
    compute the actual inter-frame dt; no future frame or interpolation is used.
    """

    def __init__(self, source: str = "unknown"):
        self.source = source
        self._last_timestamp_s: float | None = None

    def build(self, tracking: TrackingFrame) -> ScreenGameState:
        dt_s = None
        if self._last_timestamp_s is not None:
            delta = float(tracking.timestamp_s) - self._last_timestamp_s
            if delta > 0:
                dt_s = delta
        self._last_timestamp_s = float(tracking.timestamp_s)

        ball = _entity("ball", tracking.ball)
        player = _entity("player", tracking.player)
        opponent = _entity("opponent", tracking.opponent)
        ready = bool(ball.present and player.present)
        return ScreenGameState(
            timestamp_s=float(tracking.timestamp_s),
            frame_index=int(tracking.frame_index),
            dt_s=dt_s,
            frame_width=int(tracking.frame_width),
            frame_height=int(tracking.frame_height),
            ball=ball,
            player=player,
            opponent=opponent,
            player_opponent_same=bool(tracking.player_opponent_same),
            screen_control_ready=ready,
            source=self.source,
            coordinate_space="screen_px",
            arena=None,
            calibration_status="not_applicable_screen_control",
            valid_for_physics=False,
        )
