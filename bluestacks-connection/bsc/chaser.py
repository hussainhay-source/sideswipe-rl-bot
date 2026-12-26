"""First screen-space Chaser policy, reliability gate, and live-run metrics.

The policy uses only ``ScreenGameState`` screen pixels:
* steer left/right toward the ball,
* keep a short command hold to avoid A/D chatter,
* jump only when the ball is above and close, with a cooldown,
* boost only when the ball is far and roughly level, with a cooldown,
* move vertically only during a short window after a jump.

No physics model or metric calibration is used.  The live runner is in
``run_chaser.py``; this module never sends input by itself.
"""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable

from .types import (
    ControlIntent,
    EntityState,
    MeasurementStatus,
    ScreenGameState,
    VisionFrame,
    VisionObject,
)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * _clamp(fraction, 0.0, 1.0)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def _stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "min": None, "max": None}
    return {
        "n": len(values),
        "mean": round(statistics.mean(values), 3),
        "p50": round(_percentile(values, 0.50) or 0.0, 3),
        "p95": round(_percentile(values, 0.95) or 0.0, 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def _area(obj: VisionObject) -> float:
    x1, y1, x2, y2 = obj.bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _center(obj: VisionObject) -> tuple[float, float]:
    return obj.center_px


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = (
        max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        + max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        - inter
    )
    return inter / union if union > 0 else 0.0


@dataclass(frozen=True)
class ChaserConfig:
    """Conservative screen-space thresholds; all distances are pixels."""

    horizontal_deadzone_px: float = 12.0
    stop_deadzone_px: float = 6.0
    horizontal_full_px: float = 180.0
    reverse_hysteresis_px: float = 10.0
    command_hold_s: float = 0.09
    proximity_pulse_start_px: float = 150.0
    close_pulse_start_px: float = 70.0
    proximity_pulse_period_s: float = 0.20
    proximity_pulse_duty: float = 0.55
    close_pulse_duty: float = 0.35

    vertical_deadzone_px: float = 70.0
    vertical_full_px: float = 170.0
    max_vertical: float = 0.65

    jump_above_px: float = 200.0
    jump_horizontal_px: float = 140.0
    jump_pulse_s: float = 0.08
    jump_cooldown_s: float = 1.60
    air_window_s: float = 0.45

    boost_distance_px: float = 380.0
    boost_vertical_px: float = 120.0
    boost_stop_px: float = 180.0
    boost_pulse_s: float = 0.30
    boost_cooldown_s: float = 1.40

    max_predicted_frames: int = 15
    identity_jump_px: float = 240.0
    identity_jump_dt_s: float = 0.25
    min_entity_size_px: float = 6.0
    min_confidence: float = 0.20

    def __post_init__(self) -> None:
        if self.horizontal_deadzone_px < 0 or self.horizontal_full_px <= 0:
            raise ValueError("invalid horizontal thresholds")
        if not 0 <= self.stop_deadzone_px <= self.horizontal_deadzone_px:
            raise ValueError("stop_deadzone_px must be between 0 and horizontal_deadzone_px")
        if not 0 <= self.close_pulse_start_px <= self.proximity_pulse_start_px:
            raise ValueError("pulse thresholds are invalid")
        if self.proximity_pulse_period_s <= 0:
            raise ValueError("proximity_pulse_period_s must be positive")
        if not 0 < self.proximity_pulse_duty <= 1 or not 0 < self.close_pulse_duty <= 1:
            raise ValueError("pulse duty must be in (0, 1]")
        if self.vertical_deadzone_px < 0 or self.vertical_full_px <= 0:
            raise ValueError("invalid vertical thresholds")
        if not 0 < self.max_vertical <= 1:
            raise ValueError("max_vertical must be in (0, 1]")
        if self.jump_pulse_s <= 0 or self.jump_cooldown_s < self.jump_pulse_s:
            raise ValueError("invalid jump timing")
        if self.boost_pulse_s <= 0 or self.boost_cooldown_s < self.boost_pulse_s:
            raise ValueError("invalid boost timing")
        if self.max_predicted_frames < 0:
            raise ValueError("max_predicted_frames must be non-negative")


@dataclass
class ConsistencyResult:
    ok: bool
    reason: str = ""
    ball_reference_px: tuple[float, float] | None = None
    player_reference_px: tuple[float, float] | None = None
    ball_distance_px: float | None = None
    player_distance_px: float | None = None
    ball_detections: int = 0
    car_detections: int = 0


def check_vision_consistency(
    vision: VisionFrame,
    state: ScreenGameState,
    max_ball_distance_px: float = 120.0,
    max_player_distance_px: float = 90.0,
) -> ConsistencyResult:
    """Reject a measured state whose ball/player is far from live detections.

    A second ball false positive (boost orb) can be larger than the real ball,
    so "largest ball" is not a reliable reference.  Use the live detection
    nearest to the tracker's own center instead; the brain's identity-jump
    guard is responsible for catching a jump between two live balls.
    """

    balls = [obj for obj in vision.objects if obj.class_name == "ball"]
    cars = [obj for obj in vision.objects if obj.class_name == "car"]
    if not balls and not cars:
        return ConsistencyResult(
            ok=True,
            reason="no_live_detections",
            ball_detections=0,
            car_detections=0,
        )

    ball_reference = None
    if balls and state.ball.center_px is not None:
        nearest_ball = min(
            balls,
            key=lambda obj: _distance(state.ball.center_px, _center(obj)),
        )
        ball_reference = _center(nearest_ball)
    player_reference = None
    if cars and state.player.center_px is not None:
        nearest_car = min(
            cars,
            key=lambda obj: _distance(state.player.center_px, _center(obj)),
        )
        player_reference = _center(nearest_car)
    ball_distance = (
        _distance(state.ball.center_px, ball_reference)
        if state.ball.center_px is not None and ball_reference is not None
        else None
    )
    player_distance = (
        _distance(state.player.center_px, player_reference)
        if state.player.center_px is not None and player_reference is not None
        else None
    )

    ball_is_measured = state.ball.status is MeasurementStatus.MEASURED
    player_is_measured = state.player.status is MeasurementStatus.MEASURED
    if (
        ball_is_measured
        and ball_distance is not None
        and ball_distance > max_ball_distance_px
    ):
        return ConsistencyResult(
            ok=False,
            reason="ball_reference_mismatch",
            ball_reference_px=ball_reference,
            player_reference_px=player_reference,
            ball_distance_px=ball_distance,
            player_distance_px=player_distance,
            ball_detections=len(balls),
            car_detections=len(cars),
        )
    if (
        player_is_measured
        and player_distance is not None
        and player_distance > max_player_distance_px
    ):
        return ConsistencyResult(
            ok=False,
            reason="player_reference_mismatch",
            ball_reference_px=ball_reference,
            player_reference_px=player_reference,
            ball_distance_px=ball_distance,
            player_distance_px=player_distance,
            ball_detections=len(balls),
            car_detections=len(cars),
        )
    return ConsistencyResult(
        ok=True,
        reason="consistent",
        ball_reference_px=ball_reference,
        player_reference_px=player_reference,
        ball_distance_px=ball_distance,
        player_distance_px=player_distance,
        ball_detections=len(balls),
        car_detections=len(cars),
    )


def _entity_from_vision(obj: VisionObject, role: str) -> EntityState:
    return EntityState(
        role=role,  # type: ignore[arg-type]
        track_key=f"vision_{role}",
        track_id=-1,
        bbox=obj.bbox,
        center_px=obj.center_px,
        confidence=float(obj.confidence),
        status=MeasurementStatus.MEASURED,
        age_frames=0,
        present=True,
    )


def _needs_vision_repair(entity: EntityState, stale_predicted_after: int) -> bool:
    if not entity.present:
        return True
    if (
        entity.status is MeasurementStatus.PREDICTED
        and (entity.age_frames or 0) > stale_predicted_after
    ):
        return True
    return False


def repair_state_from_vision(
    state: ScreenGameState,
    vision: VisionFrame,
    min_ball_area_px: float = 2500.0,
    min_car_area_px: float = 500.0,
    stale_predicted_after: int = 8,
) -> tuple[ScreenGameState, bool, bool]:
    """Fill a missing tracker entity from one unambiguous live detection.

    The existing tracker remains the primary source.  This fallback exists
    because a fast Free Play car can drop out of the tracker for a few frames
    while YOLO still sees it.  The fallback is deliberately narrow:
    * only a missing ball/player is replaced;
    * the largest ball must pass a minimum-area check (the second small ball
      false positive is normally a boost orb);
    * the player fallback requires exactly one car detection.
    """

    updates: dict[str, EntityState] = {}
    ball_repaired = False
    player_repaired = False
    if _needs_vision_repair(state.ball, stale_predicted_after):
        balls = [obj for obj in vision.objects if obj.class_name == "ball"]
        if balls:
            largest = max(balls, key=_area)
            if _area(largest) >= min_ball_area_px:
                updates["ball"] = _entity_from_vision(largest, "ball")
                ball_repaired = True
    if _needs_vision_repair(state.player, stale_predicted_after):
        cars = [obj for obj in vision.objects if obj.class_name == "car"]
        if cars:
            largest_car = max(cars, key=_area)
            distinct_others = [
                obj
                for obj in cars
                if obj is not largest_car and _iou(largest_car.bbox, obj.bbox) <= 0.35
            ]
            if not distinct_others and _area(largest_car) >= min_car_area_px:
                updates["player"] = _entity_from_vision(largest_car, "player")
                player_repaired = True
    if not updates:
        return state, False, False
    repaired = replace(
        state,
        **updates,
        screen_control_ready=bool(
            updates.get("ball", state.ball).present
            and updates.get("player", state.player).present
        ),
        source=f"{state.source}+vision_fallback",
    )
    return repaired, ball_repaired, player_repaired


class ChaserBrain:
    """A deterministic, screen-space ball chaser with conservative pulses."""

    def __init__(self, config: ChaserConfig | None = None):
        self.config = config or ChaserConfig()
        self.boost_available: bool | None = None
        self.last_reason = "init"
        self.rejected_identity = 0
        self.jump_pulses = 0
        self.boost_pulses = 0
        self.reset()

    def reset(self) -> None:
        self._last_steer = 0
        self._last_steer_change_s = -1.0e9
        self._last_ball_center: tuple[float, float] | None = None
        self._last_ball_time_s: float | None = None
        self._last_player_center: tuple[float, float] | None = None
        self._last_player_time_s: float | None = None
        self._jump_until_s = -1.0e9
        self._jump_next_s = -1.0e9
        self._boost_until_s = -1.0e9
        self._boost_next_s = -1.0e9
        self._air_until_s = -1.0e9
        self._pulse_origin_s: float | None = None
        self.last_reason = "reset"

    def _entity_ok(self, entity: EntityState, role: str, width: int, height: int) -> bool:
        if not entity.present or entity.center_px is None or entity.bbox is None:
            return False
        if entity.confidence is not None and entity.confidence < self.config.min_confidence:
            return False
        if entity.status.value == "predicted" and (entity.age_frames or 0) > self.config.max_predicted_frames:
            return False
        x1, y1, x2, y2 = entity.bbox
        if (x2 - x1) < self.config.min_entity_size_px or (y2 - y1) < self.config.min_entity_size_px:
            return False
        cx, cy = entity.center_px
        if not (0.0 <= cx <= width and 0.0 <= cy <= height):
            return False
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if role == "ball" and area > 0.30 * width * height:
            return False
        if role == "player" and area > 0.20 * width * height:
            return False
        return True

    def _identity_jump(
        self,
        entity: EntityState,
        last_center: tuple[float, float] | None,
        last_time: float | None,
        now: float,
    ) -> bool:
        if last_center is None or last_time is None or entity.center_px is None:
            return False
        dt = now - last_time
        if dt <= 0 or dt > self.config.identity_jump_dt_s:
            return False
        return _distance(entity.center_px, last_center) > self.config.identity_jump_px

    def decide(self, state: ScreenGameState) -> ControlIntent:
        cfg = self.config
        now = float(state.timestamp_s)

        if not self._entity_ok(state.ball, "ball", state.frame_width, state.frame_height):
            self.last_reason = "ball_not_reliable"
            return ControlIntent(release_all=True, timestamp_s=now)
        if not self._entity_ok(state.player, "player", state.frame_width, state.frame_height):
            self.last_reason = "player_not_reliable"
            return ControlIntent(release_all=True, timestamp_s=now)

        ball = state.ball.center_px
        player = state.player.center_px
        assert ball is not None and player is not None

        if self._identity_jump(state.ball, self._last_ball_center, self._last_ball_time_s, now):
            self.rejected_identity += 1
            self.last_reason = "ball_identity_jump"
            self._last_ball_center = ball
            self._last_ball_time_s = now
            return ControlIntent(release_all=True, timestamp_s=now)
        if self._identity_jump(state.player, self._last_player_center, self._last_player_time_s, now):
            self.rejected_identity += 1
            self.last_reason = "player_identity_jump"
            self._last_player_center = player
            self._last_player_time_s = now
            return ControlIntent(release_all=True, timestamp_s=now)

        self._last_ball_center = ball
        self._last_ball_time_s = now
        self._last_player_center = player
        self._last_player_time_s = now

        dx = float(ball[0] - player[0])
        dy = float(ball[1] - player[1])
        if self._pulse_origin_s is None:
            self._pulse_origin_s = now

        # Horizontal steering with a start deadzone, a smaller stop deadzone,
        # and reversal hysteresis.
        target = 0
        if self._last_steer == 0:
            if dx > cfg.horizontal_deadzone_px:
                target = 1
            elif dx < -cfg.horizontal_deadzone_px:
                target = -1
        elif self._last_steer > 0:
            if dx < -cfg.reverse_hysteresis_px:
                target = -1
            elif dx <= cfg.stop_deadzone_px:
                target = 0
            else:
                target = 1
        else:
            if dx > cfg.reverse_hysteresis_px:
                target = 1
            elif dx >= -cfg.stop_deadzone_px:
                target = 0
            else:
                target = -1

        # Hold a direction change briefly, but always allow an immediate
        # release to neutral.
        if (
            target != self._last_steer
            and self._last_steer != 0
            and target != 0
            and now - self._last_steer_change_s < cfg.command_hold_s
        ):
            target = self._last_steer

        if target == 0:
            steer = 0.0
        else:
            magnitude = 0.35 + 0.65 * min(1.0, abs(dx) / cfg.horizontal_full_px)
            steer = target * _clamp(magnitude, 0.0, 1.0)
        if target != self._last_steer:
            self._last_steer_change_s = now
            self._last_steer = target

        # Near the ball, pulse the steering key instead of holding it.  The
        # keyboard mapping is binary, so this is the only speed governor
        # available without a different transport.
        steer_output = steer
        if target != 0 and abs(dx) < cfg.proximity_pulse_start_px:
            duty = (
                cfg.close_pulse_duty
                if abs(dx) < cfg.close_pulse_start_px
                else cfg.proximity_pulse_duty
            )
            elapsed = max(0.0, now - self._pulse_origin_s)
            phase = ((elapsed / cfg.proximity_pulse_period_s) + 1.0e-6) % 1.0
            if phase >= duty:
                steer_output = 0.0

        # Vertical control is only allowed in a short window after a jump.
        move_y = 0.0
        if now < self._air_until_s:
            if dy < -cfg.vertical_deadzone_px:
                move_y = _clamp(
                    (-dy - cfg.vertical_deadzone_px) / cfg.vertical_full_px,
                    0.0,
                    cfg.max_vertical,
                )
            elif dy > cfg.vertical_deadzone_px:
                move_y = -_clamp(
                    (dy - cfg.vertical_deadzone_px) / cfg.vertical_full_px,
                    0.0,
                    cfg.max_vertical,
                )

        # Jump: ball above, horizontally close, cooldown, short pulse.
        jump = False
        if now < self._jump_until_s:
            jump = True
        elif (
            now >= self._jump_next_s
            and dy < -cfg.jump_above_px
            and abs(dx) < cfg.jump_horizontal_px
        ):
            jump = True
            self._jump_until_s = now + cfg.jump_pulse_s
            self._jump_next_s = now + cfg.jump_cooldown_s
            self._air_until_s = now + cfg.air_window_s
            self.jump_pulses += 1
            self.last_reason = "jump"

        # Boost: ball far and roughly level, cooldown, short pulse.
        boost = False
        if now < self._boost_until_s:
            if abs(dx) < cfg.boost_stop_px:
                self._boost_until_s = now
            else:
                boost = True
        elif (
            now >= self._boost_next_s
            and self.boost_available is not False
            and abs(dx) > cfg.boost_distance_px
            and abs(dy) < cfg.boost_vertical_px
            and abs(steer) > 0.30
        ):
            boost = True
            self._boost_until_s = now + cfg.boost_pulse_s
            self._boost_next_s = now + cfg.boost_cooldown_s
            self.boost_pulses += 1
            self.last_reason = "boost"

        if self.last_reason not in {"jump", "boost"}:
            if abs(steer) > 0.05:
                self.last_reason = "steer"
            else:
                self.last_reason = "neutral"

        return ControlIntent(
            steer=float(steer_output),
            move_y=float(move_y),
            jump=bool(jump),
            boost=bool(boost),
            release_all=False,
            timestamp_s=now,
        )


def control_signature(intent: ControlIntent) -> tuple[float, float, bool, bool, bool]:
    """Compare commands without the per-frame timestamp."""

    return (
        round(float(intent.steer), 3),
        round(float(intent.move_y), 3),
        bool(intent.jump),
        bool(intent.boost),
        bool(intent.release_all),
    )


def desired_key_count(intent: ControlIntent) -> int:
    count = int(abs(intent.steer) > 0.05)
    count += int(abs(intent.move_y) > 0.05)
    count += int(bool(intent.jump))
    count += int(bool(intent.boost))
    return count


@dataclass
class ChaserMetrics:
    started_perf_s: float = field(default_factory=time.perf_counter)
    ended_perf_s: float | None = None
    capture_frames: int = 0
    vision_frames: int = 0
    decision_frames: int = 0
    control_applies: int = 0
    control_changes: int = 0
    release_count: int = 0
    safety_release_count: int = 0
    final_release_count: int = 0
    release_reasons: dict[str, int] = field(default_factory=dict)
    ball_missing_frames: int = 0
    player_missing_frames: int = 0
    ball_missing_but_detected_frames: int = 0
    player_missing_but_detected_frames: int = 0
    not_ready_frames: int = 0
    ball_loss_events: int = 0
    player_loss_events: int = 0
    not_ready_events: int = 0
    slow_frame_releases: int = 0
    focus_lost_events: int = 0
    focus_regain_events: int = 0
    consistency_rejections: int = 0
    consistency_reasons: dict[str, int] = field(default_factory=dict)
    state_repairs_ball: int = 0
    state_repairs_player: int = 0
    brain_identity_rejections: int = 0
    f10_stop: bool = False
    f10_stop_at_s: float | None = None
    aborted: bool = False
    abort_reason: str = ""
    jump_pulses: int = 0
    boost_pulses: int = 0
    steer_left_frames: int = 0
    steer_right_frames: int = 0
    neutral_frames: int = 0
    max_simultaneous_keys: int = 0
    first_player_center: tuple[float, float] | None = None
    last_player_center: tuple[float, float] | None = None
    first_ball_center: tuple[float, float] | None = None
    last_ball_center: tuple[float, float] | None = None
    player_x_min: float | None = None
    player_x_max: float | None = None
    player_y_min: float | None = None
    player_y_max: float | None = None
    ball_x_min: float | None = None
    ball_x_max: float | None = None
    ball_y_min: float | None = None
    ball_y_max: float | None = None
    relative_dx_min: float | None = None
    relative_dx_max: float | None = None
    relative_dy_min: float | None = None
    relative_dy_max: float | None = None
    position_samples: int = 0
    capture_ms: list[float] = field(default_factory=list)
    inference_ms: list[float] = field(default_factory=list)
    tracking_ms: list[float] = field(default_factory=list)
    state_ms: list[float] = field(default_factory=list)
    decision_ms: list[float] = field(default_factory=list)
    capture_to_decision_ms: list[float] = field(default_factory=list)
    loop_ms: list[float] = field(default_factory=list)
    dt_s: list[float] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        end = self.ended_perf_s if self.ended_perf_s is not None else time.perf_counter()
        return max(0.0, end - self.started_perf_s)

    @property
    def effective_fps(self) -> float:
        duration = self.duration_s
        return self.decision_frames / duration if duration > 0 else 0.0

    def note_consistency(self, reason: str) -> None:
        self.consistency_rejections += 1
        self.consistency_reasons[reason] = self.consistency_reasons.get(reason, 0) + 1

    def observe_positions(self, state: ScreenGameState) -> None:
        if not (state.player.present and state.ball.present):
            return
        px, py = state.player.center_px
        bx, by = state.ball.center_px
        if self.first_player_center is None:
            self.first_player_center = (px, py)
            self.first_ball_center = (bx, by)
        self.last_player_center = (px, py)
        self.last_ball_center = (bx, by)
        self.player_x_min = px if self.player_x_min is None else min(self.player_x_min, px)
        self.player_x_max = px if self.player_x_max is None else max(self.player_x_max, px)
        self.player_y_min = py if self.player_y_min is None else min(self.player_y_min, py)
        self.player_y_max = py if self.player_y_max is None else max(self.player_y_max, py)
        self.ball_x_min = bx if self.ball_x_min is None else min(self.ball_x_min, bx)
        self.ball_x_max = bx if self.ball_x_max is None else max(self.ball_x_max, bx)
        self.ball_y_min = by if self.ball_y_min is None else min(self.ball_y_min, by)
        self.ball_y_max = by if self.ball_y_max is None else max(self.ball_y_max, by)
        dx = bx - px
        dy = by - py
        self.relative_dx_min = dx if self.relative_dx_min is None else min(self.relative_dx_min, dx)
        self.relative_dx_max = dx if self.relative_dx_max is None else max(self.relative_dx_max, dx)
        self.relative_dy_min = dy if self.relative_dy_min is None else min(self.relative_dy_min, dy)
        self.relative_dy_max = dy if self.relative_dy_max is None else max(self.relative_dy_max, dy)
        self.position_samples += 1

    def to_dict(self, extra: dict | None = None) -> dict:
        payload = {
            "started_perf_s": self.started_perf_s,
            "ended_perf_s": self.ended_perf_s,
            "duration_s": round(self.duration_s, 3),
            "capture_frames": self.capture_frames,
            "vision_frames": self.vision_frames,
            "decision_frames": self.decision_frames,
            "control_applies": self.control_applies,
            "control_changes": self.control_changes,
            "release_count": self.release_count,
            "safety_release_count": self.safety_release_count,
            "final_release_count": self.final_release_count,
            "release_reasons": dict(sorted(self.release_reasons.items())),
            "ball_missing_frames": self.ball_missing_frames,
            "player_missing_frames": self.player_missing_frames,
            "ball_missing_but_detected_frames": self.ball_missing_but_detected_frames,
            "player_missing_but_detected_frames": self.player_missing_but_detected_frames,
            "not_ready_frames": self.not_ready_frames,
            "ball_loss_events": self.ball_loss_events,
            "player_loss_events": self.player_loss_events,
            "not_ready_events": self.not_ready_events,
            "slow_frame_releases": self.slow_frame_releases,
            "focus_lost_events": self.focus_lost_events,
            "focus_regain_events": self.focus_regain_events,
            "consistency_rejections": self.consistency_rejections,
            "consistency_reasons": dict(sorted(self.consistency_reasons.items())),
            "state_repairs_ball": self.state_repairs_ball,
            "state_repairs_player": self.state_repairs_player,
            "brain_identity_rejections": self.brain_identity_rejections,
            "f10_stop": self.f10_stop,
            "f10_stop_at_s": self.f10_stop_at_s,
            "aborted": self.aborted,
            "abort_reason": self.abort_reason,
            "jump_pulses": self.jump_pulses,
            "boost_pulses": self.boost_pulses,
            "steer_left_frames": self.steer_left_frames,
            "steer_right_frames": self.steer_right_frames,
            "neutral_frames": self.neutral_frames,
            "max_simultaneous_keys": self.max_simultaneous_keys,
            "positions": {
                "samples": self.position_samples,
                "first_player_center": self.first_player_center,
                "last_player_center": self.last_player_center,
                "first_ball_center": self.first_ball_center,
                "last_ball_center": self.last_ball_center,
                "player_x_min": self.player_x_min,
                "player_x_max": self.player_x_max,
                "player_y_min": self.player_y_min,
                "player_y_max": self.player_y_max,
                "ball_x_min": self.ball_x_min,
                "ball_x_max": self.ball_x_max,
                "ball_y_min": self.ball_y_min,
                "ball_y_max": self.ball_y_max,
                "relative_dx_min": self.relative_dx_min,
                "relative_dx_max": self.relative_dx_max,
                "relative_dy_min": self.relative_dy_min,
                "relative_dy_max": self.relative_dy_max,
            },
            "effective_fps": round(self.effective_fps, 3),
            "capture_ms": _stats(self.capture_ms),
            "inference_ms": _stats(self.inference_ms),
            "tracking_ms": _stats(self.tracking_ms),
            "state_ms": _stats(self.state_ms),
            "decision_ms": _stats(self.decision_ms),
            "capture_to_decision_ms": _stats(self.capture_to_decision_ms),
            "loop_ms": _stats(self.loop_ms),
            "dt_s": _stats(self.dt_s),
        }
        if extra:
            payload.update(extra)
        return payload


def write_metrics(path: Path, metrics: ChaserMetrics, extra: dict | None = None) -> None:
    """Write numeric metrics as JSON.  No images, frames, or video are written."""

    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metrics.to_dict(extra), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def iter_entity_centers(entities: Iterable[EntityState]) -> Iterable[tuple[float, float]]:
    for entity in entities:
        if entity.center_px is not None:
            yield entity.center_px
