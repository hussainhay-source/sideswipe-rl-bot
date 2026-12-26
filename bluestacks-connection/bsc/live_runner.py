"""Live Chaser loop: capture -> YOLO -> tracker -> state -> brain -> controller.

Safety properties:
* BlueStacks must be the foreground window before any key is sent.
* F10 is polled globally and releases every key.
* Lost ball/player, slow frames, identity jumps, and reference mismatches
  release all keys and require a fresh ready streak before resuming.
* No frame, image, or video is written; only numeric JSON metrics.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .chaser import (
    ChaserBrain,
    ChaserMetrics,
    check_vision_consistency,
    control_signature,
    desired_key_count,
    repair_state_from_vision,
)
from .capture import FrameSource
from .controller import Controller
from .state import GameStateBuilder
from .tracking import ExistingTrackerAdapter, count_car_clusters
from .types import ControlIntent, ScreenGameState
from .vision import YoloDetector
from .winfocus import emergency_release, f10_pressed, force_foreground, is_foreground


@dataclass(frozen=True)
class LiveRunConfig:
    duration_s: float = 60.0
    warmup_frames: int = 6
    required_ready_streak: int = 5
    max_dt_s: float = 0.15
    focus_retry_s: float = 8.0
    free_play_only: bool = True
    max_frames: int = 0
    reset_free_play: bool = True
    reset_wait_s: float = 0.8

    def __post_init__(self) -> None:
        if self.duration_s <= 0 and self.max_frames <= 0:
            raise ValueError("duration_s or max_frames must be positive")
        if self.warmup_frames < 1:
            raise ValueError("warmup_frames must be positive")
        if self.required_ready_streak < 1:
            raise ValueError("required_ready_streak must be positive")
        if self.reset_wait_s < 0:
            raise ValueError("reset_wait_s must be non-negative")


class LiveChaserRunner:
    def __init__(
        self,
        source: FrameSource,
        detector: YoloDetector,
        tracker: ExistingTrackerAdapter,
        state_builder: GameStateBuilder,
        brain: ChaserBrain,
        controller: Controller,
        config: LiveRunConfig | None = None,
    ):
        self.source = source
        self.detector = detector
        self.tracker = tracker
        self.state_builder = state_builder
        self.brain = brain
        self.controller = controller
        self.config = config or LiveRunConfig()
        self.metrics = ChaserMetrics()
        self._hwnd: int | None = None
        self._extra: dict = {}
        self._control_enabled = False
        self._last_signature: tuple | None = None
        self._ready_streak = 0
        self._warmup_f10_at: float | None = None

    def _release(self, reason: str, safety: bool = True) -> None:
        try:
            emergency_release(self.controller, self._hwnd)
        except Exception as exc:  # noqa: BLE001
            self.metrics.abort_reason = f"release_error:{reason}:{type(exc).__name__}:{exc}"
        self.metrics.release_count += 1
        self.metrics.release_reasons[reason] = self.metrics.release_reasons.get(reason, 0) + 1
        if safety:
            self.metrics.safety_release_count += 1
        self._control_enabled = False
        self._last_signature = None
        self._ready_streak = 0

    def _read_state(self):
        loop_started = time.perf_counter()
        packet = self.source.read()
        capture_done = time.perf_counter()
        if packet is None:
            return None
        vision = self.detector.infer(packet)
        tracking = self.tracker.update(vision)
        state_started = time.perf_counter()
        state = self.state_builder.build(tracking)
        state_done = time.perf_counter()
        return packet, vision, tracking, state, loop_started, capture_done, state_started, state_done

    def _warmup(self) -> bool:
        car_counts: list[int] = []
        ball_counts: list[int] = []
        nametag_counts: list[int] = []
        for index in range(self.config.warmup_frames):
            if f10_pressed():
                self.metrics.f10_stop = True
                self._warmup_f10_at = time.perf_counter()
                return False
            sample = self._read_state()
            if sample is None:
                self.metrics.abort_reason = "capture_none_during_warmup"
                return False
            _, vision, _, _, _, _, _, _ = sample
            car_counts.append(count_car_clusters(vision.objects))
            ball_counts.append(sum(1 for obj in vision.objects if obj.class_name == "ball"))
            nametag_counts.append(sum(1 for obj in vision.objects if obj.class_name == "nametag"))
            time.sleep(0.02)
        self._extra["warmup_car_counts"] = car_counts
        self._extra["warmup_ball_counts"] = ball_counts
        self._extra["warmup_nametag_counts"] = nametag_counts
        if self.config.free_play_only:
            if max(car_counts, default=0) > 1:
                self.metrics.abort_reason = "more_than_one_car_warmup_refusing_free_play_check"
                return False
            if max(car_counts, default=0) == 0:
                self.metrics.abort_reason = "no_car_warmup"
                return False
            if max(ball_counts, default=0) == 0:
                self.metrics.abort_reason = "no_ball_warmup"
                return False
            if max(nametag_counts, default=0) > 0:
                self.metrics.abort_reason = "nametag_warmup_refusing_free_play_check"
                return False
        return True

    def run(self) -> ChaserMetrics:
        run_started = time.perf_counter()
        self.source.open()
        self._hwnd = int(self.source.viewport.window.hwnd)
        self.metrics = ChaserMetrics()
        self._extra = {
            "source": self.source.name,
            "window_hwnd": self._hwnd,
            "window_rect": tuple(self.source.viewport.window.rect),
            "viewport_global_rect": tuple(self.source.viewport.global_rect),
            "viewport_crop_rect": tuple(self.source.viewport.crop_rect),
            "model_path": str(self.detector.model_path),
            "tracker_core_path": str(self.tracker.core.__file__ if hasattr(self.tracker.core, "__file__") else ""),
            "live_input": bool(getattr(self.controller.capabilities, "live_input_enabled", False)),
            "media_files_written": False,
            "free_play_only": self.config.free_play_only,
            "duration_limit_s": self.config.duration_s,
            "max_dt_s": self.config.max_dt_s,
            "required_ready_streak": self.config.required_ready_streak,
            "chaser_config": self.brain.config.__dict__,
        }
        if f10_pressed():
            self.metrics.aborted = True
            self.metrics.abort_reason = "f10_already_down"
            self.metrics.ended_perf_s = time.perf_counter()
            return self.metrics
        focus_started = time.perf_counter()
        if not force_foreground(self._hwnd):
            self.metrics.aborted = True
            self.metrics.abort_reason = "could_not_foreground_bluestacks"
            self.metrics.ended_perf_s = time.perf_counter()
            return self.metrics
        focus_done = time.perf_counter()
        time.sleep(0.15)

        # A paused/lost-focus Free Play session keeps the HUD but stops
        # rendering the car and ball.  The mapped Reset key both restarts the
        # session and makes the scene visible again.  This is a setup action,
        # not a Chaser decision.
        reset_sent = False
        if self.config.reset_free_play and getattr(
            self.controller, "allow_live_input", False
        ):
            try:
                self.controller.tap_mapped_key(self.controller.keymap.reset, 0.10)
                reset_sent = True
                time.sleep(self.config.reset_wait_s)
            except Exception as exc:  # noqa: BLE001
                self.metrics.aborted = True
                self.metrics.abort_reason = (
                    f"freeplay_reset_error:{type(exc).__name__}:{exc}"
                )
                self.metrics.ended_perf_s = time.perf_counter()
                return self.metrics
        self._extra["freeplay_reset_sent"] = reset_sent
        self._extra["freeplay_reset_wait_s"] = self.config.reset_wait_s

        was_ball: bool | None = None
        was_player: bool | None = None
        was_ready: bool | None = None
        focus_lost_since: float | None = None
        last_focus_attempt = 0.0
        abort = False
        try:
            warmup_started = time.perf_counter()
            if not self._warmup():
                self.metrics.ended_perf_s = time.perf_counter()
                if self.metrics.f10_stop:
                    if self._warmup_f10_at is not None:
                        self.metrics.f10_stop_at_s = round(
                            self._warmup_f10_at - run_started, 3
                        )
                else:
                    self.metrics.aborted = True
                return self.metrics
            main_started = time.perf_counter()
            self.metrics.started_perf_s = main_started
            self._extra["timing_s"] = {
                "focus_s": round(focus_done - focus_started, 3),
                "warmup_s": round(main_started - warmup_started, 3),
                "setup_before_focus_s": round(focus_started - run_started, 3),
            }

            frame_count = 0
            while True:
                now = time.perf_counter()
                if self.config.max_frames and frame_count >= self.config.max_frames:
                    break
                if self.config.duration_s > 0 and now - main_started >= self.config.duration_s:
                    break
                if f10_pressed():
                    self.metrics.f10_stop = True
                    self.metrics.f10_stop_at_s = round(now - main_started, 3)
                    break

                sample = self._read_state()
                if sample is None:
                    self.metrics.abort_reason = "capture_none"
                    abort = True
                    break
                packet, vision, tracking, state, loop_started, capture_done, state_started, state_done = sample
                frame_count += 1
                self.metrics.capture_frames += 1
                self.metrics.vision_frames += 1
                self.metrics.decision_frames += 1
                self.metrics.capture_ms.append((capture_done - loop_started) * 1000.0)
                self.metrics.inference_ms.append(float(vision.inference_ms))
                self.metrics.tracking_ms.append(float(tracking.tracking_ms))
                self.metrics.state_ms.append((state_done - state_started) * 1000.0)
                if state.dt_s is not None:
                    self.metrics.dt_s.append(float(state.dt_s))

                focused = is_foreground(self._hwnd)
                if not focused:
                    if focus_lost_since is None:
                        focus_lost_since = now
                        self.metrics.focus_lost_events += 1
                    if self._control_enabled or self._last_signature is not None:
                        self._release("focus_lost", safety=True)
                    if now - last_focus_attempt >= 0.5:
                        last_focus_attempt = now
                        if force_foreground(self._hwnd):
                            self.metrics.focus_regain_events += 1
                            focus_lost_since = None
                            self._ready_streak = 0
                    if focus_lost_since is not None and now - focus_lost_since > self.config.focus_retry_s:
                        self.metrics.abort_reason = "focus_lost_timeout"
                        abort = True
                        break
                    self.metrics.loop_ms.append((time.perf_counter() - loop_started) * 1000.0)
                    continue

                focus_lost_since = None
                tracker_ball_present = bool(state.ball.present)
                tracker_player_present = bool(state.player.present)
                live_car_detections = count_car_clusters(vision.objects)
                live_ball_detections = sum(
                    1 for obj in vision.objects if obj.class_name == "ball"
                )
                if not tracker_ball_present and live_ball_detections > 0:
                    self.metrics.ball_missing_but_detected_frames += 1
                if not tracker_player_present and live_car_detections > 0:
                    self.metrics.player_missing_but_detected_frames += 1
                if was_ball is None:
                    was_ball = tracker_ball_present
                if was_player is None:
                    was_player = tracker_player_present
                if not tracker_ball_present:
                    self.metrics.ball_missing_frames += 1
                    if was_ball:
                        self.metrics.ball_loss_events += 1
                if not tracker_player_present:
                    self.metrics.player_missing_frames += 1
                    if was_player:
                        self.metrics.player_loss_events += 1

                state, repaired_ball, repaired_player = repair_state_from_vision(
                    state, vision
                )
                if repaired_ball:
                    self.metrics.state_repairs_ball += 1
                if repaired_player:
                    self.metrics.state_repairs_player += 1
                ball_present = bool(state.ball.present)
                player_present = bool(state.player.present)
                ready = bool(state.screen_control_ready and ball_present and player_present)
                if was_ready is None:
                    was_ready = ready
                if not ready:
                    self.metrics.not_ready_frames += 1
                    if was_ready:
                        self.metrics.not_ready_events += 1
                    if self._control_enabled or self._last_signature is not None:
                        self._release("state_not_ready", safety=True)
                    was_ball, was_player, was_ready = (
                        tracker_ball_present,
                        tracker_player_present,
                        ready,
                    )
                    self.metrics.loop_ms.append((time.perf_counter() - loop_started) * 1000.0)
                    continue
                was_ball, was_player, was_ready = (
                    tracker_ball_present,
                    tracker_player_present,
                    ready,
                )

                if state.dt_s is not None and float(state.dt_s) > self.config.max_dt_s:
                    self.metrics.slow_frame_releases += 1
                    if self._control_enabled or self._last_signature is not None:
                        self._release("slow_frame", safety=True)
                    else:
                        self._ready_streak = 0
                    self.metrics.loop_ms.append((time.perf_counter() - loop_started) * 1000.0)
                    continue

                consistency = check_vision_consistency(vision, state)
                if not consistency.ok:
                    self.metrics.note_consistency(consistency.reason)
                    if self._control_enabled or self._last_signature is not None:
                        self._release("vision_inconsistent", safety=True)
                    else:
                        self._ready_streak = 0
                    self.metrics.loop_ms.append((time.perf_counter() - loop_started) * 1000.0)
                    continue

                self._ready_streak += 1
                if not self._control_enabled:
                    if self._ready_streak < self.config.required_ready_streak:
                        self.metrics.loop_ms.append((time.perf_counter() - loop_started) * 1000.0)
                        continue
                    self._control_enabled = True
                    self.brain.reset()

                self.metrics.observe_positions(state)
                self.brain.boost_available = any(
                    obj.class_name == "full_tank" for obj in vision.objects
                )
                decision_started = time.perf_counter()
                intent = self.brain.decide(state)
                decision_done = time.perf_counter()
                self.metrics.decision_ms.append((decision_done - decision_started) * 1000.0)
                self.metrics.capture_to_decision_ms.append((decision_done - loop_started) * 1000.0)

                if intent.release_all:
                    self.metrics.brain_identity_rejections = self.brain.rejected_identity
                    if self._control_enabled or self._last_signature is not None:
                        self._release("brain_release", safety=True)
                    else:
                        self._ready_streak = 0
                    self.metrics.loop_ms.append((time.perf_counter() - loop_started) * 1000.0)
                    continue

                if abs(intent.steer) > 0.05:
                    if intent.steer < 0:
                        self.metrics.steer_left_frames += 1
                    else:
                        self.metrics.steer_right_frames += 1
                else:
                    self.metrics.neutral_frames += 1
                self.metrics.max_simultaneous_keys = max(
                    self.metrics.max_simultaneous_keys, desired_key_count(intent)
                )

                try:
                    self.controller.apply(intent)
                except Exception as exc:  # noqa: BLE001
                    self.metrics.abort_reason = f"controller_error:{type(exc).__name__}:{exc}"
                    self._release("controller_error", safety=True)
                    abort = True
                    break
                self.metrics.control_applies += 1
                signature = control_signature(intent)
                if signature != self._last_signature:
                    self.metrics.control_changes += 1
                    self._last_signature = signature
                self.metrics.loop_ms.append((time.perf_counter() - loop_started) * 1000.0)
        except KeyboardInterrupt:
            self.metrics.abort_reason = "keyboard_interrupt"
            abort = True
        except Exception as exc:  # noqa: BLE001
            self.metrics.abort_reason = f"runner_error:{type(exc).__name__}:{exc}"
            abort = True
        finally:
            self.metrics.ended_perf_s = time.perf_counter()
            timing = self._extra.get("timing_s")
            if isinstance(timing, dict):
                timing["total_wall_s"] = round(self.metrics.ended_perf_s - run_started, 3)
            self.metrics.final_release_count += 1
            try:
                emergency_release(self.controller, self._hwnd)
            except Exception as exc:  # noqa: BLE001
                if not self.metrics.abort_reason:
                    self.metrics.abort_reason = f"final_release_error:{type(exc).__name__}:{exc}"
            self.metrics.release_count += 1
            self.metrics.brain_identity_rejections = self.brain.rejected_identity
            self.metrics.jump_pulses = self.brain.jump_pulses
            self.metrics.boost_pulses = self.brain.boost_pulses
            self.metrics.aborted = bool(abort or self.metrics.aborted)
            self.metrics.ended_perf_s = time.perf_counter()
            try:
                self.controller.close()
            finally:
                self.source.close()
        return self.metrics


def run_to_state(
    source: FrameSource,
    detector: YoloDetector,
    tracker: ExistingTrackerAdapter,
    state_builder: GameStateBuilder,
) -> tuple[ScreenGameState, object]:
    """Small helper for preflight probes: one capture -> state cycle."""

    packet = source.read()
    if packet is None:
        raise RuntimeError("capture returned None")
    vision = detector.infer(packet)
    tracking = tracker.update(vision)
    return state_builder.build(tracking), vision
