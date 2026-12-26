"""Composition of the independent BlueStacks live interfaces.

The pipeline uses IdleBrain and DryRunController by default.  It never starts
the game and never sends input; it exists to measure capture -> vision ->
existing tracker -> ScreenGameState.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .brain import Brain, IdleBrain
from .capture import FrameSource
from .controller import Controller, DryRunController
from .state import GameStateBuilder
from .tracking import ExistingTrackerAdapter
from .types import ControlIntent, ScreenGameState
from .vision import YoloDetector


@dataclass(frozen=True)
class PipelineFrameMetrics:
    frame_index: int
    capture_timestamp_s: float
    capture_to_state_ms: float
    capture_ms: float
    inference_ms: float
    tracking_ms: float
    state_ms: float
    screen_control_ready: bool


class LivePipeline:
    def __init__(
        self,
        source: FrameSource,
        detector: YoloDetector,
        tracker: ExistingTrackerAdapter,
        state_builder: GameStateBuilder,
        brain: Brain | None = None,
        controller: Controller | None = None,
    ):
        self.source = source
        self.detector = detector
        self.tracker = tracker
        self.state_builder = state_builder
        self.brain = brain or IdleBrain()
        self.controller = controller or DryRunController()

    def run(self, max_frames: int) -> tuple[list[ScreenGameState], list[PipelineFrameMetrics]]:
        if max_frames <= 0:
            raise ValueError("max_frames must be positive")
        states: list[ScreenGameState] = []
        metrics: list[PipelineFrameMetrics] = []
        self.source.open()
        try:
            for _ in range(max_frames):
                started = time.perf_counter()
                packet = self.source.read()
                capture_done = time.perf_counter()
                if packet is None:
                    break
                vision = self.detector.infer(packet)
                tracking = self.tracker.update(vision)
                state_started = time.perf_counter()
                state = self.state_builder.build(tracking)
                state_ms = (time.perf_counter() - state_started) * 1000.0
                intent: ControlIntent = self.brain.decide(state)
                self.controller.apply(intent)
                states.append(state)
                metrics.append(
                    PipelineFrameMetrics(
                        frame_index=state.frame_index,
                        capture_timestamp_s=state.timestamp_s,
                        capture_to_state_ms=(time.perf_counter() - started) * 1000.0,
                        capture_ms=(capture_done - started) * 1000.0,
                        inference_ms=float(vision.inference_ms),
                        tracking_ms=float(tracking.tracking_ms),
                        state_ms=state_ms,
                        screen_control_ready=state.screen_control_ready,
                    )
                )
        finally:
            self.source.close()
        return states, metrics
