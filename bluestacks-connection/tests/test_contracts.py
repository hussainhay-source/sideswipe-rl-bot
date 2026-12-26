"""Offline contract tests for the BlueStacks connection.

These tests never start BlueStacks, never send input, and never write media.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bsc.capture import WindowInfo, decode_screencap_raw, viewport_for_window
from bsc.config import read_instance
from bsc.controller import (
    ControlIntent,
    DryRunController,
    RawSequenceBuilder,
    parse_keymap,
)
from bsc.state import GameStateBuilder
from bsc.types import MeasurementStatus, TrackSnapshot, TrackingFrame


def track(track_id: int, namespace: str, center: tuple[float, float], predicted: bool = False) -> TrackSnapshot:
    x, y = center
    return TrackSnapshot(
        track_id=track_id,
        namespace=namespace,  # type: ignore[arg-type]
        bbox=(x - 10, y - 10, x + 10, y + 10),
        confidence=0.9,
        status=MeasurementStatus.PREDICTED if predicted else MeasurementStatus.MEASURED,
        age_frames=1 if predicted else 0,
        hits=3,
    )


class ContractTests(unittest.TestCase):
    def test_control_intent_bounds(self):
        with self.assertRaises(ValueError):
            ControlIntent(steer=1.5)
        with self.assertRaises(ValueError):
            ControlIntent(move_y=-1.5)
        intent = ControlIntent(steer=-1, move_y=1)
        self.assertEqual(intent.steer, -1.0)
        self.assertEqual(intent.move_y, 1.0)

    def test_game_state_uses_actual_dt_and_never_claims_physics(self):
        builder = GameStateBuilder(source="test")
        first = TrackingFrame(
            frame_index=1,
            timestamp_s=10.0,
            frame_width=922,
            frame_height=519,
            ball=track(1, "ball", (500, 400)),
            player=track(1, "car", (200, 400), predicted=True),
            opponent=None,
            all_ball_ids=(1,),
            all_car_ids=(1,),
            player_opponent_same=False,
            tracking_ms=0.1,
            detection_count=2,
        )
        state1 = builder.build(first)
        self.assertIsNone(state1.dt_s)
        self.assertFalse(state1.valid_for_physics)
        self.assertEqual(state1.coordinate_space, "screen_px")
        self.assertTrue(state1.screen_control_ready)
        self.assertEqual(state1.player.status, MeasurementStatus.PREDICTED)
        self.assertEqual(state1.player.track_key, "car:1")

        second = TrackingFrame(
            frame_index=2,
            timestamp_s=10.0334,
            frame_width=922,
            frame_height=519,
            ball=None,
            player=None,
            opponent=track(2, "car", (700, 400)),
            all_ball_ids=(),
            all_car_ids=(2,),
            player_opponent_same=False,
            tracking_ms=0.1,
            detection_count=1,
        )
        state2 = builder.build(second)
        self.assertAlmostEqual(state2.dt_s or 0.0, 0.0334, places=4)
        self.assertFalse(state2.ball.present)
        self.assertEqual(state2.ball.status, MeasurementStatus.MISSING)
        self.assertFalse(state2.screen_control_ready)

    def test_dry_run_controller_never_claims_live_capability(self):
        controller = DryRunController()
        controller.apply(ControlIntent(steer=0.5, jump=True, boost=True))
        controller.release_all()
        controller.close()
        self.assertEqual(controller.applied_count, 1)
        self.assertEqual(controller.release_count, 1)
        self.assertTrue(controller.capabilities.dry_run)
        self.assertFalse(controller.capabilities.live_input_enabled)
        self.assertFalse(controller.capabilities.supports_multi_touch)

    def test_keymap_parser_reads_existing_shape(self):
        data = {
            "ControlSchemes": [
                {
                    "Name": "Default",
                    "Selected": True,
                    "GameControls": [
                        {
                            "Type": "Dpad, Bluestacks",
                            "KeyUp": "W",
                            "KeyDown": "S",
                            "KeyLeft": "A",
                            "KeyRight": "D",
                        },
                        {"Type": "Tap, Bluestacks", "Key": "Shift", "Guidance": {"Key": "Boost"}},
                        {"Type": "Tap, Bluestacks", "Key": "Space", "Guidance": {"Key": "Jump"}},
                    ],
                }
            ]
        }
        keymap = parse_keymap(data)
        self.assertEqual(
            (keymap.move_up, keymap.move_down, keymap.move_left, keymap.move_right),
            ("W", "S", "A", "D"),
        )
        self.assertEqual(keymap.jump, "Space")
        self.assertEqual(keymap.boost, "Shift")

    def test_viewport_is_derived_from_live_window_not_stale_gl_origin(self):
        instance = read_instance()
        window = WindowInfo(123, "BlueStacks App Player", "Qt672QWindowIcon", (0, 0, 956, 553))
        viewport = viewport_for_window(window, instance)
        self.assertEqual(viewport.crop_rect, (1, 33, 922, 519))
        self.assertEqual(viewport.global_rect, (1, 33, 922, 519))

    def test_screencap_raw_decoder_keeps_frame_in_memory(self):
        width, height = 5, 3
        header = (
            width.to_bytes(4, "little")
            + height.to_bytes(4, "little")
            + (1).to_bytes(4, "little")
            + b"\x00\x00\x00\x00"
        )
        rgba = bytes([1, 2, 3, 4]) * (width * height)
        frame = decode_screencap_raw(header + rgba)
        self.assertEqual(frame.shape, (height, width, 3))
        self.assertEqual(frame[0, 0].tolist(), [3, 2, 1])

    def test_raw_sequence_is_pure_and_multitouch_capable(self):
        builder = RawSequenceBuilder("/dev/input/event4")
        down = builder.down(0, 1000, 2000)
        move = builder.move(0, 1100, 2000)
        up = builder.up(0)
        self.assertTrue(any(event.code == 53 and event.value == 1000 for event in down))
        self.assertTrue(any(event.code == 53 and event.value == 1100 for event in move))
        self.assertTrue(any(event.code == 57 and event.value == -1 for event in up))
        self.assertTrue(down[-1].command("/dev/input/event4").startswith("sendevent "))
        self.assertEqual(len(down), 7)
        self.assertEqual(len(move), 4)
        self.assertEqual(len(up), 3)

    def test_no_media_helpers_are_called(self):
        # This is a guard test: the public contracts expose no file-writing API.
        import bsc.capture as capture
        import bsc.pipeline as pipeline

        source = Path(capture.__file__).read_text(encoding="utf-8")
        self.assertNotIn("imwrite", source)
        self.assertNotIn("VideoWriter", source)
        self.assertNotIn("write_png", source)
        pipeline_source = Path(pipeline.__file__).read_text(encoding="utf-8")
        self.assertNotIn("imwrite", pipeline_source)
        self.assertNotIn("VideoWriter", pipeline_source)


if __name__ == "__main__":
    unittest.main()
