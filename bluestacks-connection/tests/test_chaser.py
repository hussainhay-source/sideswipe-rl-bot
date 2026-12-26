"""Offline tests for the Chaser policy and its safety layer.

No test starts BlueStacks, sends input, or writes media.
"""

from __future__ import annotations

import ctypes
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bsc.chaser import (
    ChaserBrain,
    ChaserConfig,
    ChaserMetrics,
    check_vision_consistency,
    control_signature,
    desired_key_count,
    repair_state_from_vision,
)
from bsc.controller import KeyboardMappingController
from bsc.tracking import count_car_clusters
from bsc.types import (
    ControlIntent,
    EntityState,
    MeasurementStatus,
    ScreenGameState,
    VisionFrame,
    VisionObject,
)


def entity(
    role: str,
    center: tuple[float, float] | None,
    present: bool = True,
    predicted: bool = False,
    age_frames: int = 0,
    confidence: float = 0.9,
) -> EntityState:
    if center is None:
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
    x, y = center
    return EntityState(
        role=role,  # type: ignore[arg-type]
        track_key=f"{'ball' if role == 'ball' else 'car'}:1",
        track_id=1,
        bbox=(x - 20, y - 20, x + 20, y + 20),
        center_px=center,
        confidence=confidence,
        status=MeasurementStatus.PREDICTED if predicted else MeasurementStatus.MEASURED,
        age_frames=age_frames,
        present=present,
    )


def state(
    ball: tuple[float, float] | None,
    player: tuple[float, float] | None,
    t: float,
    *,
    ball_present: bool = True,
    player_present: bool = True,
    ball_predicted: bool = False,
    ball_age: int = 0,
    player_predicted: bool = False,
    player_age: int = 0,
) -> ScreenGameState:
    ball_entity = entity("ball", ball, ball_present, ball_predicted, ball_age)
    player_entity = entity("player", player, player_present, player_predicted, player_age)
    return ScreenGameState(
        timestamp_s=t,
        frame_index=int(t * 1000),
        dt_s=0.05,
        frame_width=922,
        frame_height=519,
        ball=ball_entity,
        player=player_entity,
        opponent=entity("opponent", None, present=False),
        player_opponent_same=False,
        screen_control_ready=bool(ball_entity.present and player_entity.present),
        source="test",
    )


class ChaserPolicyTests(unittest.TestCase):
    def test_steers_right_toward_ball(self):
        brain = ChaserBrain()
        intent = brain.decide(state((600, 400), (300, 400), 10.0))
        self.assertGreater(intent.steer, 0.0)
        self.assertFalse(intent.release_all)

    def test_steers_left_toward_ball(self):
        brain = ChaserBrain()
        intent = brain.decide(state((100, 400), (300, 400), 10.0))
        self.assertLess(intent.steer, 0.0)
        self.assertFalse(intent.release_all)

    def test_stops_in_stop_deadzone_after_moving(self):
        brain = ChaserBrain()
        brain.decide(state((600, 400), (300, 400), 10.0))
        intent = brain.decide(state((305, 400), (300, 400), 10.2))
        self.assertEqual(intent.steer, 0.0)

    def test_command_hold_prevents_rapid_reversal(self):
        brain = ChaserBrain(ChaserConfig(command_hold_s=0.5))
        right = brain.decide(state((450, 400), (300, 400), 10.0))
        self.assertGreater(right.steer, 0.0)
        # 170 px displacement stays below the identity-jump guard.
        still_right = brain.decide(state((280, 400), (300, 400), 10.05))
        self.assertGreater(still_right.steer, 0.0)
        reversed_intent = brain.decide(state((160, 400), (300, 400), 10.6))
        self.assertLess(reversed_intent.steer, 0.0)

    def test_missing_ball_releases(self):
        brain = ChaserBrain()
        intent = brain.decide(state(None, (300, 400), 10.0, ball_present=False))
        self.assertTrue(intent.release_all)

    def test_missing_player_releases(self):
        brain = ChaserBrain()
        intent = brain.decide(state((600, 400), None, 10.0, player_present=False))
        self.assertTrue(intent.release_all)

    def test_stale_predicted_ball_releases(self):
        brain = ChaserBrain()
        intent = brain.decide(
            state((600, 400), (300, 400), 10.0, ball_predicted=True, ball_age=20)
        )
        self.assertTrue(intent.release_all)

    def test_jump_pulse_and_cooldown(self):
        brain = ChaserBrain()
        first = brain.decide(state((400, 180), (300, 400), 10.0))
        self.assertTrue(first.jump)
        held = brain.decide(state((400, 180), (300, 400), 10.05))
        self.assertTrue(held.jump)
        released = brain.decide(state((400, 180), (300, 400), 10.2))
        self.assertFalse(released.jump)
        again = brain.decide(state((400, 180), (300, 400), 11.7))
        self.assertTrue(again.jump)

    def test_no_jump_when_ball_is_far_horizontally(self):
        brain = ChaserBrain()
        intent = brain.decide(state((800, 150), (300, 400), 10.0))
        self.assertFalse(intent.jump)

    def test_vertical_motion_only_after_jump(self):
        brain = ChaserBrain()
        before = brain.decide(state((400, 150), (300, 400), 10.0))
        self.assertTrue(before.jump)
        self.assertEqual(before.move_y, 0.0)
        after = brain.decide(state((400, 150), (300, 400), 10.05))
        self.assertGreater(after.move_y, 0.0)

    def test_boost_requires_distance_and_availability(self):
        brain = ChaserBrain()
        brain.boost_available = True
        intent = brain.decide(state((800, 400), (300, 400), 10.0))
        self.assertTrue(intent.boost)
        brain2 = ChaserBrain()
        brain2.boost_available = False
        no_boost = brain2.decide(state((800, 400), (300, 400), 10.0))
        self.assertFalse(no_boost.boost)

    def test_boost_stops_when_ball_gets_close(self):
        brain = ChaserBrain()
        brain.boost_available = True
        first = brain.decide(state((800, 400), (300, 400), 10.0))
        self.assertTrue(first.boost)
        close = brain.decide(state((380, 400), (300, 400), 10.1))
        self.assertFalse(close.boost)

    def test_identity_jump_releases(self):
        brain = ChaserBrain()
        brain.decide(state((600, 400), (300, 400), 10.0))
        jump = brain.decide(state((100, 400), (300, 400), 10.05))
        self.assertTrue(jump.release_all)
        self.assertGreaterEqual(brain.rejected_identity, 1)

    def test_control_signature_ignores_timestamp(self):
        a = ControlIntent(steer=0.5, jump=True, timestamp_s=1.0)
        b = ControlIntent(steer=0.5, jump=True, timestamp_s=99.0)
        self.assertEqual(control_signature(a), control_signature(b))

    def test_desired_key_count(self):
        self.assertEqual(desired_key_count(ControlIntent()), 0)
        self.assertEqual(
            desired_key_count(ControlIntent(steer=0.5, move_y=0.5, jump=True, boost=True)),
            4,
        )

    def test_observe_positions_records_span(self):
        metrics = ChaserMetrics()
        metrics.observe_positions(state((400, 400), (300, 400), 10.0))
        metrics.observe_positions(state((360, 390), (320, 410), 10.05))
        self.assertEqual(metrics.position_samples, 2)
        self.assertEqual(metrics.first_player_center, (300, 400))
        self.assertEqual(metrics.last_player_center, (320, 410))
        self.assertEqual(metrics.player_x_min, 300)
        self.assertEqual(metrics.player_x_max, 320)
        self.assertEqual(metrics.relative_dx_max, 100)
        self.assertEqual(metrics.relative_dx_min, 40)

    def test_invalid_stop_deadzone_is_rejected(self):
        with self.assertRaises(ValueError):
            ChaserConfig(horizontal_deadzone_px=5, stop_deadzone_px=10)

    def test_proximity_pulse_releases_on_off_phase(self):
        brain = ChaserBrain()
        on = brain.decide(state((400, 400), (300, 400), 10.0))
        self.assertGreater(on.steer, 0.0)
        off = brain.decide(state((400, 400), (300, 400), 10.15))
        self.assertEqual(off.steer, 0.0)


class VisionConsistencyTests(unittest.TestCase):
    def vision(self, objects: tuple[VisionObject, ...]) -> VisionFrame:
        return VisionFrame(
            frame_index=1,
            timestamp_s=10.0,
            frame_width=922,
            frame_height=519,
            objects=objects,
            inference_ms=1.0,
            model_path="test.pt",
        )

    def test_nearest_ball_is_the_reference(self):
        big = VisionObject(0, "ball", 0.9, (620, 310, 690, 380))
        small = VisionObject(0, "ball", 0.5, (820, 230, 870, 280))
        frame = self.vision((big, small))
        good = check_vision_consistency(frame, state((655, 345), (300, 400), 10.0))
        self.assertTrue(good.ok)
        # A second small ball can be larger than the real ball; the nearest
        # detection is a safer reference than the largest one.
        near_small = check_vision_consistency(
            frame, state((845, 255), (300, 400), 10.0)
        )
        self.assertTrue(near_small.ok)
        far = check_vision_consistency(frame, state((400, 400), (300, 400), 10.0))
        self.assertFalse(far.ok)
        self.assertEqual(far.reason, "ball_reference_mismatch")

    def test_player_reference_mismatch(self):
        car = VisionObject(4, "car", 0.9, (280, 390, 320, 410))
        frame = self.vision((car,))
        bad = check_vision_consistency(frame, state((600, 400), (700, 400), 10.0))
        self.assertFalse(bad.ok)
        self.assertEqual(bad.reason, "player_reference_mismatch")

    def test_predicted_ball_is_not_rejected_by_reference_distance(self):
        big = VisionObject(0, "ball", 0.9, (620, 310, 690, 380))
        frame = self.vision((big,))
        predicted = state(
            (845, 255),
            (300, 400),
            10.0,
            ball_predicted=True,
            ball_age=2,
        )
        result = check_vision_consistency(frame, predicted)
        self.assertTrue(result.ok)

    def test_car_cluster_merges_overlapping_duplicates(self):
        car_a = VisionObject(4, "car", 0.9, (280, 390, 350, 420))
        car_b = VisionObject(4, "car", 0.8, (282, 392, 348, 418))
        far = VisionObject(4, "car", 0.7, (600, 390, 670, 420))
        self.assertEqual(count_car_clusters((car_a, car_b)), 1)
        self.assertEqual(count_car_clusters((car_a, car_b, far)), 2)

    def test_repair_player_accepts_overlapping_car_duplicates(self):
        car_a = VisionObject(4, "car", 0.9, (280, 390, 350, 420))
        car_b = VisionObject(4, "car", 0.8, (282, 392, 348, 418))
        frame = self.vision((car_a, car_b))
        raw = state(
            None,
            None,
            10.0,
            ball_present=False,
            player_present=False,
        )
        repaired, repaired_ball, repaired_player = repair_state_from_vision(raw, frame)
        self.assertFalse(repaired_ball)
        self.assertTrue(repaired_player)
        self.assertEqual(repaired.player.center_px, car_a.center_px)

    def test_repair_uses_largest_ball_and_single_car(self):
        big = VisionObject(0, "ball", 0.9, (620, 310, 690, 380))
        small = VisionObject(0, "ball", 0.5, (820, 230, 870, 280))
        car = VisionObject(4, "car", 0.9, (280, 390, 350, 420))
        frame = self.vision((big, small, car))
        raw = state(
            None,
            None,
            10.0,
            ball_present=False,
            player_present=False,
        )
        repaired, repaired_ball, repaired_player = repair_state_from_vision(raw, frame)
        self.assertTrue(repaired_ball)
        self.assertTrue(repaired_player)
        self.assertEqual(repaired.ball.center_px, big.center_px)
        self.assertEqual(repaired.player.center_px, car.center_px)
        self.assertTrue(repaired.screen_control_ready)

    def test_repair_replaces_stale_predicted_ball(self):
        big = VisionObject(0, "ball", 0.9, (620, 310, 690, 380))
        frame = self.vision((big,))
        raw = state(
            (845, 255),
            (300, 400),
            10.0,
            ball_predicted=True,
            ball_age=12,
        )
        repaired, repaired_ball, repaired_player = repair_state_from_vision(raw, frame)
        self.assertTrue(repaired_ball)
        self.assertFalse(repaired_player)
        self.assertEqual(repaired.ball.center_px, big.center_px)
        self.assertEqual(repaired.ball.status, MeasurementStatus.MEASURED)

    def test_repair_rejects_small_ball_and_two_cars(self):
        small = VisionObject(0, "ball", 0.5, (830, 240, 860, 270))
        car_a = VisionObject(4, "car", 0.9, (280, 390, 350, 420))
        car_b = VisionObject(4, "car", 0.8, (600, 390, 670, 420))
        frame = self.vision((small, car_a, car_b))
        raw = state(
            None,
            None,
            10.0,
            ball_present=False,
            player_present=False,
        )
        repaired, repaired_ball, repaired_player = repair_state_from_vision(raw, frame)
        self.assertFalse(repaired_ball)
        self.assertFalse(repaired_player)
        self.assertFalse(repaired.ball.present)
        self.assertFalse(repaired.player.present)


class ControllerSafetyTests(unittest.TestCase):
    def test_input_struct_is_64_bit_sendinput_size(self):
        from bsc.controller import _INPUT

        self.assertEqual(ctypes.sizeof(_INPUT), 40)

    def test_panic_release_is_safe_when_dry(self):
        controller = KeyboardMappingController(allow_live_input=False, require_foreground=False)
        controller._pressed.add(0x41)
        errors = controller.panic_release()
        self.assertEqual(errors, [])
        self.assertEqual(controller._pressed, set())

    def test_metrics_payload_has_numeric_summary(self):
        metrics = ChaserMetrics()
        metrics.capture_ms.extend([1.0, 2.0, 3.0])
        payload = metrics.to_dict()
        self.assertEqual(payload["capture_ms"]["n"], 3)
        self.assertAlmostEqual(payload["capture_ms"]["p50"], 2.0)

    def test_no_media_writing_calls(self):
        for name in ("chaser.py", "live_runner.py", "winfocus.py"):
            source = (ROOT / "bsc" / name).read_text(encoding="utf-8")
            self.assertNotIn("imwrite", source)
            self.assertNotIn("VideoWriter", source)
            self.assertNotIn("write_png", source)
        runner = (ROOT / "run_chaser.py").read_text(encoding="utf-8")
        self.assertNotIn("imwrite", runner)
        self.assertNotIn("VideoWriter", runner)


if __name__ == "__main__":
    unittest.main()
