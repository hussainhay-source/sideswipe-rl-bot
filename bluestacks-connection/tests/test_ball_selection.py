"""Primary-ball selection of ExistingTrackerAdapter (the real tracker core).

Offline only: synthetic YOLO-like frames, no capture, no input, no media.
See docs/handoff/GSB-BALL-SELECTION-FIX.md.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bsc import tracking as tr  # noqa: E402
from bsc.types import MeasurementStatus  # noqa: E402

W, H, DT, D = 974, 548, 1.0 / 38.0, 60.0


def ball(x, y=300.0, conf=0.9, d=D):
    return NS(class_id=tr.CLASS_BALL, class_name="ball", confidence=conf, bbox=(x - d / 2, y - d / 2, x + d / 2, y + d / 2))


class Rig:
    def __init__(self):
        self.ad = tr.ExistingTrackerAdapter(width=W, height=H)
        self.i = 0

    def frame(self, *objects, timestamp=True):
        self.i += 1
        vision = NS(frame_index=self.i, timestamp_s=(10.0 + self.i * DT) if timestamp else None, frame_width=W,
                    frame_height=H, objects=tuple(objects))
        return self.ad.update(vision).ball


@unittest.skipUnless(Path(tr.TRACKER_CORE).is_file(), "tracker_core.py not present")
class BallSelectionTests(unittest.TestCase):
    def _settle(self, rig, x=300.0, n=6):
        for _ in range(n):
            b = rig.frame(ball(x))
        self.assertEqual(b.status, MeasurementStatus.MEASURED)
        return b.track_id

    def test_genuine_continuation_keeps_one_identity(self):
        rig = Rig()
        ids = {rig.frame(ball(300.0 + 8.0 * k)).track_id for k in range(60)}
        self.assertEqual(len(ids), 1)
        self.assertEqual(rig.ad.ball_handovers, 0)

    def test_old_coasting_track_hands_over_to_the_measured_ball(self):
        rig = Rig()
        old = self._settle(rig)
        seen = []
        for _ in range(6):   # the real ball re-appears 2 diameters away: outside the association gate
            b = rig.frame(ball(420.0))
            seen.append((b.track_id, b.status))
        self.assertEqual(seen[0][0], old)                       # no switch on the first missed frames
        self.assertEqual(seen[1][0], old)
        last_id, last_status = seen[-1]
        self.assertNotEqual(last_id, old)
        self.assertEqual(last_status, MeasurementStatus.MEASURED)
        self.assertEqual(rig.ad.ball_handovers, 1)

    def test_a_measured_primary_is_never_replaced(self):
        rig = Rig()
        old = self._settle(rig)
        for _ in range(10):  # a second, persistent ball far away is also measured
            b = rig.frame(ball(300.0), ball(700.0))
            self.assertEqual(b.track_id, old)
            self.assertEqual(b.status, MeasurementStatus.MEASURED)
        self.assertEqual(rig.ad.ball_handovers, 0)

    def test_ambiguous_competing_detections_do_not_cause_a_switch(self):
        rig = Rig()
        old = self._settle(rig)
        for _ in range(8):
            b = rig.frame(ball(420.0), ball(180.0))           # two candidates, primary coasting
        self.assertEqual(b.track_id, old)
        self.assertEqual(b.status, MeasurementStatus.PREDICTED)
        self.assertGreater(rig.ad.ball_handover_refusals.get("ambiguous_candidates", 0), 0)

    def test_a_one_frame_false_ball_never_takes_over(self):
        rig = Rig()
        old = self._settle(rig)
        for k in range(4):
            objs = (ball(650.0, 150.0),) if k == 3 else ()
            b = rig.frame(*objs)                              # primary missing; one single false frame
        self.assertEqual(b.track_id, old)
        self.assertEqual(rig.ad.ball_handovers, 0)

    def test_an_implausible_jump_is_refused(self):
        rig = Rig()
        old = self._settle(rig)
        for _ in range(5):   # 600 px = 10 diameters within ~0.13 s: beyond 17.8 diameters/s + 1
            b = rig.frame(ball(900.0, 500.0))
        self.assertEqual(b.track_id, old)
        self.assertGreater(rig.ad.ball_handover_refusals.get("implausible_jump", 0), 0)

    def test_without_timestamps_there_is_no_switch(self):
        rig = Rig()
        for _ in range(6):
            rig.frame(ball(300.0), timestamp=False)
        old = rig.frame(ball(300.0), timestamp=False).track_id
        for _ in range(6):
            b = rig.frame(ball(420.0), timestamp=False)
        self.assertEqual(b.track_id, old)
        self.assertEqual(rig.ad.ball_handovers, 0)

    def test_no_hand_back_to_the_replaced_track(self):
        rig = Rig()
        old = self._settle(rig)
        for _ in range(6):
            new = rig.frame(ball(420.0)).track_id
        self.assertNotEqual(new, old)
        for _ in range(6):   # the old duplicate is measured again while the new primary coasts
            b = rig.frame(ball(300.0))
        self.assertNotEqual(b.track_id, old)
        self.assertEqual(rig.ad.ball_handovers, 1)

    def test_missing_ball_recovery_after_the_track_dies(self):
        rig = Rig()
        old = self._settle(rig)
        for _ in range(tr.BALL_CONFIG["max_age"] + 2):          # ball gone longer than max_age
            b = rig.frame()
        self.assertIsNone(b)
        for _ in range(3):
            b = rig.frame(ball(800.0, 200.0))
        self.assertIsNotNone(b)
        self.assertNotEqual(b.track_id, old)
        self.assertEqual(b.status, MeasurementStatus.MEASURED)


if __name__ == "__main__":
    unittest.main()
