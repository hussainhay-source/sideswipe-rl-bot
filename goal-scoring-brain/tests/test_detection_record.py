"""TEST RUN record v3: every YOLO detection per frame (numbers and short labels
only), including the ones the false-ball filter rejects - and proof that the
recorder does not change the live decision pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "evaluation"))

from live.test_run_record import (  # noqa: E402
    COLUMNS_V2, COLUMNS_V3, DETECTION_FIELDS, SCHEMA_V3, detection_records, detections_of, is_measured_wall_evidence,
)


def obj(name, box, conf, **extra):
    return SimpleNamespace(class_name=name, bbox=box, confidence=conf, **extra)


def snap(conf, status="measured"):
    return SimpleNamespace(status=status, confidence=conf, track_id=1, age_frames=0)


FRAME = [obj("ball", (500.0, 300.0, 574.0, 374.0), 0.91), obj("ball", (876.0, 249.0, 926.0, 299.0), 0.62),
         obj("car", (600.0, 330.0, 660.0, 360.0), 0.88), obj("car", (100.0, 330.0, 160.0, 360.0), 0.84),
         obj("goal", (0.0, 120.0, 80.0, 400.0), 0.70), obj("ref1", (300.0, 140.0, 600.0, 260.0), 0.95),
         obj("ref2", (290.0, 330.0, 630.0, 410.0), 0.93), obj("jump_avail", (880.0, 450.0, 940.0, 510.0), 0.99)]
STATUS = {(500.0, 300.0, 574.0, 374.0): "kept", (876.0, 249.0, 926.0, 299.0): "overlay"}


def test_every_detection_of_every_class_is_recorded():
    recs = detection_records(objects=FRAME, filter_status=STATUS, ball=snap(0.91), player=snap(0.88), opponent=snap(0.84))
    assert len(recs) == len(FRAME)
    assert [r[0] for r in recs] == ["ball", "ball", "car", "car", "goal", "ref1", "ref2", "jump_avail"]
    assert DETECTION_FIELDS == ["class", "confidence", "x1", "y1", "x2", "y2", "ball_filter", "association"]
    assert all(len(r) == len(DETECTION_FIELDS) for r in recs)


def test_rejected_detections_and_filter_labels_are_recorded():
    recs = detection_records(objects=FRAME, filter_status=STATUS, ball=snap(0.91))
    assert recs[0][6] == "kept" and recs[1][6] == "overlay_rejected"
    assert all(r[6] is None for r in recs[2:])                       # only balls carry a filter decision
    unclassified = detection_records(objects=[obj("ball", (1.0, 2.0, 3.0, 4.0), 0.5)], filter_status={})
    assert unclassified[0][6] == "unclassified"
    static = detection_records(objects=[FRAME[0]], filter_status={(500.0, 300.0, 574.0, 374.0): "static"})
    assert static[0][6] == "static"


def test_associations_are_exact_and_never_guessed():
    recs = detection_records(objects=FRAME, filter_status=STATUS, ball=snap(0.91), player=snap(0.88), opponent=snap(0.84))
    assert [r[7] for r in recs] == ["ball_track", None, "player", "opponent", None, None, None, None]
    predicted = detection_records(objects=FRAME, filter_status=STATUS, ball=snap(0.91, status="predicted"))
    assert predicted[0][7] is None                                    # a prediction has no detection
    twins = [obj("ball", (1.0, 1.0, 9.0, 9.0), 0.9), obj("ball", (50.0, 1.0, 58.0, 9.0), 0.9)]
    assert [r[7] for r in detection_records(objects=twins, filter_status={}, ball=snap(0.9))] == [None, None]


def test_numbers_only_serialisable_and_no_pixel_data():
    pixels = np.zeros((548, 974, 3), np.uint8)
    leaky = [obj("ball", (10.04, 20.06, 30.0, 40.0), 0.912345, frame_bgr=pixels, crop=pixels)]
    recs = detection_records(objects=leaky, filter_status={})
    assert recs == [["ball", 0.9123, 10.0, 20.1, 30.0, 40.0, "unclassified", None]]
    text = json.dumps(recs)
    assert len(text) < 80                                             # no array ever reaches the record
    assert detection_records(objects=[obj("car", None, 0.9)], filter_status={}) == []   # no box: nothing


def test_backward_compatibility_with_v1_and_v2_rows():
    assert COLUMNS_V3[:16] == COLUMNS_V2 and COLUMNS_V3[16] == "detections" and SCHEMA_V3.endswith(".v3")
    v2 = [10, 1.5, 974, 548, None, None, 0, None, [401.0, 301.0, 473.0, 373.0], 4, "measured", 0, 0.91,
          "yolo_detection", [400.0, 300.0, 472.0, 372.0], "kept"]
    v3 = v2 + [[["ball", 0.91, 400.0, 300.0, 472.0, 372.0, "kept", "ball_track"]]]
    assert is_measured_wall_evidence(v2) and is_measured_wall_evidence(v3)
    assert detections_of(v2) == [] and detections_of(v2[:9]) == []
    assert detections_of(v3) == [dict(zip(DETECTION_FIELDS, ["ball", 0.91, 400.0, 300.0, 472.0, 372.0, "kept", "ball_track"]))]
    import ball_scale_replay as bsr

    out, meta = bsr.accepted_stream([v3], gate=True)
    assert meta["source"] == "recorded tracker status (v2)" and out[0][2] == [400.0, 300.0, 472.0, 372.0]


def test_existing_v2_recording_still_reads():
    rec = ROOT / "live_artifacts" / "launcher_runs" / "run_20261205-225215_test.json"
    if not rec.is_file():
        pytest.skip("recording not present")
    rows = json.loads(rec.read_text(encoding="utf-8"))["metrics"]["extra"]["calibration_inputs"]["rows"]
    assert len(rows[0]) == 16 and detections_of(rows[0]) == []
    assert sum(1 for r in rows if is_measured_wall_evidence(r)) == 2937


# ---------------------------------------------------------------------------
# runner: complete records, rejected detections recorded but never tracked,
# and the live decision pipeline is identical with or without the recorder
# ---------------------------------------------------------------------------
from test_calibration_state import CalRig  # noqa: E402
from test_orientation import RIGHT, checkpoint  # noqa: E402,F401
from live.orientation import FieldOrientation  # noqa: E402

OVERLAY = (876.0, 249.0, 926.0, 299.0)


class AllRig(CalRig):
    """Camera pans 4 px/frame (ref1/ref2 move); a screen-fixed 50 px "ball"
    overlay; a moving real ball; two cars; a goal."""

    tracker_inputs: list

    def detector(self, device=0):
        rig = self

        class Detector:
            def infer(self, packet):
                k = rig.n
                player, opponent = rig.boxes()
                # like bsc.types.VisionFrame: frame index, increasing timestamp, frame size
                return SimpleNamespace(frame_index=k, timestamp_s=1000.0 + 0.03 * k, frame_width=923, frame_height=519,
                                       objects=[
                    obj("ref1", (100.0 + 4 * k, 200.0, 160.0 + 4 * k, 260.0), 0.95),
                    obj("ref2", (258.0 + 4 * k, 200.0, 318.0 + 4 * k, 260.0), 0.93),
                    obj("ball", OVERLAY, 0.62),
                    obj("ball", (200.0 + 6 * k, 150.0, 274.0 + 6 * k, 224.0), 0.91),
                    obj("car", player, 0.88), obj("car", opponent, 0.84),
                    obj("goal", (0.0, 120.0, 80.0, 400.0), 0.70)])

        return Detector()

    def tracker(self, width, height, tracker_core_path=None):
        rig = self
        rig.tracker_inputs = []

        class Tracker:
            def update(self, vision):
                rig.tracker_inputs.append([(o.class_name, tuple(o.bbox)) for o in vision.objects])
                balls = sorted((o for o in vision.objects if o.class_name == "ball"), key=lambda o: -o.confidence)
                player, opponent = rig.boxes()

                def s(b, conf, tid):
                    return SimpleNamespace(present=True, bbox=b, center_px=((b[0] + b[2]) / 2, (b[1] + b[3]) / 2),
                                           status="measured", confidence=conf, age_frames=0, hits=5, track_id=tid)

                ball = s(balls[0].bbox, balls[0].confidence, 1) if balls else None
                return SimpleNamespace(ball=ball, player=s(player, 0.88, 2), opponent=s(opponent, 0.84, 3),
                                       player_opponent_same=False)

        return Tracker()


def _run(tmp_path, checkpoint, monkeypatch=None, recorder_off=False):
    if recorder_off:
        import live.policy_runner as pr

        monkeypatch.setattr(pr, "detection_records", lambda **kw: [])
    r = AllRig(tmp_path, checkpoint, orientation=FieldOrientation(RIGHT, "blue", True), duration_s=0.0,
               max_frames=0, live_input=False)
    r.runner.config.duration_s = 99.0
    stop_after = 70

    original = r.detector

    def counting_detector(device=0):
        d = original(device)
        inner = d.infer

        def infer(packet):
            if r.n >= stop_after:
                r.runner.session.request_stop("test_done")
            return inner(packet)

        d.infer = infer
        return d

    r.detector = counting_detector
    r.runner.factories.detector = counting_detector
    metrics = r.runner.run()
    return r, metrics


def test_the_recorder_keeps_rejected_detections_that_never_reach_the_tracker(tmp_path, checkpoint):
    r, metrics = _run(tmp_path, checkpoint)
    block = metrics.extra["calibration_inputs"]
    assert block["schema"] == SCHEMA_V3 and block["detection_fields"] == DETECTION_FIELDS
    rows = block["rows"]
    assert len(rows) > 50 and all(len(row) == 17 for row in rows)
    for row in rows:
        assert [d[0] for d in row[16]] == ["ref1", "ref2", "ball", "ball", "car", "car", "goal"]   # all 7, every frame
    rejected_rows = [row for row in rows if any(d[0] == "ball" and d[6] == "overlay_rejected" for d in row[16])]
    assert rejected_rows                                               # the overlay was proven and is recorded
    proven_at = rows.index(rejected_rows[0])
    for inputs in r.tracker_inputs[proven_at + 1:]:                     # ... but never reached the tracker again
        assert ("ball", OVERLAY) not in inputs
    last = rows[-1][16]
    assert {d[7] for d in last} >= {"ball_track", "player", "opponent"}
    assert metrics.extra["ball_filter"]["screen_fixed_objects_learned"] >= 1
    assert r.backend.send_calls == 0 and r.backend.events == []          # zero keys
    json.dumps(block)


def test_the_recorder_does_not_change_the_decision_pipeline(tmp_path, checkpoint, monkeypatch):
    on, m_on = _run(tmp_path / "on", checkpoint)
    off, m_off = _run(tmp_path / "off", checkpoint, monkeypatch, recorder_off=True)
    assert on.tracker_inputs == off.tracker_inputs                       # identical tracker inputs
    # everything except the new column and the capture time (wall clock differs between two runs)
    strip = lambda rows: [row[:1] + row[2:16] for row in rows]
    assert strip(m_on.extra["calibration_inputs"]["rows"]) == strip(m_off.extra["calibration_inputs"]["rows"])
    keys = ("rejected_detections", "static_ambiguous_detections", "screen_fixed_objects", "tracked_ball_suppressed")
    assert {k: m_on.extra["ball_filter"][k] for k in keys} == {k: m_off.extra["ball_filter"][k] for k in keys}
    assert m_on.release_reasons == m_off.release_reasons and m_on.control_applies == m_off.control_applies
    assert all(row[16] == [] for row in m_off.extra["calibration_inputs"]["rows"])
