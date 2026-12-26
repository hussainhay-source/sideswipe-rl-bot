"""TEST RUN record v2 (live/test_run_record.py): the tracker's REAL ball status,
the associated YOLO detection, the filter decision - and that only a measured
YOLO ball can ever be position (wall-contact) evidence.  No image data."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "evaluation"))

from live.test_run_record import (  # noqa: E402
    COLUMNS_V1, COLUMNS_V2, SCHEMA_V2, ball_track_columns, is_measured_wall_evidence,
)

BOX = (400.0, 300.0, 472.0, 372.0)


def det(box=BOX, conf=0.91):
    return SimpleNamespace(class_name="ball", bbox=box, confidence=conf)


def snap(status, conf=0.91, tid=4, age=0, box=(401.0, 301.0, 473.0, 373.0)):
    return SimpleNamespace(track_id=tid, status=status, confidence=conf, age_frames=age, bbox=box)


def cols(**kw):
    base = dict(raw_ball=None, suppressed=False, ball_objects=[], filter_status={}, had_track_before=False)
    base.update(kw)
    return dict(zip(COLUMNS_V2[9:], ball_track_columns(**base)))


def test_the_schema_keeps_v1_positions_and_appends_v2():
    assert COLUMNS_V2[:9] == COLUMNS_V1 and len(COLUMNS_V2) == 16 and SCHEMA_V2.endswith(".v2")
    assert COLUMNS_V2[9:] == ["ball_track_id", "ball_track_status", "ball_track_age_frames",
                              "ball_detection_confidence", "ball_box_source", "ball_detection_box", "ball_filter"]


def test_measured_records_the_associated_yolo_detection_exactly():
    c = cols(raw_ball=snap("measured"), ball_objects=[det(conf=0.55, box=(10, 10, 60, 60)), det()],
             filter_status={BOX: "kept"}, had_track_before=True)
    assert c == {"ball_track_id": 4, "ball_track_status": "measured", "ball_track_age_frames": 0,
                 "ball_detection_confidence": 0.91, "ball_box_source": "yolo_detection",
                 "ball_detection_box": list(BOX), "ball_filter": "kept"}


def test_an_ambiguous_association_is_never_guessed():
    c = cols(raw_ball=snap("measured"), ball_objects=[det(), det(box=(600, 300, 672, 372))])  # same confidence
    assert c["ball_track_status"] == "measured" and c["ball_detection_box"] is None
    assert c["ball_detection_confidence"] is None


def test_predicted_is_a_tracker_prediction_without_a_detection():
    c = cols(raw_ball=snap("predicted", age=3), ball_objects=[], had_track_before=True)
    assert c["ball_track_status"] == "predicted" and c["ball_box_source"] == "tracker_prediction"
    assert c["ball_track_age_frames"] == 3 and c["ball_detection_box"] is None and c["ball_detection_confidence"] is None


def test_lost_and_unavailable():
    assert cols(raw_ball=None, had_track_before=True)["ball_track_status"] == "lost"
    assert cols(raw_ball=None, had_track_before=False)["ball_track_status"] == "unavailable"
    assert cols(raw_ball=snap("missing"))["ball_track_status"] == "lost"
    enum_like = SimpleNamespace(value="PREDICTED")
    assert cols(raw_ball=snap(enum_like, age=1))["ball_track_status"] == "predicted"


def test_filter_labels():
    assert cols(raw_ball=snap("predicted", age=1), suppressed=True)["ball_filter"] == "suppressed_overlay_track"
    assert cols(raw_ball=None, filter_status={(1.0, 2.0, 3.0, 4.0): "overlay"})["ball_filter"] == "overlay_rejected"
    assert cols(raw_ball=snap("measured"), ball_objects=[det()], filter_status={BOX: "static"})["ball_filter"] == "static"


def _row(**kw):
    base = [10, 1.5, 974, 548, None, None, 0, None, [401.0, 301.0, 473.0, 373.0]]
    c = dict(ball_track_id=4, ball_track_status="measured", ball_track_age_frames=0, ball_detection_confidence=0.91,
             ball_box_source="yolo_detection", ball_detection_box=list(BOX), ball_filter="kept")
    c.update(kw)
    return base + [c[k] for k in COLUMNS_V2[9:]]


def test_only_a_measured_kept_yolo_ball_inside_the_view_is_wall_evidence():
    assert is_measured_wall_evidence(_row())
    for bad in (dict(ball_track_status="predicted", ball_box_source="tracker_prediction", ball_detection_box=None),
                dict(ball_track_status="lost", ball_box_source="none", ball_detection_box=None),
                dict(ball_track_status="unavailable", ball_box_source="none", ball_detection_box=None),
                dict(ball_track_age_frames=2),
                dict(ball_filter="static"), dict(ball_filter="suppressed_overlay_track"),
                dict(ball_filter="overlay_rejected"), dict(ball_detection_box=None),
                dict(ball_detection_box=[0.0, 300.0, 70.0, 370.0])):          # touches the edge
        assert not is_measured_wall_evidence(_row(**bad)), bad
    assert not is_measured_wall_evidence(_row()[:9])                         # a v1 row has no status


def test_the_replay_uses_recorded_status_for_v2_records():
    import ball_scale_replay as bsr

    rows = [_row(), _row(ball_track_status="predicted", ball_box_source="tracker_prediction",
                         ball_detection_box=None, ball_track_age_frames=1),
            _row(ball_filter="static")]
    rows[1][1], rows[2][1] = 1.6, 1.7
    out, meta = bsr.accepted_stream(rows, gate=True)
    assert meta == {"source": "recorded tracker status (v2)"}
    assert [b for _t, _v, b in out] == [list(BOX), None, None]               # prediction and static never samples
    out2, _ = bsr.accepted_stream(rows, gate=False)
    assert [b for _t, _v, b in out2] == [list(BOX), None, list(BOX)]


# ---------------------------------------------------------------------------
# runner: a TEST RUN records the tracker's real status per frame; zero keys
# ---------------------------------------------------------------------------
from test_calibration_state import CalRig  # noqa: E402
from test_orientation import RIGHT, checkpoint  # noqa: E402,F401
from live.orientation import FieldOrientation  # noqa: E402


class StatusRig(CalRig):
    """Ball detected (conf 0.9) on detector calls 2..10, then none: the tracker
    MEASURES, then PREDICTS (age 1..4), then the track ends."""

    def detector(self, device=0):
        rig = self

        class Detector:
            def infer(self, packet):
                k = rig.n
                player, opponent = rig.boxes()
                objs = [SimpleNamespace(class_name="ref1", bbox=(100.0, 200.0, 160.0, 260.0), confidence=0.9),
                        SimpleNamespace(class_name="ref2", bbox=(258.0, 200.0, 318.0, 260.0), confidence=0.9),
                        SimpleNamespace(class_name="car", bbox=player, confidence=0.9),
                        SimpleNamespace(class_name="car", bbox=opponent, confidence=0.9)]
                if 2 <= k <= 10:
                    objs.append(SimpleNamespace(class_name="ball", bbox=(300.0 + 8 * k, 200.0, 372.0 + 8 * k, 272.0),
                                                confidence=0.9))
                return SimpleNamespace(objects=objs)

        return Detector()

    def tracker(self, width, height, tracker_core_path=None):
        rig = self

        class Tracker:
            last = None
            age = 0

            def update(self, vision):
                balls = [o for o in vision.objects if o.class_name == "ball"]
                if balls:
                    Tracker.last, Tracker.age = balls[0].bbox, 0
                    ball = SimpleNamespace(track_id=7, status="measured", confidence=balls[0].confidence,
                                           age_frames=0, bbox=balls[0].bbox, present=True,
                                           center_px=((balls[0].bbox[0] + balls[0].bbox[2]) / 2, 236.0))
                elif Tracker.last is not None and Tracker.age < 4:
                    Tracker.age += 1
                    ball = SimpleNamespace(track_id=7, status="predicted", confidence=0.9, age_frames=Tracker.age,
                                           bbox=Tracker.last, present=True, center_px=(400.0, 236.0))
                else:
                    Tracker.last, ball = None, None
                player, opponent = rig.boxes()

                def s(b, tid):
                    return SimpleNamespace(present=True, bbox=b, center_px=((b[0] + b[2]) / 2, (b[1] + b[3]) / 2),
                                           status="measured", age_frames=0, hits=5, track_id=tid)

                return SimpleNamespace(ball=ball, player=s(player, 2), opponent=s(opponent, 3),
                                       player_opponent_same=False)

        return Tracker()


def test_a_test_run_records_each_real_track_status_and_sends_no_key(tmp_path, checkpoint):
    r = StatusRig(tmp_path, checkpoint, orientation=FieldOrientation(RIGHT, "blue", True), duration_s=0.8,
                  max_frames=0, live_input=False)
    metrics = r.runner.run()
    block = metrics.extra["calibration_inputs"]
    from live.test_run_record import COLUMNS_V3, SCHEMA_V3

    assert block["schema"] == SCHEMA_V3 and block["columns"] == COLUMNS_V3 and block["columns"][:16] == COLUMNS_V2
    rows = block["rows"]
    assert len(rows) >= 18 and all(len(row) == 17 for row in rows)   # v2's 16 columns + detections
    statuses = [row[10] for row in rows]
    first_measured = statuses.index("measured")
    seq = statuses[first_measured:first_measured + 15]
    assert seq[:9] == ["measured"] * 9
    assert seq[9:13] == ["predicted"] * 4 and [row[11] for row in rows[first_measured + 9:first_measured + 13]] == [1, 2, 3, 4]
    assert seq[13] == "lost" and seq[14] == "unavailable"
    for row in rows:
        if row[10] == "measured":
            assert row[13] == "yolo_detection" and row[14] is not None and row[12] == 0.9 and row[9] == 7
        else:
            assert row[14] is None and row[12] is None
            assert not is_measured_wall_evidence(row)
    assert sum(1 for row in rows if is_measured_wall_evidence(row)) == 9
    assert r.backend.send_calls == 0 and r.backend.events == []           # zero keys
    json.dumps(block)                                                       # numbers / short labels only
