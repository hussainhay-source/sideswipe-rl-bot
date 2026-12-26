"""The false-ball / overlay filter (live/ball_filter.py): fix A + the overlay fix.

Regression data: the TEST RUN recording 2026-12-05 18:18:45 (read only).
The recording holds the tracker's box; tracker predictions (an identical box,
or a moved box with an identical size) are not detections and are excluded
(evaluation/ball_scale_replay.is_measurement).  Labels for SCORING only (the
filter never sees them):
  overlay_column  < 60 px within 6 px of x = 901 (the right-edge indicator), any y
  genuine         >= 60 px
  unknown_small   < 60 px elsewhere (not classifiable from this data)
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "evaluation"))

from live.ball_filter import ScreenFixedBallFilter, ScreenFixedBallLimits  # noqa: E402

RECORDING = ROOT / "live_artifacts" / "launcher_runs" / "run_20261205-181845_test.json"


def _pinned(b):
    return abs((b[0] + b[2]) / 2 - 901) < 4 and abs((b[1] + b[3]) / 2 - 274.3) < 4


@pytest.fixture(scope="module")
def rows():
    if not RECORDING.is_file():
        pytest.skip("the regression recording is not present")
    data = json.loads(RECORDING.read_text(encoding="utf-8"))
    return [r for r in data["metrics"]["extra"]["calibration_inputs"]["rows"] if r[1] is not None]


# ---------------------------------------------------------------------------
# the recording
# ---------------------------------------------------------------------------
def test_the_recording_holds_the_3284_suspected_frames(rows):
    assert sum(1 for r in rows if r[8] and _pinned(r[8])) == 3284
    assert len(rows) == 7069


def test_overlays_rejected_genuine_never_rejected_unknown_never_forced(rows):
    import overlay_investigation as oi

    out = oi.score(rows)
    t = out["by_label"]
    # overlay column: 2,406 detections -> 2,312 rejected (96.1 %), 74 static, 20 missed
    assert t["overlay_column"] == {"overlay": 2312, "static": 74, "usable": 20}
    # the real ball is never rejected; at rest (kickoff) it is static = no calibration sample
    assert t["genuine"] == {"usable": 1830, "static": 562}
    # unknown small objects are never rejected (not classifiable); the limitation
    # is that 289 of them stay usable samples
    assert t["unknown_small"] == {"usable": 289, "static": 47}
    assert out["filter"]["screen_fixed_objects_learned"] == 1
    fx, _fy, fs = out["filter"]["screen_fixed_objects"][0]
    assert abs(fx - 901) < 2 and abs(fs - 50) < 2
    assert 8.0 < out["first_overlay_proof_s"] < 9.5
    assert out["incorrect_usable_samples"] == 309


@pytest.mark.parametrize("min_frames, min_pan, expected", [
    (20, 60.0, 100), (25, 80.0, 12),                      # too loose: the measured boundary
    (30, 60.0, 0), (30, 80.0, 0), (40, 80.0, 0), (40, 120.0, 0)])
def test_genuine_false_rejections_across_settings(rows, min_frames, min_pan, expected):
    from ball_scale_replay import is_measurement

    f = ScreenFixedBallFilter(ScreenFixedBallLimits(min_frames=min_frames, min_pan_px=min_pan))
    prev = None
    genuine_rejected = 0
    for r in rows:
        b = r[8]
        det = b if is_measurement(b, prev) else None
        prev = b
        keep = f.classify(t=r[1], viewport=(r[2], r[3]), ball_boxes=[det] if det else [],
                          ref1_boxes=[r[4]] if r[4] else [])
        if det and not keep[0] and 0.5 * ((det[2] - det[0]) + (det[3] - det[1])) >= 60:
            genuine_rejected += 1
    assert genuine_rejected == expected


# ---------------------------------------------------------------------------
# the rule (synthetic)
# ---------------------------------------------------------------------------
REF_Y = (100.0, 160.0)


def _ref1(x):
    return (x - 60.0, REF_Y[0], x + 60.0, REF_Y[1])


def _ball(cx, cy, d):
    return (cx - d / 2, cy - d / 2, cx + d / 2, cy + d / 2)


def _feed(f, frames):
    return [f.classify(t=i * 0.03, viewport=(974, 548), ball_boxes=b, ref1_boxes=r)[0] if b else None
            for i, (b, r) in enumerate(frames)]


def test_a_still_ball_with_a_still_camera_is_kept():
    f = ScreenFixedBallFilter()
    out = _feed(f, [([_ball(500, 300, 74)], [_ref1(400)]) for _ in range(300)])
    assert all(out) and not f.fixed


def test_a_world_fixed_ball_moves_with_the_pan_and_is_kept():
    f = ScreenFixedBallFilter()
    out = _feed(f, [([_ball(500 + 3 * i, 300, 74)], [_ref1(400 + 3 * i)]) for i in range(150)])
    assert all(out) and not f.fixed


def test_a_camera_followed_ball_briefly_still_on_screen_is_kept():
    # measured worst case for the real ball: <= 18 frames within 3 px while ref1 panned ~40 px
    f = ScreenFixedBallFilter()
    frames = [([_ball(500, 300, 74)], [_ref1(400 + 2.5 * i)]) for i in range(18)]
    frames += [([_ball(560 + 4 * i, 300, 74)], [_ref1(445)]) for i in range(10)]
    assert all(_feed(f, frames)) and not f.fixed


def test_a_screen_fixed_object_is_proven_by_the_pan_and_then_remembered():
    f = ScreenFixedBallFilter()
    pan = [([_ball(901, 274, 50)], [_ref1(300 + 4 * i)]) for i in range(50)]
    out = _feed(f, pan)
    assert all(out[:39]) and out[39] is False and not any(out[39:])   # proof at detection 40 (pan >= 80 px)
    still = _feed(f, [([_ball(901, 274, 50)], [_ref1(460)]) for _ in range(20)])
    assert not any(still)                                  # remembered: rejected without new pan
    real_there = _feed(f, [([_ball(901, 274, 74)], [_ref1(460)])])
    assert real_there == [True]                            # a real ball of another size passing by is kept


def test_no_pan_evidence_without_an_identified_ref1():
    f = ScreenFixedBallFilter()
    out = _feed(f, [([_ball(901, 274, 50)], []) for _ in range(100)])
    out += _feed(f, [([_ball(901, 274, 50)], [_ref1(300), _ref1(600)]) for _ in range(100)])  # ambiguous ref1
    assert all(out) and not f.fixed


def test_a_viewport_change_forgets_the_proven_object():
    f = ScreenFixedBallFilter()
    _feed(f, [([_ball(901, 274, 50)], [_ref1(300 + 4 * i)]) for i in range(40)])
    assert f.fixed
    assert f.classify(t=99.0, viewport=(1000, 560), ball_boxes=[_ball(901, 274, 50)], ref1_boxes=[]) == [True]
    assert not f.fixed and f.resets == 1


@pytest.fixture
def bsc_types(monkeypatch):
    sys.path.append(str(Path(__file__).resolve().parents[2] / "bluestacks-connection"))
    from bsc import types

    return types


def test_filter_vision_on_the_real_vision_types(bsc_types):
    T = bsc_types
    f = ScreenFixedBallFilter()
    for i in range(40):
        vf = T.VisionFrame(frame_index=i, timestamp_s=i * 0.03, frame_width=974, frame_height=548,
                           objects=(T.VisionObject(0, "ball", 0.9, _ball(901, 274, 50)),
                                    T.VisionObject(11, "ref1", 0.9, _ref1(300 + 4 * i)),
                                    T.VisionObject(4, "car", 0.9, (600, 320, 660, 350))),
                           inference_ms=1.0, model_path="x")
        out = f.filter_vision(vf)
    assert [o.class_name for o in vf.objects] == ["ball", "ref1", "car"]          # original untouched
    assert [o.class_name for o in out.objects] == ["ref1", "car"]                 # only the ball removed
    assert out.frame_index == 39 and dataclasses.is_dataclass(out)


def test_filter_tracking_drops_a_coasting_false_ball():
    f = ScreenFixedBallFilter()
    _feed(f, [([_ball(901, 274, 50)], [_ref1(300 + 4 * i)]) for i in range(40)])
    false = SimpleNamespace(ball=SimpleNamespace(bbox=_ball(901.5, 274.5, 50), present=True), player="p")
    real = SimpleNamespace(ball=SimpleNamespace(bbox=_ball(500, 300, 74), present=True), player="p")
    assert f.filter_tracking(false).ball is None and f.filter_tracking(false).player == "p"
    assert f.filter_tracking(real) is real
    assert f.suppressed_tracked == 2


# ---------------------------------------------------------------------------
# runner: a rejected detection never reaches tracking / the observation
# ---------------------------------------------------------------------------
from test_calibration_state import CalRig  # noqa: E402
from test_orientation import RIGHT, checkpoint  # noqa: E402,F401
from live.orientation import FieldOrientation  # noqa: E402


class PanRig(CalRig):
    """The camera pans (ref1/ref2 move 4 px per frame); the detector also sees
    a screen-fixed 50 px "ball"; the tracker takes its ball from the
    detections it is given (optionally coasting the last one)."""

    coast = False

    def detector(self, device=0):
        rig = self

        class Detector:
            def infer(self, packet):
                k = rig.n
                ref1 = (100.0 + 4 * k, 200.0, 160.0 + 4 * k, 260.0)
                ref2 = (258.0 + 4 * k, 200.0, 318.0 + 4 * k, 260.0)
                player, opponent = rig.boxes()
                objs = [("ref1", ref1), ("ref2", ref2), ("ball", _ball(901, 274, 50)),
                        ("car", player), ("car", opponent)]
                return SimpleNamespace(objects=[SimpleNamespace(class_name=n, bbox=b) for n, b in objs])

        return Detector()

    def tracker(self, width, height, tracker_core_path=None):
        rig = self

        class Tracker:
            last = None

            def update(self, vision):
                balls = [o.bbox for o in vision.objects if o.class_name == "ball"]
                if balls:
                    Tracker.last = balls[0]
                box = balls[0] if balls else (Tracker.last if rig.coast else None)
                player, opponent = rig.boxes()

                def snap(b, tid):
                    return SimpleNamespace(present=True, bbox=b, center_px=((b[0] + b[2]) / 2, (b[1] + b[3]) / 2),
                                           status="measured", age_frames=0, hits=5, track_id=tid)

                return SimpleNamespace(ball=snap(box, 1) if box else None, player=snap(player, 2),
                                       opponent=snap(opponent, 3), player_opponent_same=False)

        return Tracker()


@pytest.mark.parametrize("coast", [False, True])
def test_the_runner_keeps_the_false_ball_out_of_tracking(tmp_path, checkpoint, coast):
    r = PanRig(tmp_path, checkpoint, orientation=FieldOrientation(RIGHT, "blue", True), duration_s=2.0,
               max_frames=0, live_input=False)
    r.coast = coast
    metrics = r.runner.run()
    bf = metrics.extra["ball_filter"]
    assert bf["screen_fixed_objects_learned"] == 1
    rows = metrics.extra["calibration_inputs"]["rows"]
    assert len(rows) > 50
    # the tracked ball (what the bridge / policy would get) after the proof
    after = [row[8] for row in rows[40:]]
    assert all(b is None for b in after), after[:3]
    if coast:
        assert bf["tracked_ball_suppressed"] > 0
    assert r.backend.send_calls == 0


# ---------------------------------------------------------------------------
# the overlay fix: columns, static ambiguity, tracker predictions
# ---------------------------------------------------------------------------
def test_an_overlay_sliding_vertically_in_one_column_is_proven_and_remembered():
    f = ScreenFixedBallFilter()
    out = _feed(f, [([_ball(901, 60 + 10 * i, 50)], [_ref1(300 + 4 * i)]) for i in range(45)])
    assert all(out[:39]) and not any(out[39:])
    assert _feed(f, [([_ball(901, 470, 50)], [_ref1(460)])]) == [False]   # any height, camera still
    assert _feed(f, [([_ball(901, 300, 74)], [_ref1(460)])]) == [True]    # a real ball (other size) kept


def test_a_ball_at_rest_is_kept_but_is_never_a_calibration_sample():
    f = ScreenFixedBallFilter()
    usable = []
    for i in range(60):
        b = _ball(381, 314, 75)
        assert f.classify(t=i * 0.03, viewport=(974, 548), ball_boxes=[b], ref1_boxes=[_ref1(455)]) == [True]
        usable.append(f.sample_usable(SimpleNamespace(bbox=b, status="measured"))[0])
    assert usable[:4] == [True] * 4 and not any(usable[4:])               # static after 5 detections
    assert f.sample_usable(SimpleNamespace(bbox=_ball(381, 314, 75), status="measured")) == (False, "static_ambiguous")
    assert not f.fixed                                                    # never rejected


def test_a_moving_ball_stays_usable_and_predictions_never_are():
    f = ScreenFixedBallFilter()
    for i in range(60):
        b = _ball(200 + 7 * i, 300, 72)
        f.classify(t=i * 0.03, viewport=(974, 548), ball_boxes=[b], ref1_boxes=[_ref1(400 + 3 * i)])
        assert f.sample_usable(SimpleNamespace(bbox=b, status="measured")) == (True, "usable")
    assert f.sample_usable(SimpleNamespace(bbox=b, status="predicted")) == (False, "not_measured")
    assert f.sample_usable(None) == (False, "no_ball")


def test_a_predicted_false_track_is_dropped_even_after_it_drifts_away():
    f = ScreenFixedBallFilter()
    _feed(f, [([_ball(901, 274, 50)], [_ref1(300 + 4 * i)]) for i in range(40)])
    on_spot = SimpleNamespace(ball=SimpleNamespace(bbox=_ball(901, 274, 50), track_id=7, status="predicted"))
    drifted = SimpleNamespace(ball=SimpleNamespace(bbox=_ball(700, 500, 50), track_id=7, status="predicted"))
    remeasured = SimpleNamespace(ball=SimpleNamespace(bbox=_ball(500, 300, 74), track_id=7, status="measured"))
    assert f.filter_tracking(on_spot).ball is None
    assert f.filter_tracking(drifted).ball is None            # extrapolated away: still the false track
    assert f.filter_tracking(remeasured) is remeasured         # re-measured elsewhere: released
    assert f.filter_tracking(drifted) is drifted               # ... and no longer suppressed
