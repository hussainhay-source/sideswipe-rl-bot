from __future__ import annotations

from live.bridge import SceneCalibration
from live.policy_runner import LiveMatchMetrics, LiveMatchRunner


def test_scale_source_samples_are_separate_without_changing_math(monkeypatch):
    cal = SceneCalibration()
    # First a provisional ball fallback sample, then ref1->ref2 span.
    cal.update(ball_bbox=(0.0, 0.0, 40.0, 40.0), car_bbox=(0.0, 0.0, 10.0, 10.0))
    cal.update(
        ball_bbox=(0.0, 0.0, 40.0, 40.0),
        car_bbox=(0.0, 0.0, 10.0, 10.0),
        ref1_box=(0.0, 0.0, 10.0, 10.0),
        ref2_box=(200.0, 0.0, 210.0, 10.0),
    )
    summary = cal.summary()
    assert summary["scale_samples_count"] == 2
    assert summary["ref_scale_samples_count"] == 1
    assert summary["fallback_scale_samples_count"] == 1
    # Source accounting is separated; no calibration-logic replacement asserted.
    assert summary["scale_source"] == "ref1_ref2_span"
    assert cal.scale_cm_per_px > 0.0


def test_vision_loss_events_counter(monkeypatch):
    monkeypatch.setattr("bsc.winfocus.emergency_release", lambda *a, **k: None, raising=False)
    runner = LiveMatchRunner.__new__(LiveMatchRunner)
    runner.metrics = LiveMatchMetrics()
    runner._release("vision_lost", object(), None)
    runner._release("capture_none", object(), None)
    runner._release("match_ended", object(), None)
    runner._release("calibration_invalid", object(), None)
    assert runner.metrics.vision_loss_events == 3
    assert runner.metrics.release_count == 4


def test_calibration_summary_contains_trace_fields():
    cal = SceneCalibration()
    summary = cal.summary()
    for key in (
        "scale_samples_count",
        "ref_scale_samples_count",
        "fallback_scale_samples_count",
        "have_origin",
        "have_ground",
        "invalid_reason",
    ):
        assert key in summary
