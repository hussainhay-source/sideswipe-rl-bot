from __future__ import annotations

import math

from live.bridge import SceneCalibration


def test_ref1_only_fallback_uses_accumulated_span():
    cal = SceneCalibration()

    # First frame: both refs present, valid span -> establishes scale sample
    cal.update(
        ball_bbox=(0.0, 0.0, 40.0, 40.0),
        car_bbox=(0.0, 0.0, 10.0, 10.0),
        ref1_box=(0.0, 0.0, 10.0, 10.0),
        ref2_box=(200.0, 0.0, 210.0, 10.0),
    )
    assert cal.ref_identity_ok is True
    assert cal._scale_source == "ref1_ref2_span"
    assert len(cal._scale_samples) == 1
    assert len(cal._ref_scale_samples) == 1
    expected_scale = cal.REF_SPAN_CM / math.hypot(200.0, 0.0)
    assert abs(cal.scale_cm_per_px - expected_scale) < 1e-6
    assert cal.valid is True

    # Second frame: ref1 present, ref2 missing -> ref1-only fallback using
    # accumulated span sample. Calibration must remain valid.
    cal.update(
        ball_bbox=(0.0, 0.0, 40.0, 40.0),
        car_bbox=(0.0, 0.0, 10.0, 10.0),
        ref1_box=(0.0, 0.0, 10.0, 10.0),
        ref2_box=None,
    )
    assert cal.ref_identity_ok is True
    assert cal._scale_source == "ref1_only_fallback"
    assert cal.scale_cm_per_px == expected_scale
    assert cal.valid is True
    assert cal.ref_identity_error == ""
    assert cal.ref_span_px == cal.REF_SPAN_CM / expected_scale


def test_ref1_only_fallback_without_prior_span_uses_mid_range():
    cal = SceneCalibration()
    cal.update(
        ball_bbox=(0.0, 0.0, 40.0, 40.0),
        car_bbox=(0.0, 0.0, 10.0, 10.0),
        ref1_box=(0.0, 0.0, 10.0, 10.0),
        ref2_box=None,
    )
    assert cal.ref_identity_ok is True
    assert cal._scale_source == "ref1_only_fallback"
    # Mid-range span -> scale = REF_SPAN_CM / ((MIN+MAX)/2)
    typical_span = cal.REF_SPAN_CM / (
        (cal.MIN_SCALE_CM_PER_PX + cal.MAX_SCALE_CM_PER_PX) / 2.0
    )
    expected_scale = cal.REF_SPAN_CM / typical_span
    assert abs(cal.scale_cm_per_px - expected_scale) < 1e-6
    assert cal.valid is True


def test_neither_ref_keeps_previous_calibration():
    cal = SceneCalibration()
    # First frame: both refs present -> establishes calibration
    cal.update(
        ball_bbox=(0.0, 0.0, 40.0, 40.0),
        car_bbox=(0.0, 0.0, 10.0, 10.0),
        ref1_box=(0.0, 0.0, 10.0, 10.0),
        ref2_box=(200.0, 0.0, 210.0, 10.0),
    )
    assert cal.valid is True
    scale_before = cal.scale_cm_per_px

    # Second frame: neither ref -> calibration state preserved (not invalidated)
    cal.update(
        ball_bbox=(0.0, 0.0, 40.0, 40.0),
        car_bbox=(0.0, 0.0, 10.0, 10.0),
        ref1_box=None,
        ref2_box=None,
    )
    assert cal.ref_identity_ok is False
    assert cal.ref_identity_error
    assert cal.scale_cm_per_px == scale_before
    assert cal._scale_source == "ref1_ref2_span"