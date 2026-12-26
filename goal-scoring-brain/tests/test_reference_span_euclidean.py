from __future__ import annotations

import math

from live.audit.trace_calibration import _span
from live.bridge import SceneCalibration


def test_ref_span_is_euclidean_not_horizontal_only():
    ref1 = [0.0, 0.0, 10.0, 10.0]
    ref2 = [200.0, 100.0, 210.0, 110.0]
    cal = SceneCalibration()
    cal.update(
        ball_bbox=(0.0, 0.0, 40.0, 40.0),
        car_bbox=(0.0, 0.0, 10.0, 10.0),
        ref1_box=tuple(ref1),
        ref2_box=tuple(ref2),
    )
    expected = math.hypot(200.0, 100.0)
    assert math.isclose(cal.ref_span_px, expected, rel_tol=1e-9)
    assert cal.ref_span_px > abs((ref2[0] + ref2[2]) / 2.0 - (ref1[0] + ref1[2]) / 2.0)
    assert cal.origin_x_px == 5.0
    assert cal._scale_source == "ref1_ref2_span"
    assert cal.ref_identity_ok is True
    assert math.isclose(cal.scale_cm_per_px, cal.REF_SPAN_CM / expected, rel_tol=1e-9)
    assert cal.MIN_SCALE_CM_PER_PX <= cal.scale_cm_per_px <= cal.MAX_SCALE_CM_PER_PX
    assert cal.summary()["ref_scale_samples_count"] == 1
    # No weakened thresholds; `_ref_scale_samples` separate output preserved.
    assert cal.MIN_SCALE_CM_PER_PX == 2.2
    assert cal.MAX_SCALE_CM_PER_PX == 9.0


def test_trace_span_matches_euclidean_ref_centres():
    ref1 = [[0.0, 0.0, 10.0, 10.0]]
    ref2 = [[200.0, 100.0, 210.0, 110.0]]
    assert _span(ref1, ref2) == round(math.hypot(200.0, 100.0), 4)
