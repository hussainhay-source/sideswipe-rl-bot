"""The floor-edge vertical source of the S.C. Field calibration (GSB-VERTICAL-REFERENCE.md)."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from live.approval_workflow import CALIBRATION_OVERRIDES, DECISIONS  # noqa: E402
from live.scfield_calibration import ScFieldCalibrationParams  # noqa: E402


def _params(**over):
    from evaluation.sim_fidelity import load_approved_params

    p, _raw = load_approved_params()
    return dataclasses.replace(p, **over)


def test_floor_edge_params_are_optional_but_paired():
    p = _params(floor_edge_a_per_d=None, floor_edge_b_px=None)
    assert p.problems() == []
    assert "floor_edge:set_both_or_neither" in _params(floor_edge_a_per_d=2.0, floor_edge_b_px=None).problems()
    assert _params(floor_edge_a_per_d=2.783, floor_edge_b_px=-93.4).problems() == []


def test_old_approval_files_still_load():
    data = _params(floor_edge_a_per_d=None, floor_edge_b_px=None).to_dict()
    assert "floor_edge_a_per_d" not in data          # unset optional values are not written
    obj, problems = ScFieldCalibrationParams.from_dict(data)
    assert obj is not None and problems == [] and obj.floor_edge_a_per_d is None


def test_the_approval_screen_proposes_the_floor_edge_and_the_operator_ground_value():
    # GSB-LIVE-CALIBRATION-SCALE.md: both moved by the same -0.08 diameters (were 2.783 / 2.34)
    assert CALIBRATION_OVERRIDES["floor_edge_a_per_d"][0] == 2.703
    assert CALIBRATION_OVERRIDES["goal_bottom_z_diam"][0] == 2.26
    assert DECISIONS["floor_edge_b_px"]["decision"] == "CHANGE"


def _horizontal_only_frame():
    """A replayed record frame that has no vertical reference."""
    from evaluation import sim_fidelity as sf
    from live.scfield_calibration import ScFieldCalibration, ScState

    ci = sf.load_record(sf.SCFIELD_RECORD)
    return ci, ScFieldCalibration, ScState, sf


def test_floor_edge_turns_horizontal_only_into_verified():
    ci, ScFieldCalibration, ScState, sf = _horizontal_only_frame()
    off = ScFieldCalibration(_params(floor_edge_a_per_d=None, floor_edge_b_px=None), approved=True)
    on = ScFieldCalibration(_params(floor_edge_a_per_d=2.783, floor_edge_b_px=-93.419), approved=True)
    rescued = 0
    for r in ci["rows"][:2000]:
        dets = r[16] if len(r) > 16 else None
        vp = (int(r[2]), int(r[3]))
        for cal in (off, on):
            cal.begin_frame(frame_index=int(r[0]), timestamp_s=float(r[1]), viewport=vp)
            cal.update(detections=dets, floor_edge_px=300.0)
        if off.state == ScState.HORIZONTAL_ONLY:
            assert on.state == ScState.VERIFIED
            assert on.summary()["ground_source"] == "floor_edge"
            rescued += 1
        elif off.state == ScState.VERIFIED:
            assert on.state == ScState.VERIFIED       # goal frames are unchanged
    assert rescued > 0
