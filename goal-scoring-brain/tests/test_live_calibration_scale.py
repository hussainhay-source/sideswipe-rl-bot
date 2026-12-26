"""Per-axis scale of the S.C. Field live calibration (GSB-LIVE-CALIBRATION-SCALE.md).

* the new values are optional and paired; without them (the current approved
  file) the calibration is bit-identical to the old landmark model;
* with the proposed values every recorded frame is rescaled exactly
  (x * 262 / 285.98, y * 306 / 285.98 - 0.08 * 306) and the states are unchanged;
* the measured contact anchors (walls, floor, ceiling) land on the
  physics.json geometry;
* the approval screen proposes the values (CHANGE) and an approval record with
  them loads; kickoff orientation evidence and the goal-entry gate still work.
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from live import approval_workflow as aw  # noqa: E402
from live import approved_values as av  # noqa: E402
from live.orientation import car_goal_area_side, goal_direction_check  # noqa: E402
from live.scfield_calibration import ScFieldCalibration, ScFieldCalibrationParams, ScState  # noqa: E402

A, B, C = 2129.4575, 2638.167, 2683.4106          # physics.json basic: goal line, goal back, ceiling
D_OLD = A / 7.4461                                # the old landmark scale (cm per ball diameter)
X_CM, Z_CM, DZ = 262.0, 306.0, -0.08              # the proposal


#: the values the operator approved before the per-axis scale (2026-12-10 04:06)
OLD_GOAL_BOTTOM, OLD_FLOOR_A = 2.34, 2.783


def _approved():
    """The OLD approved calibration (before the operator approved the per-axis
    scale at 2026-12-10 13:19): the current file with the scale removed and the
    two shifted values restored.  The tests compare old vs proposed with it."""
    from evaluation.sim_fidelity import load_approved_params

    p, _raw = load_approved_params()
    return dataclasses.replace(p, x_cm_per_diam=None, z_cm_per_diam=None,
                               goal_bottom_z_diam=OLD_GOAL_BOTTOM, floor_edge_a_per_d=OLD_FLOOR_A)


def test_the_operator_approved_the_proposal():
    """live/approved_runtime_values.json now holds exactly the proposed values."""
    from evaluation.sim_fidelity import load_approved_params

    now, _raw = load_approved_params()
    assert now == _proposed()


def _proposed(p=None):
    p = p or _approved()
    return dataclasses.replace(p, x_cm_per_diam=X_CM, z_cm_per_diam=Z_CM,
                               goal_bottom_z_diam=round(p.goal_bottom_z_diam + DZ, 3),
                               floor_edge_a_per_d=round(p.floor_edge_a_per_d + DZ, 3))


def _record_rows(n=1500):
    from evaluation import sim_fidelity as sf

    if not sf.SCFIELD_RECORD.is_file():
        pytest.skip("S.C. Field record not present")
    return sf.load_record(sf.SCFIELD_RECORD)["rows"][:n]


def _step(cal, r):
    dets = r[16] if len(r) > 16 else None
    cal.begin_frame(frame_index=int(r[0]), timestamp_s=float(r[1]), viewport=(int(r[2]), int(r[3])))
    cal.update(detections=dets, floor_edge_px=300.0)
    return dets


# ---------------------------------------------------------------------------
def test_axis_scales_are_optional_and_paired():
    p = _approved()
    assert p.x_cm_per_diam is None and p.z_cm_per_diam is None        # the current approved file
    assert p.problems() == []
    assert "x_cm_per_diam" not in p.to_dict() and "z_cm_per_diam" not in p.to_dict()
    assert "axis_scale:set_both_or_neither" in dataclasses.replace(p, x_cm_per_diam=262.0).problems()
    assert "z_cm_per_diam:must_be_positive" in dataclasses.replace(p, x_cm_per_diam=262.0,
                                                                   z_cm_per_diam=-1.0).problems()
    q = _proposed(p)
    assert q.problems() == []
    obj, problems = ScFieldCalibrationParams.from_dict(json.loads(json.dumps(q.to_dict())))
    assert problems == [] and obj == q


def test_current_approved_values_keep_the_old_landmark_model_exactly():
    old = ScFieldCalibration(_approved(), approved=True)
    p = old.params
    d_leg = old.spec.half_width_cm / (0.5 * (p.goal_right_x_diam - p.goal_left_x_diam))
    verified = 0
    for r in _record_rows():
        _step(old, r)
        if not old.valid:
            continue
        verified += 1
        t = old._t
        assert old.summary()["axis_scale"] == "goal_landmarks"
        assert old.cm_per_diameter == d_leg
        assert old.scale_cm_per_px == d_leg / t["d"]
        for u, v in ((100.0, 200.0), (480.0, 410.0), (900.0, 90.0)):
            x, y = old.to_cm(u, v)
            assert x == (old._x_diam(u) - t["mid"]) * d_leg
            assert y == (t["ground"] - v) / t["d"] * d_leg
    assert verified > 100


def test_proposed_values_rescale_every_frame_exactly_and_keep_the_states():
    old = ScFieldCalibration(_approved(), approved=True)
    new = ScFieldCalibration(_proposed(), approved=True)
    assert new.approved and new.config_problems == []
    kx, kz = X_CM / D_OLD, Z_CM / D_OLD
    verified = horizontal = 0
    for r in _record_rows():
        _step(old, r)
        _step(new, r)
        assert new.state == old.state                       # gates work in diameters: unchanged
        if old.state in (ScState.VERIFIED, ScState.HORIZONTAL_ONLY):
            horizontal += 1
            assert new.world_x_cm(480.0) == pytest.approx(old.world_x_cm(480.0) * kx, abs=1e-6)
            assert new.cm_per_diameter == X_CM
        if old.valid:
            verified += 1
            for u, v in ((100.0, 200.0), (480.0, 410.0), (900.0, 90.0)):
                (x0, y0), (x1, y1) = old.to_cm(u, v), new.to_cm(u, v)
                assert x1 == pytest.approx(x0 * kx, abs=1e-6)
                assert y1 == pytest.approx(y0 * kz + DZ * Z_CM, abs=1e-6)
            assert new.scale_cm_per_px == pytest.approx(Z_CM / new._t["d"])     # vertical (grounded test)
            assert new.summary()["axis_scale"] == "per_axis"
    assert verified > 100 and horizontal >= verified


#: the measured contact anchors (live cm with the approved values -> geometry cm),
#: GSB-LIVE-CALIBRATION-SCALE.md section 2
ANCHORS = [
    ("car centre on the end wall (probes)", "x", 2267.2, A - 30.0),
    ("opponent car on the end walls", "x", 2312.1, A - 30.0),
    ("own car on the end walls", "x", 2241.4, A - 30.0),
    ("ball against the end wall", "x", 2194.0, A - 150.0),
    ("own car at rest on the floor", "y", 55.9, 30.0),
    ("opponent car at rest on the floor", "y", 54.3, 30.0),
    ("ball at rest on the floor", "y", 162.7, 150.0),
    ("ball touching the ceiling", "y", 2394.6, C - 150.0),
    ("own car on the ceiling", "y", 2474.0, C - 30.0),
]


def test_measured_anchors_land_on_the_physics_geometry():
    """Each anchor is placed in a real VERIFIED frame at the pixel where the old
    calibration read it; the corrected calibration must read the geometry."""
    old = ScFieldCalibration(_approved(), approved=True)
    new = ScFieldCalibration(_proposed(), approved=True)
    checked = 0
    for r in _record_rows():
        _step(old, r)
        _step(new, r)
        if not old.valid or old._t.get("ground_source") != "goal":
            continue
        t = old._t
        before, after = [], []
        for _name, axis, reading, geometry in ANCHORS:
            if axis == "x":
                u = old.origin_x_px + reading / t["D_cm"] * t["d"]     # the pixel the old model read as `reading`
                assert old.world_x_cm(u) == pytest.approx(reading, abs=1e-6)
                got = new.world_x_cm(u)
            else:
                v = t["ground"] - reading / t["D_z_cm"] * t["d"]
                assert old.to_cm(0.0, v)[1] == pytest.approx(reading, abs=1e-6)
                got = new.to_cm(0.0, v)[1]
            before.append(reading - geometry)
            after.append(got - geometry)
            assert abs(got - geometry) <= 50.0, (_name, got, geometry)
        rms_b = math.sqrt(sum(e * e for e in before) / len(before))
        rms_a = math.sqrt(sum(e * e for e in after) / len(after))
        assert rms_b > 120.0 and rms_a < 30.0 and rms_a < rms_b / 4
        checked += 1
        if checked >= 25:
            break
    assert checked >= 25


def test_wall_and_ceiling_contacts_in_geometry_terms():
    """The plain numbers: x read ~9 % wide and y ~6-9 % short before; after the
    change the end wall and the ceiling are where physics.json puts them."""
    kx, kz, off = X_CM / D_OLD, Z_CM / D_OLD, DZ * Z_CM
    car_wall, ball_wall = 2267.2 * kx, 2194.0 * kx
    assert abs(car_wall - (A - 30.0)) < 30.0 and abs(ball_wall - (A - 150.0)) < 40.0
    assert car_wall < A < 2267.2                    # before: the car centre on the wall read beyond the goal line
    ball_ceiling = 2394.6 * kz + off
    assert abs(ball_ceiling - (C - 150.0)) < 15.0
    floor = 162.7 * kz + off
    span = ball_ceiling - floor
    assert span == pytest.approx((C - 150.0) - 150.0, rel=0.01)


# ---------------------------------------------------------------------------
def test_the_approval_screen_proposes_the_axis_scales():
    assert aw.CALIBRATION_OVERRIDES["x_cm_per_diam"][0] == X_CM
    assert aw.CALIBRATION_OVERRIDES["z_cm_per_diam"][0] == Z_CM
    for name in ("x_cm_per_diam", "z_cm_per_diam", "goal_bottom_z_diam", "floor_edge_a_per_d"):
        assert aw.DECISIONS[name]["decision"] == "CHANGE"
        assert "GSB-LIVE-CALIBRATION-SCALE.md" in aw.DECISIONS[name]["reason"]
    p = _approved()
    assert aw.CALIBRATION_OVERRIDES["goal_bottom_z_diam"][0] == pytest.approx(p.goal_bottom_z_diam + DZ)
    assert aw.CALIBRATION_OVERRIDES["floor_edge_a_per_d"][0] == pytest.approx(p.floor_edge_a_per_d + DZ)


def test_an_approval_with_the_proposal_loads_and_so_does_one_without(tmp_path):
    p = aw.build_proposals()
    if not p.measured:
        pytest.skip("no measurement available for the approval screen")
    items = {i.name: i for i in p.items if i.group == "S.C. Field calibration"}
    assert items["x_cm_per_diam"].proposed == X_CM and items["z_cm_per_diam"].proposed == Z_CM
    assert p.unresolved == []
    record, problems = aw.approval_record(p, {})
    assert problems == []
    assert record["scfield_calibration"]["x_cm_per_diam"] == X_CM
    assert record["scfield_calibration"]["z_cm_per_diam"] == Z_CM
    target = tmp_path / "approved.json"                     # a temporary file only
    ok, problems, _ = av.write_operator_approval(record, target)
    assert ok, problems
    loaded = av.load_approved_values(target)
    assert loaded.ok and loaded.scfield_calibration.x_cm_per_diam == X_CM
    # the operator may clear both axis scales: the old landmark model, nothing written
    edited = {("S.C. Field calibration", "x_cm_per_diam"): "", ("S.C. Field calibration", "z_cm_per_diam"): ""}
    record2, problems = aw.approval_record(p, edited)
    assert problems == [] and "x_cm_per_diam" not in record2["scfield_calibration"]
    # ... but not only one of them
    bad, problems = aw.approval_record(p, {("S.C. Field calibration", "z_cm_per_diam"): ""})
    assert bad is None and any("axis_scale:set_both_or_neither" in x for x in problems)


def test_kickoff_orientation_and_goal_entry_gate_with_the_corrected_scale():
    kx = X_CM / D_OLD
    # kickoff evidence uses only the signs of the car / opponent x: a positive scale keeps them
    for car_x, opp_x in ((944.0, -950.0), (1892.0, -1894.0)):
        assert math.copysign(1, car_x * kx) == math.copysign(1, car_x)
        assert math.copysign(1, opp_x * kx) == math.copysign(1, opp_x)
    geometry = {"half_width_cm": A, "goal_back_cm": B,
                "goal_centres": {"orange": (2566.16, 374.0), "blue": (-2566.16, 374.0)}}
    # a car centre on the end wall: before it read 2267 (beyond the goal line -> "inside the goal area");
    # corrected it reads ~2077, on the field side of the goal line, as in the simulator (a - 30)
    before = car_goal_area_side({"car_cm": (2267.2, 900.0)}, geometry, defended_sign=1, sim_role="orange")
    after = car_goal_area_side({"car_cm": (2267.2 * kx, 900.0)}, geometry, defended_sign=1, sim_role="orange")
    assert before == 1 and after == 0
    # with the car on its own (defended, +x) wall the strict goal-centre check still passes
    car = (2267.2 * kx, 900.0)
    own = (2566.16 - car[0], 374.0 - car[1])
    opp = (-2566.16 - car[0], 374.0 - car[1])
    own_cos = own[0] / math.hypot(*own)
    goal_cos = opp[0] / math.hypot(*opp)
    assert goal_direction_check(own_cos, goal_cos, attack_dir=-1.0, goal_area_side=after) == ""
    # a ball crossing the goal line (scored when its centre passes a + 150) still reads inside the goal
    assert 2450.0 * kx > A


def test_auto_kickoff_detector_decides_exactly_as_before_in_the_corrected_cm():
    from live.kickoff_detect import KickoffDetectLimits, KickoffDetector, limits_for_calibration

    old = ScFieldCalibration(_approved(), approved=True)
    new = ScFieldCalibration(_proposed(), approved=True)
    assert limits_for_calibration(old) == KickoffDetectLimits()           # the current approved file: unchanged
    assert limits_for_calibration(None) == KickoffDetectLimits()
    k = X_CM / D_OLD
    lim = limits_for_calibration(new)
    assert lim.spawn_distances_cm == pytest.approx(tuple(s * k for s in KickoffDetectLimits().spawn_distances_cm))
    # the recorded live kickoffs of 2026-12-10 (ball, player car), old cm -> both detectors fire alike
    seq = []
    t = 0.0
    for ball_x, car_x in ((-34.0, 909.0), (-68.0, 1824.0)):
        for _ in range(20):
            seq.append((t, ball_x, car_x)); t += 0.033
        for _ in range(40):
            seq.append((t, ball_x + 900.0, car_x)); t += 0.033       # the ball leaves: re-arm
    a, b = KickoffDetector(), KickoffDetector(lim)
    fa = [a.update(tt, horizontal_valid=True, ball_x=bx, player_x=px) for tt, bx, px in seq]
    fb = [b.update(tt, horizontal_valid=True, ball_x=bx * k, player_x=px * k) for tt, bx, px in seq]
    assert fa == fb and sum(fa) == 2
