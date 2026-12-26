"""Locks the sim-fidelity measurements (evaluation/sim_fidelity.py).

* Simulator probes: the S.C. Field training physics (ActionV2Env, scfield)
  measured with scripted controls.  A change of any of these numbers is a
  change of the physics the policy is trained on and must be deliberate.
* Real-data extraction: two small fixed slices of the S.C. Field TEST RUN
  record replayed through the APPROVED calibration (read only; hashes checked).

Evidence and the comparison: docs/handoff/GSB-SIM-FIDELITY-REPORT.md.
"""

from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation import sim_fidelity as sf  # noqa: E402

KICKOFF_REST_ROWS = slice(3949, 4078)      # t = 101.5 .. 104.8 s: a far-layout kickoff, ball at rest
ARC_ROWS = slice(4904, 5022)               # t = 126.1 .. 129.2 s: a high ball arc


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# numerics
# ---------------------------------------------------------------------------
def test_polyfit_recovers_a_parabola_and_its_uncertainty():
    rng = np.random.default_rng(0)
    t = np.linspace(0.0, 1.0, 30)
    z = 1500.0 + 300.0 * t - 0.5 * 882.0 * t ** 2 + rng.normal(0.0, 10.0, t.size)
    f = sf.polyfit(t, z, 2)
    g = -2.0 * f["coef"][2]
    assert abs(g - 882.0) < 3 * 2.0 * f["se"][2] + 1e-9
    assert 5.0 < f["rms"] < 15.0


def test_robust_summary_is_deterministic():
    v = [1.0, 2.0, 3.0, 4.0, 100.0]
    a, b = sf.robust_summary(v), sf.robust_summary(v)
    assert a == b and a["median"] == 3.0 and a["n"] == 5 and len(a["median_ci95"]) == 2
    assert sf.robust_summary([])["n"] == 0


# ---------------------------------------------------------------------------
# simulator probes (S.C. Field)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sim():
    return sf.measure_sim(kickoff_seeds=60)


def test_sim_gravity(sim):
    g = sim["gravity"]
    assert abs(g["ball_g_cm_s2"] - 882.0) < 1.0          # 9.8 m/s2 x gravity_scale 0.9
    assert abs(g["car_g_cm_s2"] - 980.0) < 1.0           # hard-coded in the vehicle model


def test_sim_restitution_is_the_static_level_override(sim):
    r = sim["restitution"]
    for key in ("floor_drop_1000cm", "floor_fast_-1400", "block_face_z400_vx1000", "wall_above_goal_z2250_vx1000"):
        assert 0.68 <= r[key]["e"] <= 0.74, (key, r[key])
    assert 0.6 <= r["ceiling_vz1200"]["e"] <= 0.74


def test_sim_ball_speed_caps(sim):
    b = sim["ball_speed"]
    assert (b["hard_cap_cm_s"], b["soft_cap_cm_s"], b["soft_cap_drag_rate_per_s"]) == (2800.0, 1380.0, 22.0)
    after = b["launched_3500_speed_after_steps"]
    assert after["33ms"] <= 2800.0 and abs(after["495ms"] - 1380.0) < 15.0
    assert 0.75 < b["fast_ball_persistence"]["ratio"] < 0.88
    hits = b["peak_ball_speed_after_ground_hit_cm_s"]
    assert 1400.0 < hits["drive"] < hits["boost"] <= 2800.0


def test_sim_car_drive(sim):
    d = sim["car_drive"]
    # GSB-SIM-MATCH-GAME.md: the boost cap is the game-fitted 1600 cm/s (not
    # 2300); the start at x = -2000 is on the rounded floor corner, so the
    # first metres climb the quarter pipe before the car drives flat.
    assert abs(d["no_boost"]["max_speed_cm_s"] - 1450.0) < 2.0
    assert abs(d["boost"]["max_speed_cm_s"] - 1600.0) < 2.0
    assert 0.3 < d["no_boost"]["t_to_1000_cm_s"] < 0.7
    assert 0.15 < d["boost"]["t_to_1000_cm_s"] < 0.35


def test_sim_jump_heights(sim):
    j = sim["jump"]
    assert 110.0 < j["tap_1_step"]["apex_above_rest_cm"] < 140.0
    assert 440.0 < j["hold_0.33s"]["apex_above_rest_cm"] < 480.0
    assert 1150.0 < j["double_jump_neutral"]["apex_above_rest_cm"] < 1230.0


def test_sim_car_climbs_the_end_wall(sim):
    """The real car drives up walls (GSB-SIM-FIDELITY-REPORT.md); since the
    rounded S.C. Field corners (GSB-SIM-MATCH-GAME.md) the simulated one does
    too: up the quarter pipe and the wall, wheels on the wall."""
    w = sim["wall_climb"]
    assert w["climbed"] and w["car_centre_max_z_cm"] > 2000.0
    assert abs(w["car_centre_max_x_cm"] - (2129.4575 - 30.0)) < 5.0


def test_sim_kickoff_layout(sim):
    k = sim["kickoffs"]
    from envs.scfield_arena import KICKOFF
    assert k["agent_from_ball_near_cm"]["median"] == KICKOFF.agent_near_cm
    assert k["agent_from_ball_far_cm"]["median"] == KICKOFF.agent_far_cm
    assert k["opponent_from_ball_far_cm"]["median"] == KICKOFF.opponent_far_cm
    off = KICKOFF.ball_offset_toward_attacked_goal_cm                       # +- 30 toward the attacked goal
    assert off - 30.0 <= k["ball_x_cm"]["min"] and k["ball_x_cm"]["max"] <= off + 30.0
    assert 0.3 < k["near_fraction"] < 0.7
    for key, v in k["start_to_ball_moves"].items():
        assert v["t_s"] is not None and 190.0 < v["contact_distance_cm"] < 240.0, key
    t = k["start_to_ball_moves"]
    assert t["near_boost"]["t_s"] < t["near_drive"]["t_s"] < t["far_drive"]["t_s"]


def test_sim_geometry(sim):
    g = sim["geometry"]
    assert (g["half_width_cm"], g["goal_back_cm"], g["ceiling_cm"]) == (2129.4575, 2638.167, 2683.4106)
    assert (g["goal_floor_cm"], g["goal_top_cm"]) == (748.0, 1796.31)
    assert abs(g["goal_centre"][1] - 1272.155) < 1e-6
    assert g["ball_radius_cm"] == 150.0 and g["car_collider_length_cm"] == 170.0 and g["car_collider_height_cm"] == 60.0
    assert g["corner_radius_used"] == 0.0 and g["corner_radius_in_physics_json_cm"] == 390.0
    assert abs(g["dt_s"] - 1 / 30) < 1e-4


# ---------------------------------------------------------------------------
# real-data extraction on fixed slices
# ---------------------------------------------------------------------------
def _locked_params():
    """The approved calibration with the vertical reference the locked numbers
    were measured with (goal_bottom_z_diam 2.694; the operator changed the
    approved value to 2.34 on 2026-12-08, GSB-HEADING-ESTIMATE.md part 3)."""
    import dataclasses

    params, _raw = sf.load_approved_params()
    # the per-axis scale the operator approved on 2026-12-10 13:19
    # (GSB-LIVE-CALIBRATION-SCALE.md) is removed: the locked numbers use the
    # single landmark scale and the floor-edge fit of that time
    return dataclasses.replace(params, goal_bottom_z_diam=2.694, x_cm_per_diam=None,
                               z_cm_per_diam=None, floor_edge_a_per_d=2.783)


@pytest.fixture(scope="module")
def inputs_unchanged():
    if not sf.SCFIELD_RECORD.is_file() or not sf.APPROVALS.is_file():
        pytest.skip("S.C. Field record or approval file not present")
    before = (_sha(sf.SCFIELD_RECORD), _sha(sf.APPROVALS))
    yield
    assert (_sha(sf.SCFIELD_RECORD), _sha(sf.APPROVALS)) == before, "inputs must never change"


def test_kickoff_slice_replays_to_the_locked_world_positions(inputs_unchanged):
    samples, stats = sf.replay_record(params=_locked_params(), row_slice=KICKOFF_REST_ROWS)
    assert stats["rows"] == 129 and stats["duplicate_rows_dropped"] == 0
    assert stats["calibration_states"] == {"VERIFIED": 127, "HORIZONTAL_ONLY": 2}
    k = sf.real_kickoffs(samples)
    assert len(k["events"]) == 1
    e = k["events"][0]
    assert e["n_rest_frames"] == 120
    assert abs(e["ball_x_cm"] - (-114.33)) < 0.5 and abs(e["ball_z_cm"] - 131.32) < 0.5
    assert abs(e["player_spawn_from_ball_cm"] - 1972.49) < 0.5
    assert abs(e["player_rest_box_bottom_cm"] - (-26.43)) < 0.5
    # only VERIFIED frames are ever returned, each with a cm scale
    assert all(s.cm_per_diam > 280.0 for s in samples) and len(samples) == 127


def test_arc_slice_gravity_window_is_locked(inputs_unchanged):
    samples, stats = sf.replay_record(params=_locked_params(), row_slice=ARC_ROWS)
    assert stats["duplicate_rows_dropped"] == 3 and stats["verified"] == 113
    g = sf.real_gravity(samples, sensitivity=False)
    w = g["windows"]
    assert len(w) == 2
    assert w[0]["n"] == 52 and abs(w[0]["g_cm_s2"] - 718.35) < 0.5 and abs(w[0]["g_se"] - 36.16) < 0.1
    assert w[1]["n"] == 43 and abs(w[1]["g_cm_s2"] - 213.67) < 0.5
    # the sim, started in the same state, explains the slow descent of window 2 by its soft speed cap
    m = sf.sim_matched_gravity(w)
    assert all(e["valid"] for e in m["windows"])
    assert abs(m["windows"][0]["g_fit_sim"] - 882.0) < 2.0
    assert m["windows"][1]["g_fit_sim"] < 400.0


def test_v2_records_are_reported_unusable_for_metric_measurement():
    inv = {e["record"]: e for e in sf.record_inventory()}
    sc = inv[sf.SCFIELD_RECORD.name]
    if not sc.get("present"):
        pytest.skip("records not present")
    assert sc["usable_for_metric_measurement"] and sc["has_detection_records"]
    for p in sf.OTHER_RECORDS:
        e = inv[p.name]
        if e.get("present"):
            assert e["usable_for_metric_measurement"] is False and "VERIFIED" in e["reason"]


def test_compare_builds_a_row_per_quantity(sim, inputs_unchanged):
    samples, _ = sf.replay_record(params=_locked_params(), row_slice=ARC_ROWS)
    real = {
        "gravity": sf.real_gravity(samples, sensitivity=False),
        "bounces": sf.real_bounces(samples, 882.0),
        "ball_speed": sf.real_ball_speed(samples),
        "cars": sf.real_car_kinematics(samples),
        "kickoffs": sf.real_kickoffs(samples),
        "sizes": sf.real_sizes(samples),
        "goal": sf.real_goal_geometry(samples, 2129.4575),
    }
    sim = dict(sim, matched_gravity=sf.sim_matched_gravity(real["gravity"]["windows"]))
    rows = sf.compare(real, sim)
    assert len(rows) >= 15 and all({"quantity", "real", "sim"} <= set(r) for r in rows)
    assert math.isfinite(rows[0]["diff"])
