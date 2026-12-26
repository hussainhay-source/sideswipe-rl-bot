"""Offline screen-to-world calibration evaluator (evaluation/screen_world_calibration.py).

A synthetic dolly camera with KNOWN parameters must be recovered; ambiguous
goal boxes must be rejected; clipped inner edges must not be used; only v3
records are accepted; the real S.C. Field record is a regression; nothing on
the runtime path imports the evaluator."""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))

import screen_world_calibration as swc  # noqa: E402

W, H = 974, 548
C_TRUE, BETA_TRUE, D_TRUE, X_WALL = 487.0, 0.0202, 285.0, 2129.46     # synthetic truth (Basic wall line)
Z_LO, Z_HI = 761.03, 1796.31                                            # Basic GoalOutline (physics.json)
Y_GROUND = 420.0


def _det(cls, box, conf=0.9, filt=None, assoc=None):
    return [cls, conf, *[round(v, 1) for v in box], filt, assoc]


def synthetic_rows(n=2400, seed=1, kickoffs=True):
    rng = np.random.default_rng(seed)
    rows, t = [], 1000.0
    for i in range(n):
        t += 1 / 38.0
        phase = i / n * 6 * np.pi
        d = 62 + 13 * np.sin(phase * 0.7)                               # ball size (zoom by dolly)
        f = d / D_TRUE
        xcam = 1900 * np.sin(phase)                                     # camera pans over the field
        k1 = 1 / (1 + BETA_TRUE * d)
        u_r1 = C_TRUE + k1 * f * (0.0 - xcam) + rng.normal(0, 1.0)
        dets = [_det("ref1", (u_r1 - 140, 150, u_r1 + 140, 270), 0.95)]
        static = False
        xb, zb = xcam + 600 * np.cos(phase * 3), 300 + 200 * abs(np.sin(phase * 5))
        if kickoffs and (i % 800) < 60:                                 # recurring kickoff: ball at X = 0, camera still
            xcam_k = -560.0 if (i // 800) % 2 == 0 else -560.0
            d = 75.0; f = d / D_TRUE; k1 = 1 / (1 + BETA_TRUE * d)
            u_r1 = C_TRUE + k1 * f * (0.0 - xcam_k)
            dets = [_det("ref1", (u_r1 - 140, 150, u_r1 + 140, 270), 0.95)]
            xb, zb, xcam, static = 0.0, 150.0, xcam_k, True
        ub = C_TRUE + f * (xb - xcam) + rng.normal(0, 0.5)
        vb = Y_GROUND - f * zb
        dets.append(_det("ball", (ub - d / 2, vb - d / 2, ub + d / 2, vb + d / 2), 0.9, "static" if static else "kept", "ball_track"))
        dets.append(_det("car", (ub + 120, Y_GROUND - 28, ub + 190, Y_GROUND), 0.88, None, "player"))
        for side in (-1, 1):
            inner = C_TRUE + f * (side * X_WALL - xcam) + rng.normal(0, 1.0)
            outer = inner + side * f * 500
            x1, x2 = sorted((inner, outer))
            if x2 < 0 or x1 > W:
                continue
            dets.append(_det("goal", (max(0.0, x1), Y_GROUND - f * Z_HI, min(float(W), x2), Y_GROUND - f * Z_LO), 0.9))
        rows.append([i, round(t, 6), W, H] + [None] * 12 + [dets])
    return rows


def write_record(tmp_path, rows, schema="gsb.calibration_inputs.v3"):
    p = tmp_path / "run.json"
    p.write_text(json.dumps({"metrics": {"extra": {"calibration_inputs": {"schema": schema, "rows": rows}}}}), encoding="utf-8")
    return p


def test_a_synthetic_dolly_camera_is_recovered(tmp_path):
    out = swc.evaluate(write_record(tmp_path, synthetic_rows()))
    dl = out["dolly_model"]
    assert abs(dl["beta_per_px"] - BETA_TRUE) / BETA_TRUE < 0.03 and dl["beta_agreement_frac"] < 0.05
    true_spacing = 2 * X_WALL / D_TRUE
    assert abs(out["goal_spacing"]["median_diam"] - true_spacing) / true_spacing < 0.02
    assert abs(dl["goal_spacing_from_model_diam"] - true_spacing) / true_spacing < 0.03
    assert abs(out["origin"]["K_kickoff"] - dl["K_goal_midpoint"]) < 0.1          # one origin in truth
    v = out["origin"]["validation_both_goals"]
    assert abs(v["left_inner_edge_diam"] + X_WALL / D_TRUE) < 0.15 and abs(v["right_inner_edge_diam"] - X_WALL / D_TRUE) < 0.15
    assert out["best_hypothesis"] == "basic/end_wall_line" and out["indistinguishable_from_best"] == []
    assert out["verdict"] == "one best consistent hypothesis, clearly separated"
    hyp = next(h for h in out["hypotheses"] if h["layout"] == "basic" and h["inner_edge"] == "end_wall_line")
    assert abs(hyp["D_cm_mean"] - D_TRUE) / D_TRUE < 0.03


def test_overlapping_goal_boxes_are_rejected_not_counted_as_two_goals():
    row = [0, 1.0, W, H] + [None] * 12 + [[_det("goal", (10, 100, 200, 300)), _det("goal", (60, 150, 230, 330)),
                                             _det("ref1", (400, 150, 680, 270))]]
    f = swc.frame_items(row, W, H)
    assert "goal" not in f and "goal_pair" not in f and "goal_boxes_overlap_or_ambiguous" in f["reasons"]


def test_low_confidence_goals_are_ignored_and_far_pairs_are_two_goals():
    row = [0, 1.0, W, H] + [None] * 12 + [[_det("goal", (0, 100, 80, 300), 0.4), _det("goal", (820, 100, 974, 300), 0.9)]]
    assert swc.frame_items(row, W, H)["goal"] == (820.0, 100.0, 974.0, 300.0)
    row2 = [0, 1.0, W, H] + [None] * 12 + [[_det("goal", (0, 100, 80, 300)), _det("goal", (820, 100, 974, 300))]]
    assert "goal_pair" in swc.frame_items(row2, W, H)


def test_clipped_inner_edges_are_not_used():
    frames = []
    for i in range(80):
        ball = _det("ball", (480, 200, 550, 270), 0.9, "kept", "ball_track")
        # right goal (centre right of ref1) whose INNER (left) edge is cut by the left screen border
        r = [i, 1.0 + i / 38, W, H] + [None] * 12 + [[_det("ref1", (40, 150, 160, 270)), _det("goal", (0, 100, 400, 300)), ball]]
        # left goal (centre left of ref1) whose INNER (right) edge is cut by the right screen border
        l = [i, 50.0 + i / 38, W, H] + [None] * 12 + [[_det("ref1", (820, 150, 940, 270)), _det("goal", (600, 100, 974, 300)), ball]]
        for row in (r, l):
            f = swc.frame_items(row, W, H)
            f["W"], f["H"] = W, H
            frames.append(f)
    dl = swc.dolly(frames)
    assert dl["left"]["frames"] == 0 and dl["right"]["frames"] == 0 and not dl["left"]["usable"]


def test_only_v3_records_are_accepted(tmp_path):
    with pytest.raises(ValueError):
        swc.load_rows(write_record(tmp_path, synthetic_rows(n=10), schema="gsb.calibration_inputs.v2"))


def test_the_evaluator_is_not_on_the_runtime_path():
    for rel in ("live/policy_runner.py", "live/bridge.py", "live/launcher.py", "live/calibration_state.py",
                "live/run_live_match.py", "live/ball_filter.py", "live/test_run_record.py"):
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not any("screen_world_calibration" in m for m in mods), rel


REC = ROOT / "live" / "calibration_evidence" / "run_20261205-233946_test.json"


def test_the_sc_field_recording_regression():
    if not REC.is_file():
        pytest.skip("recording not present")
    before = hashlib.sha256(REC.read_bytes()).hexdigest()
    out = swc.evaluate(REC)
    assert hashlib.sha256(REC.read_bytes()).hexdigest() == before                 # read-only
    assert out["usable_frames"]["rows"] == 5992
    dl = out["dolly_model"]
    assert dl["beta_agreement_frac"] < 0.03 and 0.018 < dl["beta_per_px"] < 0.022
    assert abs(dl["goal_spacing_from_model_diam"] - out["goal_spacing"]["median_diam"]) / out["goal_spacing"]["median_diam"] < 0.03
    assert out["best_hypothesis"] == "basic/end_wall_line" and out["indistinguishable_from_best"] == []
    assert out["consistent_hypotheses"] == ["basic/end_wall_line"]
    assert 0.2 < out["origin"]["origin_uncertainty_diam"] < 0.5                   # reported, not hidden
    const = out["parallax_constant_k1"]
    assert abs(const["implied_c_left_px"] - const["implied_c_right_px"]) > 100     # why the constant-k1 model is rejected
