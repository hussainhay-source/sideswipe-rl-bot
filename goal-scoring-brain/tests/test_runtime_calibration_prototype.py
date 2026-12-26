"""Offline prototypes for the replacement runtime calibration:
evaluation/runtime_calibration_prototype.py and evaluation/overlay_filter_v2_prototype.py.
Synthetic cameras with known truth, every failure path, replay regressions on
the existing recordings, and proof that nothing on the runtime path imports them."""

from __future__ import annotations

import ast
import copy
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from runtime_calibration_prototype import CalibrationParams, RuntimeCalibrationPrototype  # noqa: E402
from overlay_filter_v2_prototype import OverlayFilterV2  # noqa: E402
from live.ball_filter import ScreenFixedBallFilter  # noqa: E402
from test_screen_world_calibration import (  # noqa: E402
    BETA_TRUE, C_TRUE, D_TRUE, W, H, X_WALL, Z_LO, _det, synthetic_rows,
)

K_TRUE = BETA_TRUE * C_TRUE                      # X_1 = 0 in the synthetic world
TRUE = dict(beta=BETA_TRUE, K=K_TRUE, D_cm=D_TRUE, ref1_width_A=10.0, goal_h_over_d=(1796.31 - 761.03) / D_TRUE,
            goal_left_x_diam=-X_WALL / D_TRUE, goal_right_x_diam=X_WALL / D_TRUE, goal_bottom_z_diam=Z_LO / D_TRUE,
            sigma_beta=0.0013, sigma_K=0.05, K_anchor_u_r1=C_TRUE)


def params(**kw):
    p = dict(TRUE); p.update(kw)
    return CalibrationParams(**p)


def test_invalid_parameters_are_refused():
    with pytest.raises(ValueError):
        RuntimeCalibrationPrototype(params(beta=float("nan")))
    with pytest.raises(ValueError):
        RuntimeCalibrationPrototype(params(D_cm=0.0))


def test_a_synthetic_camera_is_placed_within_its_uncertainty():
    rows = synthetic_rows(n=1200, kickoffs=False)
    cal = RuntimeCalibrationPrototype(params())
    errs, states = [], []
    for r in rows:
        o = cal.update(r[1], (W, H), r[16])
        states.append(o["state"])
        if o["state"].startswith("OK") and "ball" in o["objects"]:
            ball = next(d for d in r[16] if d[0] == "ball")
            u = (ball[2] + ball[4]) / 2
            ref1 = next(d for d in r[16] if d[0] == "ref1")
            u_r1 = (ref1[2] + ref1[4]) / 2
            d = 0.5 * ((ball[4] - ball[2]) + (ball[5] - ball[3]))
            xcam_est = (C_TRUE - u_r1) * (1 + BETA_TRUE * d) / (d / D_TRUE)           # truth, inverted from ref1
            true_x = (xcam_est + (u - C_TRUE) * D_TRUE / d) / D_TRUE
            errs.append(abs(o["objects"]["ball"]["x_diam"] - true_x) / o["objects"]["ball"]["sigma_x_diam"])
    assert states.count("OK_XZ") + states.count("OK_X") > 0.9 * len(rows)
    assert np.percentile(errs, 95) < 2.0


def test_the_two_horizontal_routes_agree_on_a_synthetic_camera():
    cal = RuntimeCalibrationPrototype(params())
    checks = [o["objects"]["ball"]["route_check"] for r in synthetic_rows(n=1200, kickoffs=False)
              for o in [cal.update(r[1], (W, H), r[16])] if o["state"].startswith("OK") and o["objects"].get("ball", {}).get("route_check") is not None]
    assert len(checks) > 100 and np.percentile(np.abs(checks), 90) < 0.1


def test_vertical_from_the_elevated_goal_structure():
    cal = RuntimeCalibrationPrototype(params())
    zs = [o["objects"]["car"]["z_diam"] for r in synthetic_rows(n=600, kickoffs=False)
          for o in [cal.update(r[1], (W, H), r[16])] if o["state"] == "OK_XZ" and "car" in o["objects"]]
    assert len(zs) > 50 and abs(statistics.median(zs)) < 0.05            # the synthetic car sits on the ground


def frame(*dets):
    return list(dets)


BALL = _det("ball", (450, 250, 520, 320), 0.9, "kept", "ball_track")
REF1 = _det("ref1", (300, 150, 580, 270), 0.95)
GOAL_R = _det("goal", (800, 60, 960, 260), 0.9)
CAR = _det("car", (600, 392, 670, 420), 0.88, None, "player")


def test_without_goals_the_state_is_horizontal_only():
    o = RuntimeCalibrationPrototype(params()).update(1.0, (W, H), frame(BALL, REF1, CAR))
    assert o["state"] == "OK_X" and "vertical_reference_unavailable" in o["reasons"]
    assert o["objects"]["ball"]["route"] == "ref1" and "z_diam" not in o["objects"]["ball"]


def test_without_ref1_a_visible_goal_is_the_reference():
    o = RuntimeCalibrationPrototype(params()).update(1.0, (W, H), frame(BALL, GOAL_R, CAR))
    assert o["state"] in ("OK_XZ", "OK_X") and o["objects"]["ball"]["route"] == "goal"
    assert "goal_side_by_screen_half" in o["reasons"]                                # the fallback is reported


def test_ambiguous_goal_boxes_are_never_used():
    o = RuntimeCalibrationPrototype(params()).update(1.0, (W, H), frame(BALL, REF1, _det("goal", (800, 60, 960, 260)), _det("goal", (820, 80, 970, 280))))
    assert "goal_boxes_ambiguous" in o["reasons"] and o["objects"]["ball"]["route"] == "ref1" and o["state"] == "OK_X"


def test_no_zoom_source_is_unavailable_and_a_static_ball_is_never_a_zoom():
    cal = RuntimeCalibrationPrototype(params())
    assert cal.update(1.0, (W, H), frame(CAR))["state"] == "UNAVAILABLE"
    static = _det("ball", (450, 250, 520, 320), 0.9, "static", "ball_track")
    o = cal.update(2.0, (W, H), frame(static, CAR))
    assert o["state"] == "UNAVAILABLE" and "no_zoom_source" in o["reasons"]


def test_a_proxy_zoom_must_be_continuous_with_the_measured_zoom():
    cal = RuntimeCalibrationPrototype(params(ref1_width_A=10.0))
    cal.update(1.0, (W, H), frame(BALL, REF1, CAR))                                  # zoom 70 px from the ball
    far = _det("ref1", (300, 150, 720, 270), 0.95)                                  # a valid width implying a very different zoom
    o = cal.update(1.1, (W, H), frame(far, CAR))
    assert o["state"] == "UNAVAILABLE" and "proxy_zoom_jumps" in o["reasons"]
    o2 = RuntimeCalibrationPrototype(params()).update(1.0, (W, H), frame(REF1, CAR))  # one proxy, no recent ball
    assert o2["state"] == "UNAVAILABLE" and "single_proxy_without_recent_ball" in o2["reasons"]


def test_routes_that_disagree_are_inconsistent():
    cal = RuntimeCalibrationPrototype(params(goal_right_x_diam=X_WALL / D_TRUE + 3.0))   # a wrong landmark
    o = cal.update(1.0, (W, H), frame(BALL, REF1, GOAL_R, CAR))
    assert o["state"] == "INCONSISTENT" and any(r.startswith("ball_routes_disagree") for r in o["reasons"])


def test_a_viewport_change_forgets_the_zoom():
    cal = RuntimeCalibrationPrototype(params())
    cal.update(1.0, (W, H), frame(BALL, REF1, CAR))
    o = cal.update(1.1, (W + 10, H), frame(REF1, CAR))
    assert o["state"] == "UNAVAILABLE"


# ---------------------------------------------------------------------------
# overlay proof prototype
# ---------------------------------------------------------------------------
def _column(jitter, zoom_from, zoom_to, n=60, seed=3):
    rng = np.random.default_rng(seed)
    seq = []
    for i in range(n):
        size = 50.0 * (1 + rng.normal(0, jitter))
        zoom = zoom_from + (zoom_to - zoom_from) * i / n
        if jitter > 0.02:                                                           # a real ball follows the zoom too
            size *= zoom / zoom_from
        ref1 = (300 + 4 * i, 150.0, 300 + 4 * i + zoom, 270.0)
        seq.append((i * 0.03, [(901 - size / 2, 274 - size / 2, 901 + size / 2, 274 + size / 2)], [ref1]))
    return seq


@pytest.mark.parametrize("jitter, zoom_to, live_proves, v2_proves", [
    (0.01, 300.0, True, True),      # a HUD: fixed pixel size, zoom constant
    (0.01, 340.0, True, True),      # a HUD while the camera zooms: its size ignores the zoom
    (0.04, 300.0, True, False),     # a real ball held on screen: size jitter like the 22:44 case (3.2 %)
    (0.04, 340.0, True, False),     # ... and its size follows the zoom
])
def test_the_overlay_prototype_vetoes_real_balls_and_keeps_huds(jitter, zoom_to, live_proves, v2_proves):
    seq = _column(jitter, 280.0, zoom_to)
    for F, expect in ((ScreenFixedBallFilter, live_proves), (OverlayFilterV2, v2_proves)):
        f = F()
        for t, balls, refs in seq:
            f.classify(t=t, viewport=(W, H), ball_boxes=balls, ref1_boxes=refs)
        assert bool(f.fixed) is expect, (F.__name__, jitter, zoom_to)


@pytest.mark.parametrize("name, expected", [("run_20261205-181845_test.json", 2312), ("run_20261205-233946_test.json", 3854)])
def test_the_overlay_prototype_keeps_every_real_overlay_rejection(name, expected):
    rec = ROOT / "live_artifacts" / "launcher_runs" / name
    if not rec.is_file():
        pytest.skip("recording not present")
    from ball_scale_replay import is_measurement

    rows = json.loads(rec.read_text(encoding="utf-8"))["metrics"]["extra"]["calibration_inputs"]["rows"]
    f, prev, rej = OverlayFilterV2(), None, 0
    for r in rows:
        if r[1] is None:
            continue
        if len(r) >= 17:
            balls = [tuple(x[2:6]) for x in r[16] if x[0] == "ball"]; refs = [tuple(x[2:6]) for x in r[16] if x[0] == "ref1"]
        else:
            b = r[8]; balls = [tuple(b)] if is_measurement(b, prev) else []; prev = b; refs = [tuple(r[4])] if r[4] else []
        rej += sum(1 for k in f.classify(t=r[1], viewport=(r[2], r[3]), ball_boxes=balls, ref1_boxes=refs) if not k)
    assert rej == expected and f.blocked_proofs == []


# ---------------------------------------------------------------------------
# replay regression on the S.C. Field record (v3)
# ---------------------------------------------------------------------------
REC = ROOT / "live" / "calibration_evidence" / "run_20261205-233946_test.json"


def test_replay_on_the_sc_field_record():
    if not REC.is_file():
        pytest.skip("recording not present")
    rows = json.loads(REC.read_text(encoding="utf-8"))["metrics"]["extra"]["calibration_inputs"]["rows"]
    cal = RuntimeCalibrationPrototype(CalibrationParams(
        beta=0.02023, K=10.1705, D_cm=287.5, ref1_width_A=9.873, goal_h_over_d=3.65, goal_left_x_diam=-7.18,
        goal_right_x_diam=7.86, goal_bottom_z_diam=2.69, sigma_beta=0.0013, sigma_K=0.17, K_anchor_u_r1=442.6))
    out = [cal.update(r[1], (r[2], r[3]), r[16]) for r in rows]
    checks = [o["objects"][k]["route_check"] for o in out if o["state"].startswith("OK") for k in o["objects"]
              if o["objects"][k]["route_check"] is not None]
    assert len(checks) > 2000 and np.percentile(np.abs(checks), 90) < 0.3            # two routes agree
    zb = [o["objects"]["ball"]["z_diam"] for o in out if o["state"] == "OK_XZ" and "ball" in o["objects"]]
    assert abs(np.percentile(zb, 1) - 0.5) < 0.1                                    # the floor is where physics puts it
    assert sum(o["state"] == "INCONSISTENT" for o in out) < 0.01 * len(rows)


def test_prototypes_are_not_on_the_runtime_path():
    for rel in ("live/policy_runner.py", "live/bridge.py", "live/launcher.py", "live/calibration_state.py",
                "live/run_live_match.py", "live/ball_filter.py", "live/test_run_record.py"):
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not any(m.split(".")[-1] in ("runtime_calibration_prototype", "overlay_filter_v2_prototype") for m in mods), rel
