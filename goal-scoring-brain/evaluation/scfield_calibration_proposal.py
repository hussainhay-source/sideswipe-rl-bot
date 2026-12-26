"""Derive the S.C. Field runtime-calibration PROPOSAL from the existing recording.

Read-only.  Writes one JSON (numbers only) that the launcher's approval
workflow shows to the operator:  live_artifacts/scfield_calibration_proposal.json

Nothing here is approved.  The operator reviews the values in the launcher
(Calibration & approvals) and approves them there; only that writes
live/approved_runtime_values.json.

Sources
-------
* recording  live/calibration_evidence/run_20261205-233946_test.json (S.C. Field, v3)
* beta, K (goal midpoint), goal landmarks: the dolly fit of
  evaluation/screen_world_calibration.py (landmark = i_side + K)
* goal bottom height: the same evaluator's vertical analysis
* ref1 width constant A, goal height / ball, zoom-proxy errors: measured below
* gates: analysis values; their effect on this recording is reported
  (coverage, inconsistency), so the operator sees the trade-off
* vertical hold: validated below (ground-line error vs hold time)
* kickoff evidence availability: replayed with the runtime class itself

    python evaluation/scfield_calibration_proposal.py
"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

import screen_world_calibration as swc  # noqa: E402

from live.scfield_calibration import (  # noqa: E402
    EDGE_PX,
    ScFieldCalibration,
    ScFieldCalibrationParams,
    ScState,
)

RECORDING = ROOT / "live" / "calibration_evidence" / "run_20261205-233946_test.json"
OUT = ROOT / "live" / "calibration_evidence" / "scfield_calibration_proposal.json"
SCHEMA = "gsb.scfield_calibration_proposal.v1"
GATES = {"max_proxy_disagreement": 0.10, "max_zoom_jump": 0.10, "max_zoom_age_s": 0.5,
         "max_route_disagreement_diam": 0.6}
VERTICAL_HOLD_CANDIDATES_S = (0.0, 0.25, 0.5, 1.0)


def _rows() -> list:
    return json.loads(RECORDING.read_text(encoding="utf-8"))["metrics"]["extra"]["calibration_inputs"]["rows"]


def _ball_zoom(dets: list, W: int, H: int):
    b = [d for d in dets if d[0] == "ball" and d[7] == "ball_track" and d[6] == "kept"]
    if not b:
        return None
    x1, y1, x2, y2 = b[0][2:6]
    if not (x1 > EDGE_PX and y1 > EDGE_PX and x2 < W - EDGE_PX and y2 < H - EDGE_PX) or y2 <= y1:
        return None
    if abs((x2 - x1) / (y2 - y1) - 1) > 0.15:
        return None
    return 0.5 * ((x2 - x1) + (y2 - y1))


def measured_constants(rows: list, beta: float) -> dict:
    A, goal_ratio, ball_rel_step = [], [], []
    prev = None
    for r in rows:
        W, H, dets = r[2], r[3], r[16] or []
        d = _ball_zoom(dets, W, H)
        if d is None:
            prev = None
            continue
        if prev is not None and r[1] - prev[0] < 0.05:
            ball_rel_step.append(abs(d - prev[1]) / d)
        prev = (r[1], d)
        r1 = [x for x in dets if x[0] == "ref1"]
        if len(r1) == 1 and r1[0][2] > EDGE_PX and r1[0][4] < W - EDGE_PX:
            w = r1[0][4] - r1[0][2]
            A.append(w * (1 + beta * d) / d)
        for g in dets:
            if g[0] == "goal" and (g[1] or 0) >= 0.7 and g[3] > EDGE_PX and g[5] < H - EDGE_PX:
                goal_ratio.append((g[5] - g[3]) / d)
    A_med = statistics.median(A)
    g_med = statistics.median(goal_ratio)
    rel = lambda v, m: statistics.median(abs(x - m) / m for x in v)  # noqa: E731
    return {
        "ref1_width_A": round(A_med, 4), "ref1_width_A_frames": len(A),
        "ref1_proxy_rel_error_median": round(rel(A, A_med), 4),
        "goal_h_over_d": round(g_med, 4), "goal_h_over_d_frames": len(goal_ratio),
        "goal_proxy_rel_error_median": round(rel(goal_ratio, g_med), 4),
        "ball_zoom_rel_step_median": round(statistics.median(ball_rel_step) / 2 ** 0.5, 4),
    }


def replay(rows: list, params: ScFieldCalibrationParams) -> dict:
    cal = ScFieldCalibration(params, approved=False)
    states: dict[str, int] = {}
    xs = []
    for r in rows:
        cal.begin_frame(frame_index=r[0], timestamp_s=r[1], viewport=(r[2], r[3]))
        cal.update(detections=r[16] or [])
        states[cal.state] = states.get(cal.state, 0) + 1
        if cal.valid:
            ball = [x for x in r[16] if x[0] == "ball" and x[7] == "ball_track" and x[6] == "kept"]
            if ball:
                x1, y1, x2, y2 = ball[0][2:6]
                xs.append(cal.to_cm((x1 + x2) / 2, (y1 + y2) / 2))
    n = len(rows)
    zb = [z for _x, z in xs]
    return {"frames": n, "states": states,
            "verified_share": round(states.get(ScState.VERIFIED, 0) / n, 3),
            "horizontal_share": round((states.get(ScState.VERIFIED, 0) + states.get(ScState.HORIZONTAL_ONLY, 0)) / n, 3),
            "invalid_share": round(states.get(ScState.INVALID, 0) / n, 4),
            "ball_lowest_centre_cm_p1": round(float(np.percentile(zb, 1)), 1) if zb else None,
            "reason_counts": cal.summary()["reason_counts"]}


def vertical_hold_validation(rows: list, params: ScFieldCalibrationParams) -> list:
    """Ground line carried via ref1 from one goal sighting to a later one, vs the
    goal-measured value there (error in ball diameters)."""
    cal = ScFieldCalibration(params, approved=False)
    g_frames = []
    for r in rows:
        cal.begin_frame(frame_index=r[0], timestamp_s=r[1], viewport=(r[2], r[3]))
        cal.update(detections=r[16] or [])
        t = cal._t
        if t and t.get("ground_source") == "goal" and t.get("u_r1") is not None:
            r1 = [x for x in r[16] if x[0] == "ref1"][0]
            g_frames.append((r[1], t["ground"], (r1[3] + r1[5]) / 2, t["d"]))
    out = []
    for lo, hi in ((0.0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0)):
        err = []
        for i, a in enumerate(g_frames):
            for b in g_frames[i + 1:]:
                dt = b[0] - a[0]
                if dt <= lo:
                    continue
                if dt > hi:
                    break
                q = (a[1] - a[2]) / a[3]
                err.append(abs(b[2] + q * b[3] - b[1]) / b[3])
                break
        if err:
            out.append({"hold_s": [lo, hi], "pairs": len(err), "error_diam_p50": round(float(np.median(err)), 3),
                        "error_diam_p90": round(float(np.percentile(err, 90)), 3)})
    return out


def kickoff_evidence(rows: list, params: ScFieldCalibrationParams, horizon_s: float = 6.0) -> list:
    """Per kickoff (a static ball lasting >= 1.5 s): the longest run of consecutive
    frames with a horizontal calibration and both cars, the time to the first
    run of N frames, and when the "both cars in their own half" premise ends
    (first frame with the player at x < 0 or the opponent at x > 0; own goal
    right, as in the recording)."""
    cal = ScFieldCalibration(params, approved=False)
    episodes, current, last_t = [], None, None
    for r in rows:
        dets = r[16] or []
        cal.begin_frame(frame_index=r[0], timestamp_s=r[1], viewport=(r[2], r[3]))
        cal.update(detections=dets)
        static = any(x[0] == "ball" and x[7] == "ball_track" and x[6] == "static" for x in dets)
        if static and (current is None or r[1] - last_t > 3.0):
            current = {"start_t": r[1], "static_until": r[1], "run": 0, "best": 0, "to_n": {},
                       "premise_end_s": None}
            episodes.append(current)
        if static:
            last_t = r[1]
            current["static_until"] = r[1]
        if current is None or r[1] - current["start_t"] > horizon_s:
            continue
        ok = False
        if cal.horizontal_valid_for(r[0]):
            car = [x for x in dets if x[0] == "car" and x[7] == "player"]
            opp = [x for x in dets if x[0] == "car" and x[7] == "opponent"]
            if car and opp:
                ok = True
                px = cal.world_x_cm((car[0][2] + car[0][4]) / 2)
                ox = cal.world_x_cm((opp[0][2] + opp[0][4]) / 2)
                if (px < 0 or ox > 0) and current["premise_end_s"] is None:
                    current["premise_end_s"] = round(r[1] - current["start_t"], 2)
        current["run"] = current["run"] + 1 if ok else 0
        current["best"] = max(current["best"], current["run"])
        for n in (5, 10, 15):
            if current["run"] >= n and n not in current["to_n"]:
                current["to_n"][n] = round(r[1] - current["start_t"], 2)
    t0 = rows[0][1]
    return [{"kickoff_at_s": round(e["start_t"] - t0, 1),
             "static_ball_s": round(e["static_until"] - e["start_t"], 2),
             "longest_consecutive_frames": e["best"],
             "seconds_to_5_10_15_frames": [e["to_n"].get(n) for n in (5, 10, 15)],
             "own_half_premise_ends_s": e["premise_end_s"]}
            for e in episodes if e["static_until"] - e["start_t"] >= 1.5]


def main() -> int:
    rows = _rows()
    ev = swc.evaluate(RECORDING)
    dl = ev["dolly_model"]
    beta = float(dl["beta_per_px"])
    K = float(dl["K_goal_midpoint"])
    left = round(dl["left"]["i_side_diam"] + K, 4)
    right = round(dl["right"]["i_side_diam"] + K, 4)
    const = measured_constants(rows, beta)
    W, H = rows[0][2], rows[0][3]
    base = dict(viewport_w=int(W), viewport_h=int(H), beta_per_px=round(beta, 6), origin_K_diam=round(K, 4),
                goal_left_x_diam=left, goal_right_x_diam=right,
                goal_bottom_z_diam=round(float(ev["vertical"]["bottom_diam"][1]), 4),
                goal_h_over_d=const["goal_h_over_d"], ref1_width_A=const["ref1_width_A"],
                sigma_zoom_ball=max(0.01, const["ball_zoom_rel_step_median"]),
                sigma_zoom_goal=const["goal_proxy_rel_error_median"],
                sigma_zoom_ref1=const["ref1_proxy_rel_error_median"],
                K_anchor_u_r1_px=None, sigma_beta=None, sigma_K_diam=None, **GATES)
    holds = {}
    for h in VERTICAL_HOLD_CANDIDATES_S:
        holds[str(h)] = replay(rows, ScFieldCalibrationParams(**base, vertical_hold_s=h))
    proposal = ScFieldCalibrationParams(**base, vertical_hold_s=0.5)
    assert not proposal.problems(), proposal.problems()
    out = {
        "schema": SCHEMA,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "approved": False,
        "note": "PROPOSAL ONLY. Review and approve in the launcher (Calibration & approvals).",
        "recording": str(RECORDING.relative_to(ROOT)).replace("\\", "/"),
        "recording_sha256": hashlib.sha256(RECORDING.read_bytes()).hexdigest(),
        "viewport": [W, H],
        "scfield_calibration": proposal.to_dict(),
        "evidence": {
            "dolly_fit": {"beta_per_px": beta, "beta_ci95_left": dl["left"]["beta_ci95"],
                          "beta_ci95_right": dl["right"]["beta_ci95"], "K_goal_midpoint": K,
                          "K_kickoff": ev["origin"]["K_kickoff"],
                          "origin_note": "X = 0 is the goal-landmark midpoint (training contract); the kickoff "
                                         "ball then sits 0.34 diameters toward the attacked goal",
                          "goal_spacing_direct_diam": ev["goal_spacing"]["median_diam"],
                          "goal_spacing_model_diam": dl["goal_spacing_from_model_diam"]},
            "vertical": ev["vertical"],
            "measured_constants": const,
            "gates_are_analysis_values": GATES,
            "coverage_by_vertical_hold_s": holds,
            "vertical_hold_validation": vertical_hold_validation(rows, proposal),
            "kickoff_evidence_availability": kickoff_evidence(rows, proposal),
            "cm_scale_per_diameter": round(2129.4575 / (0.5 * (right - left)), 2),
        },
    }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("scfield_calibration",)}, indent=1))
    print(json.dumps(out["evidence"]["coverage_by_vertical_hold_s"], indent=1))
    print(json.dumps(out["evidence"]["vertical_hold_validation"], indent=1))
    print(json.dumps(out["evidence"]["kickoff_evidence_availability"], indent=1))
    print("written", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
