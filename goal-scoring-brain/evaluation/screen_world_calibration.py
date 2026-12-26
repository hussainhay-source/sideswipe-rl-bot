"""Offline screen-to-world calibration evaluator for TEST RUN records (v3).

    python evaluation/screen_world_calibration.py <launcher run record, schema gsb.calibration_inputs.v3>

READ-ONLY and OFFLINE.  Not imported by the runner, the bridge, the policy or
the launcher; it approves nothing and writes only a new JSON report under
evaluation_artifacts/ (never overwritten).

Camera model (pinhole camera that pans along the 2D gameplay plane AND moves
closer / farther - a dolly zoom with a fixed focal length), per frame:
  object in the plane        u = c + f (X - X_cam)          f = d / D  (d: ball diameter px)
  world-fixed ref1           u_r1 = c + k1 f (X_1 - X_cam)  1/k1 = 1 + beta * d  (ref1 behind the plane)
  goal inner edge (in plane) u_g  = c + f (X_g - X_cam)
=> (u_g - u_r1) / d = beta * u_r1 + (e_side - beta * c)      (fitted per goal side)
=> world X of any in-plane point:  X / D = (u - u_r1 (1 + beta d)) / d + K,   K = beta c + X_1 / D
c and X_1 enter only through K (not separately identifiable, and not needed).
A constant-k1 fit is also reported; on the S.C. Field record it is
internally inconsistent (see 'parallax_constant_k1').

Everything is first measured in BALL DIAMETERS (no arena assumption):
  * s = 1/k1 per goal side (two independent estimates)
  * e_side = (X_g - X_1)/D per side -> ref1 offset from the goals' midpoint
  * N = inner-edge to inner-edge distance (frames with BOTH goals visible; model-free)
  * elevated goal structure: bottom / top / height above the grounded player's car
  * principal point c from recurring static ball states (kickoffs: ball at X = 0)
Then each arena HYPOTHESIS (layout from physics.json x which face the inner
edge is) converts those to a drawn ball diameter D; a hypothesis is
consistent only if every estimate agrees.  The arena of a recording is NOT
known from project data (S.C. Field = cooked map ``Field_SCField``, whose
geometry is obfuscated: vendor/RLS2D-PhysicsGym/docs/PHYSICS.md section 5).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PHYSICS = ROOT / "vendor" / "RLS2D-PhysicsGym" / "physics.json"

MIN_GOAL_CONF = 0.7
EDGE_MARGIN_PX = 3.0
ROUND_TOL = 0.15
MIN_BALL_PX = 40.0
TWO_GOALS_MIN_GAP_PX = 300.0     # two goal boxes this far apart = one goal per side
GROUNDED_MIN_BOTTOM_DIAM = 2.0   # see vertical(): the grounded-car frames (assumption, reported)
CEILING_MARGIN = None            # the ceiling bound is reported, never used as a constraint


# ---------------------------------------------------------------------------
def load_rows(path: Path) -> tuple[list, dict]:
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    block = rec["metrics"]["extra"]["calibration_inputs"]
    if block.get("schema") != "gsb.calibration_inputs.v3":
        raise ValueError(f"needs schema gsb.calibration_inputs.v3, got {block.get('schema')}")
    return block["rows"], rec


def _box(d: list) -> tuple[float, float, float, float]:
    return float(d[2]), float(d[3]), float(d[4]), float(d[5])


def frame_items(row: list, W: int, H: int) -> dict:
    """The usable items of one row, and why the rest is not usable."""
    dets = row[16] or []
    out: dict[str, Any] = {"t": row[1], "reasons": []}
    balls = [d for d in dets if d[0] == "ball" and d[7] == "ball_track" and d[6] in ("kept", "static")]
    if balls:
        x1, y1, x2, y2 = _box(balls[0])
        dd = 0.5 * ((x2 - x1) + (y2 - y1))
        inside = x1 > EDGE_MARGIN_PX and y1 > EDGE_MARGIN_PX and x2 < W - EDGE_MARGIN_PX and y2 < H - EDGE_MARGIN_PX
        if dd >= MIN_BALL_PX and inside and y2 > y1 and abs((x2 - x1) / (y2 - y1) - 1) <= ROUND_TOL:
            out["ball"] = ((x1 + x2) / 2, (y1 + y2) / 2, dd, balls[0][6] == "static")
        else:
            out["reasons"].append("ball_not_clean")
    else:
        out["reasons"].append("no_tracked_ball")
    r1 = [d for d in dets if d[0] == "ref1"]
    if len(r1) == 1 and r1[0][2] > EDGE_MARGIN_PX and r1[0][4] < W - EDGE_MARGIN_PX:
        out["u_r1"] = (r1[0][2] + r1[0][4]) / 2
    else:
        out["reasons"].append("ref1_missing_ambiguous_or_clipped")
    car = [d for d in dets if d[0] == "car" and d[7] == "player"]
    if car:
        out["car_bottom"] = float(car[0][5])
    goals = sorted((d for d in dets if d[0] == "goal" and d[1] is not None and d[1] >= MIN_GOAL_CONF), key=lambda d: d[2])
    if len(goals) >= 2:
        overlapping = any(min(a[4], b[4]) - max(a[2], b[2]) > -TWO_GOALS_MIN_GAP_PX
                          for i, a in enumerate(goals) for b in goals[i + 1:])
        if len(goals) == 2 and not overlapping:
            out["goal_pair"] = (_box(goals[0]), _box(goals[1]))
        else:
            out["reasons"].append("goal_boxes_overlap_or_ambiguous")   # parts of one goal: never two goals
            goals = []
    if len(goals) == 1:
        out["goal"] = _box(goals[0])
    return out


def _robust_fit(X: np.ndarray, y: np.ndarray, rounds: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keep = np.ones(len(y), bool)
    coef = np.zeros(X.shape[1])
    for _ in range(rounds):
        coef, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        res = y - X @ coef
        sd = res[keep].std()
        keep = np.abs(res) <= 3 * sd if sd > 0 else keep
    return coef, y - X @ coef, keep


def _block_bootstrap(n_blocks_ids: np.ndarray, fn, reps: int = 200, seed: int = 7) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    ids = np.unique(n_blocks_ids)
    vals = []
    for _ in range(reps):
        pick = rng.choice(ids, size=len(ids), replace=True)
        idx = np.concatenate([np.where(n_blocks_ids == b)[0] for b in pick])
        v = fn(idx)
        if v is not None and np.isfinite(v):
            vals.append(v)
    if len(vals) < 20:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ---------------------------------------------------------------------------
def parallax(frames: list) -> dict:
    """Per goal side: u_inner = a + s * u_r1 + e * d (unclipped inner edges only)."""
    out: dict[str, Any] = {}
    for side in ("left", "right"):
        rows = []
        for f in frames:
            g = f.get("goal")
            if g is None or "u_r1" not in f or "ball" not in f:
                continue
            gc = (g[0] + g[2]) / 2
            s = "left" if gc < f["u_r1"] else "right"
            if s != side:
                continue
            inner = g[2] if side == "left" else g[0]
            clipped = (g[2] >= f["W"] - EDGE_MARGIN_PX) if side == "left" else (g[0] <= EDGE_MARGIN_PX)
            if clipped:
                continue
            rows.append((inner, f["u_r1"], f["ball"][2], f["t"]))
        if len(rows) < 30:
            out[side] = {"frames": len(rows), "usable": False, "reason": "fewer than 30 unclipped inner edges"}
            continue
        A = np.array(rows)
        X = np.stack([np.ones(len(A)), A[:, 1], A[:, 2]], 1)
        coef, res, keep = _robust_fit(X, A[:, 0])
        blocks = np.floor(A[:, 3]).astype(int)

        def boot_s(idx):
            c, *_ = np.linalg.lstsq(X[idx], A[idx, 0], rcond=None)
            return c[1]

        def boot_e(idx):
            c, *_ = np.linalg.lstsq(X[idx], A[idx, 0], rcond=None)
            return c[2]

        out[side] = {"frames": len(A), "outliers_removed": int((~keep).sum()), "usable": True,
                     "s_k_goal_over_k1": round(float(coef[1]), 4), "s_ci95": [round(v, 4) for v in _block_bootstrap(blocks, boot_s)],
                     "e_goal_minus_ref1_diam": round(float(coef[2]), 3), "e_ci95": [round(v, 3) for v in _block_bootstrap(blocks, boot_e)],
                     "intercept_px": round(float(coef[0]), 1), "residual_sd_px": round(float(res[keep].std()), 2)}
    if out.get("left", {}).get("usable") and out.get("right", {}).get("usable"):
        sL, sR = out["left"]["s_k_goal_over_k1"], out["right"]["s_k_goal_over_k1"]
        eL, eR = out["left"]["e_goal_minus_ref1_diam"], out["right"]["e_goal_minus_ref1_diam"]
        out["s_agreement_frac"] = round(abs(sL - sR) / ((sL + sR) / 2), 4)
        out["k1_if_goal_edges_in_plane"] = round(2 / (sL + sR), 4)
        out["ref1_offset_from_goal_midpoint_diam"] = round(-(eL + eR) / 2, 3)
        out["goal_spacing_from_fit_diam"] = round(eR - eL, 3)
    return out


def goal_spacing(frames: list) -> dict:
    """Model-free: inner-edge distance in ball diameters, both goals in one frame."""
    vals, blocks = [], []
    for f in frames:
        p = f.get("goal_pair")
        if p is None or "ball" not in f:
            continue
        left, right = p
        if left[2] >= f["W"] - EDGE_MARGIN_PX or right[0] <= EDGE_MARGIN_PX:
            continue
        vals.append((right[0] - left[2]) / f["ball"][2])
        blocks.append(int(f["t"]))
    if len(vals) < 10:
        return {"frames": len(vals), "usable": False, "reason": "fewer than 10 frames with both goals and a clean ball"}
    v = np.array(vals)
    b = np.array(blocks)
    ci = _block_bootstrap(b, lambda idx: float(np.median(v[idx])))
    return {"frames": len(v), "episodes_1s": int(len(np.unique(b))), "usable": True,
            "median_diam": round(float(np.median(v)), 3), "ci95": [round(x, 3) for x in ci],
            "rel_mad": round(float(np.median(np.abs(v - np.median(v))) / np.median(v)), 4)}


def vertical(frames: list) -> dict:
    """Elevated goal structure above the ground line (the player's car bottom).
    The car is often airborne / on a wall, which LOWERS the measured bottom;
    frames where the goal bottom is >= GROUNDED_MIN_BOTTOM_DIAM above the car
    are taken as 'car grounded' (an explicit assumption, reported)."""
    B, T, Hh, tb = [], [], [], []
    for f in frames:
        g = f.get("goal")
        if g is None or "ball" not in f or "car_bottom" not in f:
            continue
        if not (g[1] > EDGE_MARGIN_PX and g[3] < f["H"] - EDGE_MARGIN_PX):
            continue
        dd = f["ball"][2]
        B.append((f["car_bottom"] - g[3]) / dd)
        T.append((f["car_bottom"] - g[1]) / dd)
        Hh.append((g[3] - g[1]) / dd)
        tb.append(int(f["t"]))
    if len(B) < 30:
        return {"frames": len(B), "usable": False, "reason": "fewer than 30 vertically complete goal boxes"}
    B, T, Hh, tb = map(np.array, (B, T, Hh, tb))
    g = B >= GROUNDED_MIN_BOTTOM_DIAM
    out = {"frames": len(B), "grounded_frames": int(g.sum()), "grounded_seconds": int(len(np.unique(tb[g]))),
           "assumption": f"car grounded when the goal bottom is >= {GROUNDED_MIN_BOTTOM_DIAM} diameters above its bottom edge",
           "usable": bool(g.sum() >= 30)}
    for name, v in (("bottom", B[g]), ("top", T[g]), ("height", Hh[g])):
        if len(v):
            out[name + "_diam"] = [round(float(x), 3) for x in np.percentile(v, [25, 50, 75])]
    return out


def dolly(frames: list) -> dict:
    """Primary model: per goal side, (u_inner - u_r1)/d = beta * u_r1 + i_side."""
    out: dict[str, Any] = {}
    for side in ("left", "right"):
        rows = []
        for f in frames:
            g = f.get("goal")
            if g is None or "u_r1" not in f or "ball" not in f:
                continue
            if ("left" if (g[0] + g[2]) / 2 < f["u_r1"] else "right") != side:
                continue
            inner = g[2] if side == "left" else g[0]
            if (side == "left" and g[2] >= f["W"] - EDGE_MARGIN_PX) or (side == "right" and g[0] <= EDGE_MARGIN_PX):
                continue
            rows.append(((inner - f["u_r1"]) / f["ball"][2], f["u_r1"], f["t"]))
        if len(rows) < 30:
            out[side] = {"frames": len(rows), "usable": False}
            continue
        A = np.array(rows)
        X = np.stack([np.ones(len(A)), A[:, 1]], 1)
        coef, res, keep = _robust_fit(X, A[:, 0])
        blocks = np.floor(A[:, 2]).astype(int)

        def boot(idx, j):
            c, *_ = np.linalg.lstsq(X[idx], A[idx, 0], rcond=None)
            return c[j]

        out[side] = {"frames": len(A), "outliers_removed": int((~keep).sum()), "usable": True,
                     "beta_per_px": round(float(coef[1]), 6),
                     "beta_ci95": [round(v, 6) for v in _block_bootstrap(blocks, lambda i: boot(i, 1))],
                     "i_side_diam": round(float(coef[0]), 4),
                     "i_ci95": [round(v, 3) for v in _block_bootstrap(blocks, lambda i: boot(i, 0))],
                     "residual_sd_diam": round(float(res[keep].std()), 4)}
    if out.get("left", {}).get("usable") and out.get("right", {}).get("usable"):
        bL, bR = out["left"]["beta_per_px"], out["right"]["beta_per_px"]
        iL, iR = out["left"]["i_side_diam"], out["right"]["i_side_diam"]
        out["beta_per_px"] = round((bL + bR) / 2, 6)
        out["beta_agreement_frac"] = round(abs(bL - bR) / ((bL + bR) / 2), 4)
        out["goal_spacing_from_model_diam"] = round(iR - iL, 3)
        out["K_goal_midpoint"] = round(-(iL + iR) / 2, 4)
    return out


def world_x(u: float, f: dict, beta: float, K: float) -> float:
    """In-plane world X in ball diameters (needs ref1 and a clean ball in the frame)."""
    return (u - f["u_r1"] * (1 + beta * f["ball"][2])) / f["ball"][2] + K


def origin_and_validation(frames: list, dl: dict) -> dict:
    """K from recurring static ball states (kickoffs: ball at X = 0) vs K from
    the goals' midpoint; validation on both-goal frames (not used in the fit)."""
    if "beta_per_px" not in dl:
        return {"usable": False}
    beta = dl["beta_per_px"]
    groups: dict[tuple, list] = {}
    for f in frames:
        b = f.get("ball")
        if b is None or not b[3] or "u_r1" not in f:
            continue
        groups.setdefault((round(b[0] / 6), round(b[1] / 6), round(f["u_r1"] / 3)), []).append(f)
    states = []
    for fs in groups.values():
        times = sorted({int(x["t"]) for x in fs})
        episodes = 1 + sum(1 for a, b in zip(times, times[1:]) if b - a > 5)
        if len(fs) >= 50 and episodes >= 2:
            Ks = [-(x["ball"][0] - x["u_r1"] * (1 + beta * x["ball"][2])) / x["ball"][2] for x in fs]
            states.append({"frames": len(fs), "episodes": episodes, "ball_u": round(float(np.median([x["ball"][0] for x in fs])), 1),
                           "ball_d": round(float(np.median([x["ball"][2] for x in fs])), 1), "K": round(float(np.median(Ks)), 4)})
    out: dict[str, Any] = {"usable": True, "K_goal_midpoint": dl["K_goal_midpoint"], "kickoff_states": states,
                           "assumption": "recurring static ball states are kickoffs (ball at world X = 0)"}
    if states:
        out["K_kickoff"] = round(float(np.mean([s["K"] for s in states])), 4)
        out["origin_uncertainty_diam"] = round(abs(out["K_kickoff"] - dl["K_goal_midpoint"]), 4)
    L, R = [], []
    for f in frames:
        p = f.get("goal_pair")
        if p and "u_r1" in f and "ball" in f and p[0][2] < f["W"] - EDGE_MARGIN_PX and p[1][0] > EDGE_MARGIN_PX:
            L.append(world_x(p[0][2], f, beta, dl["K_goal_midpoint"]))
            R.append(world_x(p[1][0], f, beta, dl["K_goal_midpoint"]))
    if L:
        out["validation_both_goals"] = {"frames": len(L), "left_inner_edge_diam": round(float(np.median(L)), 3),
                                        "right_inner_edge_diam": round(float(np.median(R)), 3),
                                        "left_sd_diam": round(float(np.std(L)), 3),
                                        "right_sd_diam": round(float(np.std(R)), 3)}
    B = [world_x(f["ball"][0], f, beta, dl["K_goal_midpoint"]) for f in frames if "u_r1" in f and "ball" in f]
    if B:
        B = np.array(B)
        out["ball_x_diam_p0_5_p99_5"] = [round(float(np.percentile(B, 0.5)), 3), round(float(np.percentile(B, 99.5)), 3)]
        out["ball_frames"] = int(len(B))
    return out


def principal_point(frames: list, k1: Optional[float]) -> dict:
    """Recurring static ball states with ref1 still (kickoffs): ball at X = 0
    and (if X_1 ~ 0) c = (u_r1/k1 - u_b) / (1/k1 - 1).  Assumes the static
    state is a kickoff (ball at the centre spot) - reported, not verified."""
    if not k1 or not (0 < k1 < 1):
        return {"usable": False, "reason": "no k1"}
    groups: dict[tuple, list] = {}
    for f in frames:
        b = f.get("ball")
        if b is None or not b[3] or "u_r1" not in f:
            continue
        key = (round(b[0] / 6), round(b[1] / 6), round(f["u_r1"] / 3))
        groups.setdefault(key, []).append(f)
    states = []
    for key, fs in groups.items():
        times = sorted({int(x["t"]) for x in fs})
        episodes = 1 + sum(1 for a, b in zip(times, times[1:]) if b - a > 5)
        if len(fs) >= 50 and episodes >= 2:
            ub = float(np.median([x["ball"][0] for x in fs])); u1 = float(np.median([x["u_r1"] for x in fs]))
            dd = float(np.median([x["ball"][2] for x in fs]))
            c = (u1 / k1 - ub) / (1 / k1 - 1)
            states.append({"frames": len(fs), "episodes": episodes, "ball_u": round(ub, 1), "ref1_u": round(u1, 1),
                           "ball_d": round(dd, 1), "c_px": round(c, 1)})
    if not states:
        return {"usable": False, "reason": "no recurring static ball state"}
    cs = [s["c_px"] for s in states]
    return {"usable": True, "states": states, "c_px_mean": round(float(np.mean(cs)), 1),
            "c_px_spread": round(float(max(cs) - min(cs)), 1),
            "assumptions": "ball at world X = 0 in these states; ref1 at X ~ 0 (see the parallax offset)"}


def hypotheses(spacing: dict, vert: dict) -> list:
    """Each layout x inner-edge face -> implied drawn ball diameters."""
    phys = json.loads(PHYSICS.read_text(encoding="utf-8"))["arena"]["profiles"]
    elevated = {"basic": "SM_BSC_Field_GoalOutline", "longfield": "SM_LongField_GoalFrame"}
    out = []
    for layout, prof in phys.items():
        mesh = prof["meshes"][elevated[layout]]
        z_lo = mesh["origin"][2] - mesh["extent"][2]
        z_hi = mesh["origin"][2] + mesh["extent"][2]
        for face, x in (("end_wall_line", prof["pitch_half_width_cm"]), ("goal_front_face", prof["goal_front_cm"])):
            est = {}
            if spacing.get("usable"):
                est["horizontal"] = 2 * x / spacing["median_diam"]
            if vert.get("usable"):
                est["structure_bottom"] = z_lo / vert["bottom_diam"][1]
                est["structure_top"] = z_hi / vert["top_diam"][1]
                est["structure_height"] = (z_hi - z_lo) / vert["height_diam"][1]
            vals = list(est.values())
            spread = (max(vals) - min(vals)) / float(np.mean(vals)) if vals else float("nan")
            ratio_meas = (vert["top_diam"][1] / vert["bottom_diam"][1]) if vert.get("usable") else None
            out.append({"layout": layout, "inner_edge": face, "inner_edge_x_cm": round(x, 2),
                        "elevated_structure": elevated[layout], "structure_z_cm": [round(z_lo, 1), round(z_hi, 1)],
                        "structure_top_over_bottom": round(z_hi / z_lo, 3),
                        "measured_top_over_bottom": None if ratio_meas is None else round(ratio_meas, 3),
                        "D_cm_estimates": {k: round(v, 1) for k, v in est.items()},
                        "D_cm_mean": round(float(np.mean(vals)), 1) if vals else None,
                        "relative_spread": round(spread, 4) if vals else None,
                        "consistent": bool(vals) and spread <= 0.08
                        and (ratio_meas is None or abs(ratio_meas - z_hi / z_lo) / (z_hi / z_lo) <= 0.10)})
    return out


def evaluate(path: Path) -> dict:
    rows, rec = load_rows(path)
    W, H = int(rows[0][2]), int(rows[0][3])
    frames, reasons = [], {}
    for r in rows:
        f = frame_items(r, int(r[2]), int(r[3]))
        f["W"], f["H"] = int(r[2]), int(r[3])
        for x in f["reasons"]:
            reasons[x] = reasons.get(x, 0) + 1
        frames.append(f)
    usable = {"rows": len(rows), "clean_ball": sum("ball" in f for f in frames), "ref1": sum("u_r1" in f for f in frames),
              "one_goal": sum("goal" in f for f in frames), "both_goals": sum("goal_pair" in f for f in frames),
              "rejected_reasons": reasons}
    par = parallax(frames)
    dl = dolly(frames)
    org = origin_and_validation(frames, dl)
    spacing = goal_spacing(frames)
    vert = vertical(frames)
    pp = principal_point(frames, par.get("k1_if_goal_edges_in_plane"))
    hyp = hypotheses(spacing, vert)
    consistent = [h for h in hyp if h["consistent"]]
    ranked = sorted((h for h in hyp if h["relative_spread"] is not None), key=lambda h: h["relative_spread"])
    best = ranked[0] if ranked else None
    # a runner-up within 3 points of relative spread is NOT distinguishable from the best
    ambiguous_with = [f"{h['layout']}/{h['inner_edge']}" for h in ranked[1:]
                      if best is not None and h["relative_spread"] - best["relative_spread"] <= 0.03]
    if par.get("left", {}).get("usable") and par.get("right", {}).get("usable"):
        sL, sR = par["left"]["s_k_goal_over_k1"], par["right"]["s_k_goal_over_k1"]
        par["implied_c_left_px"] = round(par["left"]["intercept_px"] / (1 - sL), 1)
        par["implied_c_right_px"] = round(par["right"]["intercept_px"] / (1 - sR), 1)
        par["status"] = "superseded by the dolly model (constant k1 is internally inconsistent when c or spacing disagree)"
    return {"schema": "gsb.screen_world_calibration.v1", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "recording": str(path), "viewport": [W, H], "read_only": True, "approves_nothing": True,
            "arena_mapping": "S.C. Field = cooked map Field_SCField; geometry obfuscated in the build; not mapped in project data",
            "usable_frames": usable, "dolly_model": dl, "origin": org, "parallax_constant_k1": par,
            "goal_spacing": spacing, "vertical": vert, "principal_point_constant_k1": pp, "hypotheses": hyp,
            "consistent_hypotheses": [f"{h['layout']}/{h['inner_edge']}" for h in consistent],
            "best_hypothesis": None if best is None else f"{best['layout']}/{best['inner_edge']}",
            "best_is_consistent": bool(best and best["consistent"]),
            "indistinguishable_from_best": ambiguous_with,
            "verdict": ("no hypothesis consistent" if not (best and best["consistent"]) else
                        "ambiguous: " + ", ".join(ambiguous_with) + " not distinguishable from the best" if ambiguous_with
                        else "one best consistent hypothesis, clearly separated")}


def main(argv: list[str]) -> int:
    out = evaluate(Path(argv[0]))
    dest = ROOT / "evaluation_artifacts" / f"screen_world_calibration_{time.strftime('%Y%m%d-%H%M%S')}.json"
    if dest.exists():
        raise SystemExit(f"refusing to overwrite {dest}")
    dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("usable_frames", "dolly_model", "origin", "goal_spacing", "vertical",
                                          "consistent_hypotheses", "best_hypothesis", "indistinguishable_from_best",
                                          "verdict")}, indent=1))
    for h in out["hypotheses"]:
        print(h["layout"], h["inner_edge"], h["D_cm_estimates"], "spread", h["relative_spread"], "consistent", h["consistent"])
    print("written", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
