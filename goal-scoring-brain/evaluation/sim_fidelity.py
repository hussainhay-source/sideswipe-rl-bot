"""Sim-to-real fidelity audit for S.C. Field (measurement only).

What this module does
---------------------
1. **Real game** (``measure_real``): replays the S.C. Field TEST RUN record
   (``run_20261205-233946_test.json``, schema v3) through the APPROVED runtime
   calibration (``live/approved_runtime_values.json`` -> ``scfield_calibration``,
   read only) exactly the way ``tests/test_calibration_pipeline.py`` does, and
   keeps only frames the calibration marks **VERIFIED**.  From those frames it
   measures gravity, bounces, speeds, car kinematics, kickoffs, sizes and goal
   geometry, each with its sample size and uncertainty.
2. **Simulator** (``measure_sim``): drives the training physics
   (``envs.action_v2_env.ActionV2Env(arena="scfield")`` = vendored PhysicsGym +
   GSB ``MechanicsVehicle``) with scripted controls and measures the same
   quantities the same way.
3. ``compare`` puts both side by side; ``main`` writes the results JSON to
   ``evaluation_artifacts/sim_fidelity_<timestamp>/``.

Nothing is modified: the simulator, envs, mechanics, live, approvals and the
records are only read.  No image is written; no game, emulator or input is
touched.  Everything is deterministic (fixed seeds; the real-data analysis has
no randomness except the seeded bootstrap).

Conventions
-----------
* World cm, X = 0 at the goal midpoint, Z up from the ground, as the approved
  calibration defines them (``ScFieldCalibration.to_cm``).  The calibration's
  cm-per-ball-diameter is a/7.4461 = 285.98 cm (approved landmark values).
* A real "frame" is a record row whose detection list differs from the previous
  row (identical consecutive detection lists are re-processed copies of the same
  captured image and are dropped; their timestamps would fake a zero velocity).
* Only frames whose vertical reference comes from a goal box seen in the SAME
  frame (``ground_source == "goal"``) are used for vertical kinematics; frames
  whose ground line is carried by the ref1 hold are excluded there (measured:
  the hold drifts by up to ~200 cm while the camera moves).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RECORD_DIR = ROOT / "live_artifacts" / "launcher_runs"
SCFIELD_RECORD = ROOT / "live" / "calibration_evidence" / "run_20261205-233946_test.json"
OTHER_RECORDS = (
    RECORD_DIR / "run_20261205-224406_test.json",
    RECORD_DIR / "run_20261205-225215_test.json",
)
APPROVALS = ROOT / "live" / "approved_runtime_values.json"
ARTIFACT_ROOT = ROOT / "evaluation_artifacts"

# Analysis settings (fixed a priori; reported in the results).
SETTINGS = {
    "max_gap_s": 0.12,              # a run of frames breaks at a larger gap
    "gravity_min_window_s": 0.6,    # parabola windows at least this long ...
    "gravity_min_points": 12,
    "gravity_max_rms_cm": 20.0,     # ... with a vertical residual RMS at most this
    "gravity_max_x_rms_cm": 40.0,   # and a straight horizontal track
    "gravity_min_height_cm": 250.0,  # ball centre above any floor contact
    "speed_window_s": 0.15,
    "speed_min_points": 5,
    "speed_max_rms_cm": 25.0,
    "car_speed_window_s": 0.2,
    "car_grounded_max_bottom_cm": 100.0,
    "car_away_from_wall_cm": 1800.0,
    "bounce_side_window_s": 0.2,
    "bounce_min_points_side": 3,
    "bounce_min_approach_cm_s": 300.0,
    "bootstrap_seed": 20261207,
    "bootstrap_n": 2000,
}


# =============================================================================
# small numerics
# =============================================================================
def polyfit(t: np.ndarray, y: np.ndarray, deg: int) -> dict[str, Any]:
    """Least squares ``y = c0 + c1 t + c2 t^2`` (deg 1 or 2) with standard errors."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    A = np.vstack([t ** k for k in range(deg + 1)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    dof = max(1, len(t) - (deg + 1))
    s2 = float(np.sum(resid ** 2) / dof)
    try:
        cov = s2 * np.linalg.inv(A.T @ A)
        se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    except np.linalg.LinAlgError:
        se = np.full(deg + 1, np.nan)
    return {"coef": coef, "se": se, "rms": float(np.sqrt(np.mean(resid ** 2))),
            "max_abs_resid": float(np.max(np.abs(resid))) if len(resid) else 0.0}


def robust_summary(values: Sequence[float], *, seed: int = SETTINGS["bootstrap_seed"],
                   n_boot: int = SETTINGS["bootstrap_n"]) -> dict[str, Any]:
    """n, median, IQR, mean, sd, and a seeded bootstrap 95% CI of the median."""
    v = np.asarray([x for x in values if x is not None and math.isfinite(x)], float)
    if v.size == 0:
        return {"n": 0}
    out = {"n": int(v.size), "median": float(np.median(v)), "mean": float(np.mean(v)),
           "sd": float(np.std(v, ddof=1)) if v.size > 1 else None,
           "p25": float(np.percentile(v, 25)), "p75": float(np.percentile(v, 75)),
           "min": float(v.min()), "max": float(v.max())}
    if v.size >= 3:
        rng = np.random.default_rng(seed)
        meds = np.median(rng.choice(v, size=(n_boot, v.size), replace=True), axis=1)
        out["median_ci95"] = [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]
    return out


def _r(x: Any, nd: int = 1) -> Any:
    """Round floats (recursively) for the JSON report."""
    if isinstance(x, float):
        return round(x, nd) if math.isfinite(x) else None
    if isinstance(x, (np.floating,)):
        return _r(float(x), nd)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, dict):
        return {k: _r(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_r(v, nd) for v in x]
    return x


# =============================================================================
# real data: replay through the approved calibration
# =============================================================================
@dataclass
class Sample:
    """One VERIFIED, de-duplicated real frame (world cm)."""

    t: float                                   # capture timestamp (s, record clock)
    frame: int
    zoom_source: str
    ground_source: str                         # "goal" or "ref1_hold:..."
    cm_per_diam: float
    ball: Optional[tuple[float, float, str]] = None          # (x, z centre, ball_filter)
    ball_box_diam: Optional[tuple[float, float]] = None      # box (w, h) in ball diameters (zoom units)
    player: Optional[tuple[float, float, float]] = None      # (x centre, z centre, z bottom of box)
    opponent: Optional[tuple[float, float, float]] = None
    player_box_diam: Optional[tuple[float, float]] = None
    opponent_box_diam: Optional[tuple[float, float]] = None
    goals: list[dict[str, float]] = field(default_factory=list)

    @property
    def goal_ground(self) -> bool:
        return self.ground_source == "goal"


def load_record(path: Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["metrics"]["extra"]["calibration_inputs"]


def load_approved_params():
    from live.scfield_calibration import ScFieldCalibrationParams

    raw = json.loads(APPROVALS.read_text(encoding="utf-8"))
    return ScFieldCalibrationParams(**raw["scfield_calibration"]), raw


def replay_record(path: Path = SCFIELD_RECORD, *, row_slice: Optional[slice] = None,
                  params: Any = None) -> tuple[list[Sample], dict[str, Any]]:
    """Replay the record rows through the approved calibration.

    Mirrors ``tests/test_calibration_pipeline.py``: row[0] frame index, row[1]
    timestamp, row[2:4] viewport, row[16] detection records.  Returns the
    VERIFIED de-duplicated samples and replay statistics.
    """
    from live.scfield_calibration import ScFieldCalibration

    if params is None:
        params, _raw = load_approved_params()
    ci = load_record(path)
    rows = ci["rows"]
    if row_slice is not None:
        rows = rows[row_slice]
    has_dets = "detections" in ci.get("columns", [])
    cal = ScFieldCalibration(params, approved=True)
    samples: list[Sample] = []
    states: dict[str, int] = {}
    prev_key = None
    duplicates = 0
    ts = []
    for r in rows:
        dets = (r[16] or []) if has_dets and len(r) > 16 else None
        key = json.dumps(dets) if dets is not None else None
        if dets is not None and key == prev_key:
            duplicates += 1           # the same captured image processed twice
            continue
        prev_key = key
        ts.append(float(r[1]))
        cal.begin_frame(frame_index=r[0], timestamp_s=r[1], viewport=(r[2], r[3]))
        cal.update(detections=dets)
        states[cal.state] = states.get(cal.state, 0) + 1
        if not cal.valid:
            continue
        t = cal._t                    # the calibration's per-frame transform (read only)
        d = float(t["d"])
        s = Sample(t=float(r[1]), frame=int(r[0]), zoom_source=str(t["zoom_source"]),
                   ground_source=str(t["ground_source"]).split(":")[0], cm_per_diam=float(t["D_cm"]))
        for det in dets:
            cls, conf, x1, y1, x2, y2, bf, assoc = det[:8]
            u, v = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            if cls == "ball" and assoc == "ball_track" and s.ball is None:
                X, Z = cal.to_cm(u, v)
                s.ball = (float(X), float(Z), str(bf))
                s.ball_box_diam = ((x2 - x1) / d, (y2 - y1) / d)
            elif cls == "car" and assoc in ("player", "opponent") and getattr(s, assoc) is None:
                X, Zc = cal.to_cm(u, v)
                _X, Zb = cal.to_cm(u, y2)
                setattr(s, assoc, (float(X), float(Zc), float(Zb)))
                setattr(s, assoc + "_box_diam", ((x2 - x1) / d, (y2 - y1) / d))
            elif cls == "goal" and (conf or 0.0) >= 0.7:
                edge_px = x2 if u < r[2] / 2 else x1
                s.goals.append({"bottom_z_cm": float(cal.to_cm(u, y2)[1]), "top_z_cm": float(cal.to_cm(u, y1)[1]),
                                "height_diam": float((y2 - y1) / d), "inner_edge_x_cm": float(cal.world_x_cm(edge_px)),
                                "clipped": bool(y1 <= 3 or y2 >= r[3] - 3 or x1 <= 3 or x2 >= r[2] - 3)})
        samples.append(s)
    dt = np.diff(ts) if len(ts) > 1 else np.array([0.0])
    stats = {
        "record": Path(path).name,
        "schema": ci.get("schema"),
        "rows": len(rows),
        "duplicate_rows_dropped": duplicates,
        "unique_frames": len(ts),
        "duration_s": float(ts[-1] - ts[0]) if len(ts) > 1 else 0.0,
        "unique_frame_interval_s_p50": float(np.median(dt)),
        "unique_frame_interval_s_p95": float(np.percentile(dt, 95)),
        "calibration_states": states,
        "verified": len(samples),
        "verified_goal_ground": sum(1 for s in samples if s.goal_ground),
        "verified_with_ball": sum(1 for s in samples if s.ball),
        "verified_with_player": sum(1 for s in samples if s.player),
        "verified_with_opponent": sum(1 for s in samples if s.opponent),
        "has_detection_records": has_dets,
    }
    return samples, stats


def record_inventory() -> list[dict[str, Any]]:
    """Every TEST RUN record named in the brief, and why it is or is not usable."""
    out = []
    for p in (SCFIELD_RECORD,) + OTHER_RECORDS:
        if not p.is_file():
            out.append({"record": p.name, "present": False})
            continue
        ci = load_record(p)
        rows = ci["rows"]
        has_dets = "detections" in ci.get("columns", [])
        entry = {"record": p.name, "present": True, "schema": ci.get("schema"), "rows": len(rows),
                 "duration_s": round(float(rows[-1][1] - rows[0][1]), 2), "has_detection_records": has_dets}
        if not has_dets:
            entry["usable_for_metric_measurement"] = False
            entry["reason"] = ("schema v2 has no per-frame detection records (no goal boxes): the approved "
                               "S.C. Field calibration can never reach VERIFIED (no vertical reference, no goal "
                               "landmark); the arena of this record is also not confirmed as S.C. Field")
        else:
            entry["usable_for_metric_measurement"] = True
        out.append(entry)
    return out


# -----------------------------------------------------------------------------
# series helpers
# -----------------------------------------------------------------------------
def _series(samples: Sequence[Sample], obj: str, *, goal_ground: bool = True) -> dict[str, np.ndarray]:
    """Time series of one object over VERIFIED frames (x, z centre[, z bottom])."""
    t, x, z, zb, hw = [], [], [], [], []
    for s in samples:
        if goal_ground and not s.goal_ground:
            continue
        v = getattr(s, obj)
        if v is None:
            continue
        t.append(s.t)
        x.append(v[0])
        z.append(v[1])
        zb.append(v[2] if obj != "ball" else v[1])
        box = getattr(s, obj + "_box_diam")
        hw.append(box[1] / box[0] if box and box[0] > 0 else float("nan"))
    return {"t": np.asarray(t), "x": np.asarray(x), "z": np.asarray(z), "zb": np.asarray(zb),
            "h_over_w": np.asarray(hw)}


def _runs(t: np.ndarray, max_gap: float = SETTINGS["max_gap_s"]) -> list[tuple[int, int]]:
    """Index ranges [i, j) of consecutive frames without a gap above ``max_gap``."""
    if len(t) == 0:
        return []
    out, start = [], 0
    for k in range(1, len(t)):
        if t[k] - t[k - 1] > max_gap:
            out.append((start, k))
            start = k
    out.append((start, len(t)))
    return out


# -----------------------------------------------------------------------------
# gravity
# -----------------------------------------------------------------------------
def real_gravity(samples: Sequence[Sample], t0: float = 0.0, *, max_rms_cm: Optional[float] = None,
                 sensitivity: bool = True) -> dict[str, Any]:
    """Ball free-flight parabolas: greedy longest non-overlapping windows.

    A window qualifies if it is at least 0.6 s / 12 frames long, has no gap
    over 0.12 s, the ball centre stays above 250 cm, the vertical parabola
    residual RMS is <= 20 cm and the horizontal track is straight (RMS <= 40
    cm).  The gate is on fit quality only, never on the fitted g.  With
    ``sensitivity`` the median is also reported for RMS gates of 15 and 25 cm.
    """
    S = dict(SETTINGS)
    if max_rms_cm is not None:
        S["gravity_max_rms_cm"] = float(max_rms_cm)
    ser = _series(samples, "ball")
    t, x, z = ser["t"], ser["x"], ser["z"]
    cands = []
    for i0, j0 in _runs(t):
        for i in range(i0, j0):
            for j in range(i + S["gravity_min_points"], j0 + 1):
                if t[j - 1] - t[i] < S["gravity_min_window_s"]:
                    continue
                if z[i:j].min() < S["gravity_min_height_cm"]:
                    break
                tt = t[i:j] - t[i]
                fz = polyfit(tt, z[i:j], 2)
                fx = polyfit(tt, x[i:j], 1)
                if fz["rms"] <= S["gravity_max_rms_cm"] and fx["rms"] <= S["gravity_max_x_rms_cm"]:
                    cands.append((t[j - 1] - t[i], i, j, fz, fx))
    cands.sort(key=lambda c: (-c[0], c[1]))
    used = np.zeros(len(t), bool)
    windows = []
    for dur, i, j, fz, fx in cands:
        if used[i:j].any():
            continue
        used[i:j] = True
        g = -2.0 * fz["coef"][2]
        windows.append({"t_start_s": float(t[i] - t0), "duration_s": float(dur), "n": int(j - i),
                        "g_cm_s2": float(g), "g_se": float(2.0 * fz["se"][2]), "rms_z_cm": fz["rms"],
                        "rms_x_cm": fx["rms"], "z0_cm": float(fz["coef"][0]), "vz0_cm_s": float(fz["coef"][1]),
                        "vx_cm_s": float(fx["coef"][1]), "z_min_cm": float(z[i:j].min()), "z_max_cm": float(z[i:j].max()),
                        "t_rel_s": [round(float(v), 4) for v in (t[i:j] - t[i])]})
    windows.sort(key=lambda w: w["t_start_s"])
    g = np.array([w["g_cm_s2"] for w in windows])
    se = np.array([w["g_se"] for w in windows])
    out: dict[str, Any] = {"windows": windows, "summary": robust_summary(g)}
    if len(g) >= 2:
        w = 1.0 / se ** 2
        mean = float(np.sum(w * g) / np.sum(w))
        out["weighted_mean"] = mean
        out["weighted_mean_se"] = float(1.0 / np.sqrt(np.sum(w)))
        out["chi2_per_dof"] = float(np.sum(w * (g - mean) ** 2) / (len(g) - 1))
        # Is the effective downward acceleration speed dependent (drag-like)?
        fast = [w_["g_cm_s2"] for w_ in windows if w_["vz0_cm_s"] < -600]
        slow = [w_["g_cm_s2"] for w_ in windows if w_["vz0_cm_s"] >= -600]
        out["by_initial_vz"] = {"vz0_below_-600": robust_summary(fast), "vz0_at_or_above_-600": robust_summary(slow)}
    if sensitivity:
        out["gate_sensitivity"] = {}
        for gate in (15.0, 25.0):
            r = real_gravity(samples, t0, max_rms_cm=gate, sensitivity=False)["summary"]
            out["gate_sensitivity"][f"rms_gate_{gate:.0f}cm"] = {k: r.get(k) for k in ("n", "median", "median_ci95")}
        zb = [s for s in samples if s.zoom_source == "ball"]
        r = real_gravity(zb, t0, sensitivity=False)["summary"]
        out["gate_sensitivity"]["zoom_from_ball_frames_only"] = {k: r.get(k) for k in ("n", "median", "median_ci95")}
    return out


# -----------------------------------------------------------------------------
# bounces (restitution)
# -----------------------------------------------------------------------------
def _side_velocity(t: np.ndarray, y: np.ndarray, idx: np.ndarray) -> Optional[tuple[float, float, float]]:
    if len(idx) < SETTINGS["bounce_min_points_side"]:
        return None
    tt = t[idx]
    f = polyfit(tt - tt.mean(), y[idx], 1)
    return float(f["coef"][1]), float(f["se"][1]), float(tt.mean())


def real_bounces(samples: Sequence[Sample], g_cm_s2: float, t0: float = 0.0) -> dict[str, Any]:
    """Velocity reversals of the ball at the floor, the end walls and the ceiling.

    For each local extreme of the coordinate normal to the surface, a straight
    line is fitted to <= 0.2 s of frames on each side (>= 3 each); vertical
    velocities are carried to the contact time with ``g_cm_s2`` (the REAL
    gravity estimate).  e = -v_after / v_before.  Car touches near the surface
    cannot be told apart from surface bounces: every event is listed.
    """
    S = SETTINGS
    ser = _series(samples, "ball")
    t, x, z = ser["t"], ser["x"], ser["z"]
    events: dict[str, list[dict[str, Any]]] = {"floor": [], "wall": [], "ceiling": []}
    w = S["bounce_side_window_s"]
    for i0, j0 in _runs(t):
        for k in range(i0, j0):
            tk = t[k]
            win = np.arange(i0, j0)
            near = win[np.abs(t[win] - tk) <= 0.15]
            pre = win[(t[win] < tk - 1e-6) & (t[win] >= tk - w)]
            post = win[(t[win] > tk + 1e-6) & (t[win] <= tk + w)]
            # floor: local minimum of z close to the floor
            if z[k] < 320 and z[k] == z[near].min():
                a, b = _side_velocity(t, z, pre), _side_velocity(t, z, post)
                if a and b:
                    v_in = a[0] - g_cm_s2 * (tk - a[2])
                    v_out = b[0] + g_cm_s2 * (b[2] - tk)
                    if v_in < -S["bounce_min_approach_cm_s"] and v_out > 0:
                        events["floor"].append({"t_s": float(tk - t0), "x_cm": float(x[k]), "z_cm": float(z[k]),
                                                "v_in": v_in, "v_out": v_out, "e": -v_out / v_in})
            # ceiling: local maximum of z near the ceiling
            if z[k] > 2250 and z[k] == z[near].max():
                a, b = _side_velocity(t, z, pre), _side_velocity(t, z, post)
                if a and b:
                    v_in = a[0] - g_cm_s2 * (tk - a[2])
                    v_out = b[0] + g_cm_s2 * (b[2] - tk)
                    if v_in > S["bounce_min_approach_cm_s"] and v_out < 0:
                        events["ceiling"].append({"t_s": float(tk - t0), "x_cm": float(x[k]), "z_cm": float(z[k]),
                                                  "v_in": v_in, "v_out": v_out, "e": -v_out / v_in})
            # end wall: local extreme of x close to |x| = a
            ax = np.abs(x)
            if ax[k] > 1700 and ax[k] == ax[near].max():
                a, b = _side_velocity(t, x, pre), _side_velocity(t, x, post)
                if a and b:
                    sgn = math.copysign(1.0, x[k])
                    v_in, v_out = a[0] * sgn, b[0] * sgn          # positive = toward the wall
                    if v_in > S["bounce_min_approach_cm_s"] and v_out < 0:
                        events["wall"].append({"t_s": float(tk - t0), "x_cm": float(x[k]), "z_cm": float(z[k]),
                                               "v_in": v_in, "v_out": -v_out, "e": -v_out / v_in,
                                               "surface": "block_face" if z[k] < 748 else (
                                                   "goal_mouth_band" if z[k] < 1796 else "wall_above_goal")})
    return {k: {"events": v, "summary": robust_summary([e["e"] for e in v])} for k, v in events.items()}


# -----------------------------------------------------------------------------
# speeds
# -----------------------------------------------------------------------------
def _window_speeds(t: np.ndarray, x: np.ndarray, z: np.ndarray, window_s: float, min_pts: int,
                   max_rms: float, *, step: int = 1) -> list[dict[str, float]]:
    out = []
    for i0, j0 in _runs(t):
        for i in range(i0, j0, step):
            j = i
            while j < j0 and t[j] - t[i] <= window_s + 1e-9:
                j += 1
            if j - i < min_pts:
                continue
            tt = t[i:j] - t[i:j].mean()
            fx, fz = polyfit(tt, x[i:j], 1), polyfit(tt, z[i:j], 1)
            if max(fx["rms"], fz["rms"]) > max_rms:
                continue
            vx, vz = float(fx["coef"][1]), float(fz["coef"][1])
            out.append({"t": float(t[i:j].mean()), "vx": vx, "vz": vz, "speed": math.hypot(vx, vz),
                        "x": float(x[i:j].mean()), "z": float(z[i:j].mean()), "n": int(j - i)})
    return out


def _pct(values: Sequence[float], qs=(50, 90, 95, 99, 100)) -> dict[str, float]:
    v = np.asarray(values, float)
    if v.size == 0:
        return {}
    return {f"p{q}": float(np.percentile(v, q)) for q in qs} | {"n_windows": int(v.size)}


def real_ball_speed(samples: Sequence[Sample]) -> dict[str, Any]:
    S = SETTINGS
    ser = _series(samples, "ball")
    win = _window_speeds(ser["t"], ser["x"], ser["z"], S["speed_window_s"], S["speed_min_points"],
                         S["speed_max_rms_cm"])
    # noise floor: the same estimator on the resting kickoff ball
    rest = [w["speed"] for w in win if w["z"] < 170 and abs(w["x"]) < 300 and w["speed"] < 120]
    above_soft = [w for w in win if w["speed"] > 1380.0]
    # persistence of fast balls: the HORIZONTAL speed 0.2-0.3 s after a window
    # above 1600 cm/s, in the same run of frames, staying away from the walls
    # (horizontal speed is unaffected by gravity; the sim soft cap would bleed
    # it toward 1380 with a 45 ms time constant)
    persist = []
    runs = _runs(ser["t"])
    run_of = {}
    for n, (i, j) in enumerate(runs):
        for k in range(i, j):
            run_of[float(ser["t"][k])] = n
    by_t = sorted(win, key=lambda w: w["t"])
    last_t = -1e9
    for w in by_t:
        if abs(w["vx"]) < 1600 or abs(w["x"]) > 1500 or w["t"] - last_t < 0.3:
            continue
        later = [u for u in by_t if 0.2 <= u["t"] - w["t"] <= 0.3 and abs(u["x"]) < 1900
                 and math.copysign(1, u["vx"]) == math.copysign(1, w["vx"])]
        if later:
            u = later[0]
            persist.append({"t": w["t"], "vx0": w["vx"], "vx_later": u["vx"], "dt_s": u["t"] - w["t"],
                            "ratio": abs(u["vx"]) / abs(w["vx"])})
            last_t = w["t"]
    return {"speed_cm_s": _pct([w["speed"] for w in win]),
            "horizontal_speed_cm_s": _pct([abs(w["vx"]) for w in win]),
            "resting_ball_noise_speed_cm_s": _pct(rest, (50, 95)),
            "fraction_windows_above_sim_soft_cap_1380": (len(above_soft) / len(win)) if win else None,
            "fast_ball_persistence": {"events": persist,
                                      "ratio": robust_summary([p["ratio"] for p in persist])},
            "fastest_windows": sorted(win, key=lambda w: -w["speed"])[:5]}


def real_car_kinematics(samples: Sequence[Sample], t0: float = 0.0) -> dict[str, Any]:
    """Ground speeds, wall climbs and jumps of both cars (VERIFIED, goal ground)."""
    S = SETTINGS
    out: dict[str, Any] = {}
    all_ground = []
    climbs = []
    jumps = []
    for who in ("player", "opponent"):
        ser = _series(samples, who)
        t, x, zb, hw = ser["t"], ser["x"], ser["zb"], ser["h_over_w"]
        if len(t) < 5:
            continue
        # resting baseline of the box bottom (ground line offset of the detector box)
        base = float(np.median(zb[(np.abs(x) < S["car_away_from_wall_cm"]) & (zb < S["car_grounded_max_bottom_cm"])]))
        win = _window_speeds(t, x, zb, S["car_speed_window_s"], 5, S["speed_max_rms_cm"])
        ground = [w for w in win if w["z"] < S["car_grounded_max_bottom_cm"] and abs(w["x"]) < S["car_away_from_wall_cm"]
                  and abs(w["vz"]) < 250]
        all_ground += [abs(w["vx"]) for w in ground]
        out[who] = {"ground_speed_cm_s": _pct([abs(w["vx"]) for w in ground]), "box_bottom_rest_cm": base}
        # wall climbs: at an end wall (not deep in the goal), starting near the
        # ground and rising >= 300 cm.  The detector box's height/width tells
        # the car's attitude: ~0.4 when it stands on its wheels, > 1 when it is
        # rotated onto a vertical wall.
        a_goal = 2129.4575 + 250.0
        for i0, j0 in _runs(t):
            i = i0
            while i < j0:
                if 1850 < abs(x[i]) < a_goal and zb[i] < 300:
                    j = i
                    while j < j0 and 1850 < abs(x[j]) < a_goal:
                        j += 1
                    if j - i >= 10 and t[j - 1] - t[i] >= 0.4 and zb[i:j].max() - zb[i] >= 300:
                        f = polyfit(t[i:j] - t[i], zb[i:j], 2)
                        climbs.append({"who": who, "t_start_s": float(t[i] - t0), "duration_s": float(t[j - 1] - t[i]),
                                       "n": int(j - i), "x_mean_cm": float(np.mean(x[i:j])),
                                       "z_from_cm": float(zb[i]), "z_max_cm": float(zb[i:j].max()),
                                       "vz0_cm_s": float(f["coef"][1]), "accel_z_cm_s2": float(2 * f["coef"][2]),
                                       "rms_cm": f["rms"], "box_h_over_w_median": float(np.nanmedian(hw[i:j])),
                                       "frames_box_taller_than_wide": int(np.sum(hw[i:j] > 1.0))})
                    i = max(j, i + 1)
                else:
                    i += 1
        # jumps away from the walls: from rest-height frames up and back
        for i0, j0 in _runs(t):
            k = i0
            while k < j0:
                if abs(x[k]) < 1700 and zb[k] > base + 60 and k > i0 and zb[k - 1] <= base + 40:
                    j = k
                    while j < j0 and zb[j] > base + 40 and abs(x[j]) < 1700:
                        j += 1
                    landed = j < j0 and zb[j] <= base + 40
                    if landed and t[j - 1] - t[k] >= 0.25:
                        seg = zb[k:j]
                        a = int(np.argmax(seg))
                        jumps.append({"who": who, "t_start_s": float(t[k - 1] - t0), "airtime_s": float(t[j] - t[k - 1]),
                                      "apex_above_rest_cm": float(seg[a] - base), "t_to_apex_s": float(t[k + a] - t[k - 1]),
                                      "x_cm": float(x[k])})
                    k = max(j, k + 1)
                else:
                    k += 1
    out["both_cars_ground_speed_cm_s"] = _pct(all_ground)
    out["wall_climbs"] = {"events": climbs, "accel_z": robust_summary([c["accel_z_cm_s2"] for c in climbs]),
                          "z_max": robust_summary([c["z_max_cm"] for c in climbs]),
                          "with_vertical_attitude": sum(1 for c in climbs if c["box_h_over_w_median"] > 1.0)}
    # attitude of cars resting at mid-field (reference for the h/w ratio)
    rest_hw = []
    for who in ("player", "opponent"):
        ser = _series(samples, who)
        m = (np.abs(ser["x"]) < 1500) & (ser["zb"] < S["car_grounded_max_bottom_cm"])
        rest_hw += [float(v) for v in ser["h_over_w"][m] if math.isfinite(v)]
    out["grounded_box_h_over_w"] = robust_summary(rest_hw)
    out["jumps"] = {"events": jumps, "apex_above_rest_cm": robust_summary([j["apex_above_rest_cm"] for j in jumps]),
                    "airtime_s": robust_summary([j["airtime_s"] for j in jumps], ),
                    "t_to_apex_s": robust_summary([j["t_to_apex_s"] for j in jumps])}
    return out


# -----------------------------------------------------------------------------
# kickoffs, sizes, goal geometry
# -----------------------------------------------------------------------------
def real_kickoffs(samples: Sequence[Sample], t0: float = 0.0) -> dict[str, Any]:
    """Resting kickoff ball (>= 0.5 s at |x| < 300, z < 180) and the cars around it.

    For each kickoff: ball spawn x, the player's and opponent's spawn x
    (median while the ball rests and the car has not moved), the moment each
    car starts (first frame 40 cm from its spawn), the moment the ball first
    moves (40 cm horizontally or 60 cm up), the distance between the car and
    ball centres at that moment (= front contact distance for a head-on
    ground touch), and the observed resting duration (a LOWER bound of the
    countdown: the record may start or the calibration may verify late).
    """
    ball = [(s.t, s.ball[0], s.ball[1], s) for s in samples if s.ball and s.goal_ground]
    events = []
    i = 0
    while i < len(ball):
        t_i, x_i, z_i, _ = ball[i]
        if abs(x_i) < 300 and z_i < 180:
            j = i
            while j + 1 < len(ball) and abs(ball[j + 1][1] - x_i) < 40 and ball[j + 1][2] < 200 \
                    and ball[j + 1][0] - ball[j][0] < 1.0:
                j += 1
            if ball[j][0] - t_i >= 0.5:
                seg = ball[i:j + 1]
                bx = float(np.median([b[1] for b in seg]))
                bz = float(np.median([b[2] for b in seg]))
                t_rest_end = ball[j][0]
                t_move = ball[j + 1][0] if j + 1 < len(ball) else None
                ev: dict[str, Any] = {"t_rest_start_s": t_i - t0, "rest_observed_s": t_rest_end - t_i,
                                      "ball_x_cm": bx, "ball_z_cm": bz, "n_rest_frames": len(seg),
                                      "t_ball_moves_s": (t_move - t0) if t_move is not None else None}
                # first HORIZONTAL ball motion after the rest (horizontal positions
                # do not depend on the ground line, so every VERIFIED frame counts)
                t_hmove = None
                for s in samples:
                    if s.t > t_rest_end and s.ball and abs(s.ball[0] - bx) > 60:
                        t_hmove = s.t
                        break
                ev["t_ball_moves_horizontally_s"] = (t_hmove - t0) if t_hmove is not None else None
                # the touch time is only bracketed if a VERIFIED ball frame sits
                # close before the first motion (the camera transition at kickoff
                # often leaves seconds without a VERIFIED frame)
                prior = [s.t for s in samples if s.ball and t_rest_end <= s.t < (t_hmove or -1)]
                ev["touch_bracket_s"] = (t_hmove - max(prior)) if (t_hmove and prior) else None
                touch_ok = ev["touch_bracket_s"] is not None and ev["touch_bracket_s"] <= 0.2
                for who in ("player", "opponent"):
                    xs = [getattr(b[3], who)[0] for b in seg if getattr(b[3], who)]
                    if len(xs) < 3:
                        continue
                    spawn = float(np.median(xs))
                    ev[f"{who}_spawn_x_cm"] = spawn
                    ev[f"{who}_spawn_from_ball_cm"] = spawn - bx
                    ev[f"{who}_spawn_n"] = len(xs)
                    ev[f"{who}_rest_box_bottom_cm"] = float(np.median([getattr(b[3], who)[2] for b in seg
                                                                       if getattr(b[3], who)]))
                    # the car starts: first of 3 consecutive frames > 40 cm from its spawn
                    track = [(s.t, getattr(s, who)[0]) for s in samples if getattr(s, who) and s.t >= t_i]
                    start = None
                    for k in range(len(track) - 2):
                        if all(abs(track[k + m][1] - spawn) > 40 for m in range(3)) and track[k + 2][0] - track[k][0] < 0.3:
                            start = track[k][0]
                            break
                    if start is None or start > t_i + 30.0:
                        continue
                    ev[f"{who}_starts_s"] = start - t0
                    # initial acceleration from rest: x(t) over the first 0.6 s
                    pts = [(tt - start, xx) for tt, xx in track if start - 0.2 <= tt <= start + 0.6]
                    if len(pts) >= 8:
                        tt = np.asarray([p[0] for p in pts])
                        f = polyfit(tt, np.asarray([p[1] for p in pts]), 2)
                        if f["rms"] <= 30.0:
                            ev[f"{who}_accel_first_0.6s_cm_s2"] = abs(2 * float(f["coef"][2]))
                            ev[f"{who}_speed_at_0.5s_cm_s"] = abs(float(f["coef"][1] + 2 * f["coef"][2] * 0.5))
                    # fastest 0.2 s window in the first 1.5 s of the kickoff run
                    tt = np.asarray([p[0] for p in track if start <= p[0] <= start + 1.5])
                    xx = np.asarray([p[1] for p in track if start <= p[0] <= start + 1.5])
                    if len(tt) >= 5:
                        w = _window_speeds(tt, xx, np.zeros_like(xx), 0.2, 5, SETTINGS["speed_max_rms_cm"])
                        if w:
                            ev[f"{who}_max_speed_first_1.5s_cm_s"] = max(abs(u["vx"]) for u in w)
                    if touch_ok and t_hmove > start:
                        ev[f"{who}_start_to_ball_moves_s"] = t_hmove - start
                        before = [(tt, xx) for tt, xx in track if t_hmove - 0.1 <= tt < t_hmove]
                        if before:
                            ev[f"{who}_centre_to_ball_at_first_motion_cm"] = abs(before[-1][1] - bx)
                events.append(ev)
            i = j + 1
        else:
            i += 1
    summ = {
        "ball_x_cm": robust_summary([e["ball_x_cm"] for e in events]),
        "ball_rest_z_cm": robust_summary([e["ball_z_cm"] for e in events]),
        "player_spawn_from_ball_cm": robust_summary([abs(e["player_spawn_from_ball_cm"]) for e in events
                                                     if "player_spawn_from_ball_cm" in e]),
        "opponent_spawn_from_ball_cm": robust_summary([abs(e["opponent_spawn_from_ball_cm"]) for e in events
                                                       if "opponent_spawn_from_ball_cm" in e]),
        "rest_observed_s": robust_summary([e["rest_observed_s"] for e in events]),
        "player_start_to_ball_moves_s": robust_summary([e["player_start_to_ball_moves_s"] for e in events
                                                        if "player_start_to_ball_moves_s" in e]),
        "player_accel_first_0.6s_cm_s2": robust_summary([e["player_accel_first_0.6s_cm_s2"] for e in events
                                                         if "player_accel_first_0.6s_cm_s2" in e]),
        "player_speed_at_0.5s_cm_s": robust_summary([e["player_speed_at_0.5s_cm_s"] for e in events
                                                     if "player_speed_at_0.5s_cm_s" in e]),
        "player_max_speed_first_1.5s_cm_s": robust_summary([e["player_max_speed_first_1.5s_cm_s"] for e in events
                                                            if "player_max_speed_first_1.5s_cm_s" in e]),
        "player_rest_box_bottom_cm": robust_summary([e["player_rest_box_bottom_cm"] for e in events
                                                     if "player_rest_box_bottom_cm" in e]),
        "note": ("VERIFIED frames only.  The near layout (car ~1000-1045 cm from the ball) occurs in this record "
                 "only in HORIZONTAL_ONLY frames (t = 56 s and 124 s), so it is not measured here; see "
                 "GSB-SCFIELD-TRAINING-ENV-AUDIT.md (2 near kickoffs, horizontal calibration)."),
    }
    return {"events": events, "summary": summ}


def real_sizes(samples: Sequence[Sample]) -> dict[str, Any]:
    """Drawn sizes from detector boxes (ball diameters x cm per diameter).

    The ball's own size is the calibration's zoom unit, so the drawn ball
    diameter is NOT measured here (it is the approved 285.98 cm by
    construction; the independent geometry routes give 281 +- 2%, see
    GSB-SCFIELD-GEOMETRY-ORIGIN-SCALE.md).  Cars are measured at rest
    (kickoff frames: grounded, upright, side view).
    """
    out: dict[str, Any] = {}
    cm = [s.cm_per_diam for s in samples]
    D = float(np.median(cm)) if cm else float("nan")
    out["cm_per_ball_diameter_approved"] = D
    rest = [s for s in samples if s.ball and abs(s.ball[0]) < 300 and s.ball[1] < 180 and s.zoom_source == "ball"]
    for who in ("player", "opponent"):
        w = [getattr(s, who + "_box_diam")[0] for s in rest if getattr(s, who + "_box_diam")
             and getattr(s, who)[2] < 60]
        h = [getattr(s, who + "_box_diam")[1] for s in rest if getattr(s, who + "_box_diam")
             and getattr(s, who)[2] < 60]
        out[who + "_box_length_cm_at_rest"] = robust_summary([v * D for v in w])
        out[who + "_box_height_cm_at_rest"] = robust_summary([v * D for v in h])
    aspect = [s.ball_box_diam[0] / s.ball_box_diam[1] for s in samples if s.ball_box_diam and s.ball_box_diam[1] > 0]
    out["ball_box_aspect_w_over_h"] = robust_summary(aspect)
    return out


def real_goal_geometry(samples: Sequence[Sample], a_cm: float) -> dict[str, Any]:
    """Elevated goal: box top (zoom from the ball, so not circular), the car
    standing in the goal, and how far a LOW ball gets toward the block face."""
    tops = [g["top_z_cm"] for s in samples if s.zoom_source == "ball" for g in s.goals if not g["clipped"]]
    bottoms = [g["bottom_z_cm"] for s in samples for g in s.goals if not g["clipped"]]
    inner = [abs(g["inner_edge_x_cm"]) for s in samples if s.zoom_source == "ball" for g in s.goals if not g["clipped"]]
    in_goal = []
    for s in samples:
        if not s.goal_ground:
            continue
        for who in ("player", "opponent"):
            c = getattr(s, who)
            if c and abs(c[0]) > a_cm + 250:      # deep in the goal, past its centre line
                in_goal.append(c[2])
    low_ball = [abs(s.ball[0]) for s in samples if s.ball and s.goal_ground and s.ball[1] < 600]
    return {
        "goal_box_top_z_cm (zoom from ball)": robust_summary(tops),
        "goal_box_bottom_z_cm (= vertical reference, circular)": robust_summary(bottoms),
        "goal_inner_edge_abs_x_cm (landmark, circular)": robust_summary(inner),
        "car_box_bottom_z_inside_goal_cm": robust_summary(in_goal),
        "car_box_bottom_z_inside_goal_pct": _pct(in_goal, (5, 10, 25, 50)),
        "low_ball_abs_x_cm (z<600)": _pct(low_ball, (50, 95, 99, 100)),
    }


def measure_real(path: Path = SCFIELD_RECORD) -> dict[str, Any]:
    from envs.scfield_arena import scfield_spec

    spec = scfield_spec()
    samples, stats = replay_record(path)
    t0 = load_record(path)["rows"][0][1]
    grav = real_gravity(samples, t0)
    g_real = grav["summary"].get("median", 882.0)
    # vertical noise of a resting ball / resting cars (goal ground only)
    rest_ball = [s.ball for s in samples if s.ball and s.goal_ground and abs(s.ball[0]) < 300 and s.ball[1] < 180]
    noise = {"resting_ball_n": len(rest_ball),
             "resting_ball_x_sd_cm": float(np.std([b[0] for b in rest_ball])) if rest_ball else None,
             "resting_ball_z_sd_cm": float(np.std([b[1] for b in rest_ball])) if rest_ball else None,
             "resting_ball_z_median_cm": float(np.median([b[1] for b in rest_ball])) if rest_ball else None}
    return {
        "inventory": record_inventory(),
        "replay": stats,
        "noise": noise,
        "gravity": grav,
        "bounces": real_bounces(samples, g_real, t0),
        "ball_speed": real_ball_speed(samples),
        "cars": real_car_kinematics(samples, t0),
        "kickoffs": real_kickoffs(samples, t0),
        "sizes": real_sizes(samples),
        "goal": real_goal_geometry(samples, spec.half_width_cm),
    }


# =============================================================================
# simulator probes (ActionV2Env, S.C. Field)
# =============================================================================
NOOP = (1, 0, 0, 0, 0, 0)


def _act(drive: int = 0, jump: int = 0, boost: int = 0, flip: int = 0) -> np.ndarray:
    """Action V2: drive -1/0/+1 -> index 0/1/2."""
    return np.asarray([drive + 1, jump, boost, flip, 0, 0], dtype=np.int64)


def _sim_env(seed: int = 0):
    from envs.action_v2_env import ActionV2Env

    env = ActionV2Env(arena="scfield", team="blue", opponent="none", episode_seconds=120.0, max_goals=99)
    env.reset(seed=seed)
    return env


def _place_ball(env, x: float, y: float, vx: float = 0.0, vy: float = 0.0) -> None:
    from Box2D import b2Vec2
    from sideswipe.world import vec_to_m

    env.ball.transform = (vec_to_m(x, y), 0.0)
    env.ball.linearVelocity = b2Vec2(vx / 100.0, vy / 100.0)
    env.ball.angularVelocity = 0.0
    env.ball.awake = True


def _park_cars(env, *, blue=(-1500.0, 30.0), orange=(1500.0, 30.0)) -> None:
    env.cars["blue"].reset(blue[0], blue[1], 0.0)
    env.cars["orange"].reset(orange[0], orange[1], math.pi)


def sim_gravity() -> dict[str, Any]:
    env = _sim_env()
    _park_cars(env)
    _place_ball(env, 0.0, 1500.0)
    t, z = [], []
    for k in range(15):
        env.step(np.asarray(NOOP))
        t.append((k + 1) * env.dt_s)
        z.append(env.ball_cm()[1])
    g_ball = -2.0 * polyfit(np.asarray(t), np.asarray(z), 2)["coef"][2]
    # car: placed in the air, no input
    env = _sim_env()
    car = env.cars["blue"]
    car.set_pose(0.0, 1500.0, 0.0, grounded=False)
    _place_ball(env, -1500.0, 2000.0)
    t, z = [], []
    for k in range(12):
        env.step(np.asarray(NOOP))
        t.append((k + 1) * env.dt_s)
        z.append(car.to_cm()[1])
    g_car = -2.0 * polyfit(np.asarray(t), np.asarray(z), 2)["coef"][2]
    from sideswipe.data import CFG

    return {"ball_g_cm_s2": float(g_ball), "car_g_cm_s2": float(g_car),
            "source": "Box2D world gravity 9.8 m/s2 x ball gravity_scale "
                      f"{CFG['ball']['gravity_scale']}; car: hard-coded 980 cm/s2 in the vehicle model",
            "physics_json_gravity_cm_s2": CFG["engine"]["gravity_cm_s2"]}


def sim_matched_gravity(windows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Replay every real free-flight window in the simulator.

    The sim ball starts with the window's fitted initial state (z0, vz0, vx;
    x placed so it cannot reach a wall), is stepped at the sim's 30 Hz, its
    height is interpolated at the REAL sample times and fitted with the same
    parabola.  This includes the sim's soft speed cap (1380 cm/s, drag "opposing
    gravity"), so the comparison is like for like: g_fit_real - g_fit_sim.
    """
    out = []
    for w in windows:
        env = _sim_env()
        _park_cars(env, blue=(-1900.0, 30.0), orange=(1900.0, 30.0))
        dur = w["duration_s"]
        x0 = -math.copysign(min(1500.0, abs(w["vx_cm_s"]) * dur / 2.0), w["vx_cm_s"])
        _place_ball(env, x0, w["z0_cm"], w["vx_cm_s"], w["vz0_cm_s"])
        ts, zs, ok = [0.0], [w["z0_cm"]], True
        n_steps = int(math.ceil(dur / env.dt_s)) + 1
        for k in range(n_steps):
            env.step(np.asarray(NOOP))
            x, z = env.ball_cm()
            ts.append((k + 1) * env.dt_s)
            zs.append(z)
            if z < 160.0 or z > 2683.4 - 160.0 or abs(x) > 1950.0:
                ok = False
                break
        entry = {"t_start_s": w["t_start_s"], "g_fit_real": w["g_cm_s2"], "valid": ok}
        if ok:
            zi = np.interp(np.asarray(w["t_rel_s"]), np.asarray(ts), np.asarray(zs))
            g_sim = -2.0 * polyfit(np.asarray(w["t_rel_s"]), zi, 2)["coef"][2]
            entry.update(g_fit_sim=float(g_sim), diff=float(w["g_cm_s2"] - g_sim),
                         diff_in_se=float((w["g_cm_s2"] - g_sim) / w["g_se"]) if w["g_se"] > 0 else None)
        out.append(entry)
    valid = [e for e in out if e["valid"]]
    return {"windows": out, "diff_real_minus_sim": robust_summary([e["diff"] for e in valid]),
            "g_fit_sim": robust_summary([e["g_fit_sim"] for e in valid]),
            "fraction_within_2se": (sum(1 for e in valid if abs(e["diff_in_se"]) <= 2) / len(valid)) if valid else None}


def _bounce(env, axis: int, toward: float, steps: int = 60) -> dict[str, float]:
    """Run until the velocity component on ``axis`` flips sign; return in/out speeds
    from the simulator state one step before and after the contact."""
    prev = env.ball_velocity_cm()
    for _ in range(steps):
        env.step(np.asarray(NOOP))
        v = env.ball_velocity_cm()
        if prev[axis] * toward > 0 and v[axis] * toward < 0:
            return {"v_in": abs(prev[axis]), "v_out": abs(v[axis]), "e": abs(v[axis]) / abs(prev[axis])}
        prev = v
    return {}


def sim_restitution() -> dict[str, Any]:
    out = {}
    for name, start, vel, axis, toward in (
        ("floor_drop_1000cm", (0.0, 1000.0), (0.0, 0.0), 1, -1.0),
        ("floor_fast_-1400", (0.0, 600.0), (0.0, -1400.0), 1, -1.0),
        ("block_face_z400_vx1000", (1600.0, 400.0), (1000.0, 0.0), 0, 1.0),
        ("wall_above_goal_z2250_vx1000", (1600.0, 2250.0), (1000.0, 0.0), 0, 1.0),
        ("ceiling_vz1200", (0.0, 1900.0), (0.0, 1200.0), 1, 1.0),
    ):
        env = _sim_env()
        _park_cars(env, blue=(-1800.0, 30.0), orange=(-1500.0, 30.0))
        _place_ball(env, start[0], start[1], vel[0], vel[1])
        out[name] = _bounce(env, axis, toward)
    from sideswipe.data import CFG

    out["source"] = (f"ball restitution {CFG['ball']['restitution']}, static-level override "
                     f"{CFG['ball']['static_level_restitution_override']} (GameContactListener.PreSolve)")
    return out


def sim_ball_speed() -> dict[str, Any]:
    """The soft/hard ball speed caps in action, and the fastest car hits."""
    from sideswipe.data import CFG

    env = _sim_env()
    _park_cars(env, blue=(-1800.0, 30.0), orange=(-1500.0, 30.0))
    _place_ball(env, -1000.0, 1300.0, 3500.0, 0.0)
    speeds = []
    for _ in range(15):
        env.step(np.asarray(NOOP))
        speeds.append(math.hypot(*env.ball_velocity_cm()))
    out = {"launched_3500_speed_after_steps": {f"{(k + 1) * 33}ms": round(s, 1) for k, s in enumerate(speeds) if k in (0, 2, 5, 14)},
           "hard_cap_cm_s": CFG["ball"]["hard_velocity_cap_cm_s"], "soft_cap_cm_s": CFG["ball"]["soft_velocity_cap_cm_s"],
           "soft_cap_drag_rate_per_s": CFG["calibration"]["ball_soft_cap_drag_rate_per_s"]}
    # the same persistence measure as the real data: horizontal speed 0.25 s after 2000 cm/s
    env = _sim_env()
    _park_cars(env, blue=(-1800.0, 30.0), orange=(-1500.0, 30.0))
    _place_ball(env, -1200.0, 1300.0, 2000.0, 0.0)
    env.step(np.asarray(NOOP))
    vx0 = env.ball_velocity_cm()[0]
    for _ in range(7):
        env.step(np.asarray(NOOP))
    vx1 = env.ball_velocity_cm()[0]
    out["fast_ball_persistence"] = {"vx0": vx0, "vx_after_0.233s": vx1, "ratio": vx1 / vx0,
                                    "launched_vx": 2000.0}
    # car hits: drive (no boost / boost) into a resting ball from 1200 cm away
    hits = {}
    for label, boost in (("drive", 0), ("boost", 1)):
        env = _sim_env()
        _park_cars(env, blue=(-1300.0, 30.0), orange=(1900.0, 30.0))
        _place_ball(env, 0.0, 153.0)
        peak = 0.0
        for _ in range(90):
            env.step(_act(drive=1, boost=boost))
            peak = max(peak, math.hypot(*env.ball_velocity_cm()))
        hits[label] = round(peak, 1)
    out["peak_ball_speed_after_ground_hit_cm_s"] = hits
    return out


def sim_car_drive() -> dict[str, Any]:
    out = {}
    for label, boost in (("no_boost", 0), ("boost", 1)):
        env = _sim_env()
        car = env.cars["blue"]
        _park_cars(env, blue=(-2000.0, 30.0), orange=(2000.0, 30.0))
        _place_ball(env, 1500.0, 2300.0)
        for _ in range(3):
            env.step(np.asarray(NOOP))
        x0 = car.to_cm()[0]
        t, v, x = [], [], []
        for k in range(75):
            env.step(_act(drive=1, boost=boost))
            t.append((k + 1) * env.dt_s)
            v.append(car.vel[0])
            x.append(car.to_cm()[0] - x0)
            if car.to_cm()[0] > 1900:
                break
        v = np.asarray(v)
        f = polyfit(np.asarray(t[:15]), np.asarray(x[:15]), 2)
        out[label] = {"max_speed_cm_s": float(v.max()),
                      "t_to_1000_cm_s": float(t[int(np.argmax(v >= 1000))]) if (v >= 1000).any() else None,
                      "t_to_1400_cm_s": float(t[int(np.argmax(v >= 1400))]) if (v >= 1400).any() else None,
                      "speed_at_0.5s": float(v[14]), "distance_at_0.5s_cm": float(x[14]),
                      "accel_fit_first_0.5s_cm_s2": float(2 * f["coef"][2])}
    from sideswipe.data import CFG

    out["source"] = {"max_drive_speed_cm_s": CFG["vehicle"]["drive"]["max_drive_speed_cm_s"],
                     "boost_speed_cap_cm_s (CALIBRATED, not extracted)": CFG["boost"]["speed_cap_cm_s"],
                     "boost_accel_cm_s2 (CALIBRATED)": CFG["boost"]["acceleration_cm_s2"],
                     "car_hard_cap_cm_s": CFG["vehicle"]["drive"]["hard_velocity_cap_cm_s"]}
    return out


def sim_jump() -> dict[str, Any]:
    """Apex of the car's lowest point above its resting height (as the real box bottom)."""
    out = {}
    plans = {
        "tap_1_step": [1] + [0] * 60,
        "hold_0.33s": [1] * 10 + [0] * 60,
        "double_jump_neutral": [1] * 8 + [0] * 2 + [1] * 6 + [0] * 60,
    }
    for name, plan in plans.items():
        env = _sim_env()
        car = env.cars["blue"]
        _park_cars(env, blue=(-500.0, 30.0), orange=(1900.0, 30.0))
        _place_ball(env, 1500.0, 2300.0)
        for _ in range(3):
            env.step(np.asarray(NOOP))

        def low():
            xmin, xmax, ymin, ymax = car._rotated_extents()
            return car.to_cm()[1] + ymin

        rest = low()
        hs, ts = [], []
        for k, j in enumerate(plan):
            env.step(_act(jump=j))
            hs.append(low() - rest)
            ts.append((k + 1) * env.dt_s)
            if k > 5 and car.grounded:
                break
        a = int(np.argmax(hs))
        out[name] = {"apex_above_rest_cm": float(hs[a]), "t_to_apex_s": float(ts[a]), "airtime_s": float(ts[-1])}
    return out


def sim_wall_climb() -> dict[str, Any]:
    """Drive (with boost) at the end wall from mid-field: does the car climb it?"""
    env = _sim_env()
    car = env.cars["blue"]
    _park_cars(env, blue=(1000.0, 30.0), orange=(-1900.0, 30.0))
    _place_ball(env, -1500.0, 2300.0)
    zmax, xmax = 0.0, 0.0
    for k in range(90):
        env.step(_act(drive=1, boost=1 if k < 45 else 0))
        x, y, _a = car.to_cm()
        zmax, xmax = max(zmax, y), max(xmax, x)
    return {"car_centre_max_z_cm": float(zmax), "car_centre_max_x_cm": float(xmax),
            "climbed": bool(zmax > 200.0),
            "note": "S.C. Field has rounded corners since GSB-SIM-MATCH-GAME.md; the car follows them"}


def sim_kickoffs(n: int = 200) -> dict[str, Any]:
    env = _sim_env()
    rows = []
    for seed in range(n):
        env.reset(seed=seed)
        k = env.kickoff_layout
        rows.append({"layout": k["layout"], "ball_x": k["ball_x_cm"],
                     "agent_from_ball": abs(k["car_x_cm"]["blue"] - k["ball_x_cm"]),
                     "opp_from_ball": abs(k["car_x_cm"]["orange"] - k["ball_x_cm"])})
    near = [r for r in rows if r["layout"] == "near"]
    far = [r for r in rows if r["layout"] == "far"]
    from envs.scfield_arena import KICKOFF

    # time from the start to the first ball motion, agent driving straight in
    touch = {}
    for layout, dist in (("near", KICKOFF.agent_near_cm), ("far", KICKOFF.agent_far_cm)):
        for label, boost in (("drive", 0), ("boost", 1)):
            env = _sim_env()
            _park_cars(env, blue=(-dist, 30.0), orange=(2050.0, 30.0))
            _place_ball(env, 0.0, 153.0)
            for _ in range(2):
                env.step(np.asarray(NOOP))
            t_touch, gap = None, None
            for k in range(120):
                env.step(_act(drive=1, boost=boost))
                if abs(env.ball_cm()[0]) > 1.0 or abs(env.ball_velocity_cm()[0]) > 20:
                    t_touch = (k + 1) * env.dt_s
                    gap = abs(env.ball_cm()[0] - env.cars["blue"].to_cm()[0])
                    break
            touch[f"{layout}_{label}"] = {"t_s": t_touch, "contact_distance_cm": gap}
    return {"n": n, "near_fraction": len(near) / n,
            "ball_x_cm": robust_summary([r["ball_x"] for r in rows]),
            "agent_from_ball_near_cm": robust_summary([r["agent_from_ball"] for r in near]),
            "agent_from_ball_far_cm": robust_summary([r["agent_from_ball"] for r in far]),
            "opponent_from_ball_far_cm": robust_summary([r["opp_from_ball"] for r in far]),
            "start_to_ball_moves": touch,
            "countdown": "none (the simulator starts every kickoff immediately)"}


def sim_geometry() -> dict[str, Any]:
    from envs.scfield_arena import scfield_spec
    from sideswipe.data import CFG

    s = scfield_spec()
    poly = CFG["vehicle"]["default_physics_data"]["body_polygon_cm"]
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return {"half_width_cm": s.half_width_cm, "goal_back_cm": s.goal_back_cm, "ceiling_cm": s.ceiling_cm,
            "goal_floor_cm": s.goal_floor_cm, "goal_top_cm": s.goal_top_cm,
            "goal_centre": list(s.goal_centre("orange")),
            "outline": s.outline()[0], "corner_radius_used": 0.0,
            "corner_radius_in_physics_json_cm": s.corner_radius_cm,
            "ball_radius_cm": CFG["ball"]["radius_cm"], "ball_diameter_cm": 2 * CFG["ball"]["radius_cm"],
            "low_ball_max_abs_x_cm": s.half_width_cm - CFG["ball"]["radius_cm"],
            "car_collider_length_cm": max(xs) - min(xs), "car_collider_height_cm": max(ys) - min(ys),
            "car_rest_box_bottom_above_ground_cm": 5.0, "dt_s": CFG["engine"]["fixed_timestep"]}


def measure_sim(kickoff_seeds: int = 200) -> dict[str, Any]:
    return {"gravity": sim_gravity(), "restitution": sim_restitution(), "ball_speed": sim_ball_speed(),
            "car_drive": sim_car_drive(), "jump": sim_jump(), "wall_climb": sim_wall_climb(),
            "kickoffs": sim_kickoffs(kickoff_seeds), "geometry": sim_geometry()}


# =============================================================================
# comparison table
# =============================================================================
def _fmt_summary(s: dict[str, Any], unit: str = "", nd: int = 0) -> str:
    if not s or not s.get("n"):
        return "no usable events"
    ci = s.get("median_ci95")
    ci_s = f", 95% CI of median {ci[0]:.{nd}f}-{ci[1]:.{nd}f}" if ci else ""
    return f"median {s['median']:.{nd}f}{unit} (IQR {s['p25']:.{nd}f}-{s['p75']:.{nd}f}{ci_s}), n={s['n']}"


def compare(real: dict[str, Any], sim: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    g = real["gravity"]
    rows.append({"quantity": "ball gravity (cm/s^2)",
                 "real": _fmt_summary(g["summary"], nd=0) + f"; chi2/dof {g.get('chi2_per_dof', float('nan')):.0f}",
                 "sim": f"{sim['gravity']['ball_g_cm_s2']:.0f}",
                 "diff": (g["summary"].get("median", float("nan")) - sim["gravity"]["ball_g_cm_s2"])})
    if "matched_gravity" in sim:
        m = sim["matched_gravity"]
        rows.append({"quantity": "same windows replayed in sim (fitted g, real - sim)",
                     "real": _fmt_summary(g["summary"], nd=0),
                     "sim": _fmt_summary(m["g_fit_sim"], nd=0) + "; real-sim " + _fmt_summary(m["diff_real_minus_sim"], nd=0)
                            + f"; within 2 SE: {m['fraction_within_2se'] or 0:.0%}"})
    b = real["bounces"]
    rows.append({"quantity": "ball restitution, floor", "real": _fmt_summary(b["floor"]["summary"], nd=2),
                 "sim": f"{sim['restitution']['floor_drop_1000cm'].get('e', float('nan')):.2f}"})
    rows.append({"quantity": "ball restitution, end wall", "real": _fmt_summary(b["wall"]["summary"], nd=2),
                 "sim": f"{sim['restitution']['block_face_z400_vx1000'].get('e', float('nan')):.2f}"})
    rows.append({"quantity": "ball restitution, ceiling", "real": _fmt_summary(b["ceiling"]["summary"], nd=2),
                 "sim": f"{sim['restitution']['ceiling_vz1200'].get('e', float('nan')):.2f}"})
    bs = real["ball_speed"]["speed_cm_s"]
    rows.append({"quantity": "ball speed (cm/s)", "real": f"p95 {bs.get('p95', 0):.0f}, p99 {bs.get('p99', 0):.0f}, "
                 f"max {bs.get('p100', 0):.0f} (n={bs.get('n_windows', 0)} windows)",
                 "sim": f"soft cap 1380 (drag 22/s), hard 2800; peak after boosted ground hit "
                        f"{sim['ball_speed']['peak_ball_speed_after_ground_hit_cm_s']['boost']:.0f}"})
    cs = real["cars"]["both_cars_ground_speed_cm_s"]
    rows.append({"quantity": "car ground speed (cm/s)", "real": f"p90 {cs.get('p90', 0):.0f}, p99 {cs.get('p99', 0):.0f}, "
                 f"max {cs.get('p100', 0):.0f} (n={cs.get('n_windows', 0)})",
                 "sim": f"drive {sim['car_drive']['no_boost']['max_speed_cm_s']:.0f}, boost "
                        f"{sim['car_drive']['boost']['max_speed_cm_s']:.0f}"})
    j = real["cars"]["jumps"]
    rows.append({"quantity": "car jump apex above rest (cm)", "real": _fmt_summary(j["apex_above_rest_cm"]),
                 "sim": f"tap {sim['jump']['tap_1_step']['apex_above_rest_cm']:.0f}, held "
                        f"{sim['jump']['hold_0.33s']['apex_above_rest_cm']:.0f}, double "
                        f"{sim['jump']['double_jump_neutral']['apex_above_rest_cm']:.0f}"})
    fp = real["ball_speed"]["fast_ball_persistence"]["ratio"]
    rows.append({"quantity": "fast ball |vx| kept after 0.2-0.3 s (ratio)", "real": _fmt_summary(fp, nd=2),
                 "sim": f"{sim['ball_speed']['fast_ball_persistence']['ratio']:.2f} (from 2000 cm/s)"})
    wc = real["cars"]["wall_climbs"]
    rows.append({"quantity": "car drives up the end wall", "real": f"{len(wc['events'])} climbs >= 300 cm from the ground, "
                 f"{wc['with_vertical_attitude']} with the car box taller than wide (on the wall)",
                 "sim": f"climbed={sim['wall_climb']['climbed']} (max centre z {sim['wall_climb']['car_centre_max_z_cm']:.0f})"})
    k = real["kickoffs"]["summary"]
    rows.append({"quantity": "kickoff ball x (cm; real: own goal right, attack -x)", "real": _fmt_summary(k["ball_x_cm"]),
                 "sim": f"{sim['kickoffs']['ball_x_cm'].get('median', float('nan')):.0f} toward the attacked goal "
                        "(98 +- 30 jitter)"})
    rows.append({"quantity": "kickoff player spawn from ball, far layout (cm)",
                 "real": _fmt_summary(k["player_spawn_from_ball_cm"]),
                 "sim": "1880 far / 1045 near, 50/50"})
    rows.append({"quantity": "kickoff: player start -> ball first moves (s)",
                 "real": _fmt_summary(k["player_start_to_ball_moves_s"], nd=2),
                 "sim": f"far: drive {sim['kickoffs']['start_to_ball_moves']['far_drive']['t_s']:.2f}, boost "
                        f"{sim['kickoffs']['start_to_ball_moves']['far_boost']['t_s']:.2f}"})
    rows.append({"quantity": "car accel from rest, first 0.6 s (cm/s^2)",
                 "real": _fmt_summary(k["player_accel_first_0.6s_cm_s2"]),
                 "sim": f"drive {sim['car_drive']['no_boost']['accel_fit_first_0.5s_cm_s2']:.0f}, boost "
                        f"{sim['car_drive']['boost']['accel_fit_first_0.5s_cm_s2']:.0f}"})
    rows.append({"quantity": "kickoff run: player max speed in first 1.5 s (cm/s)",
                 "real": _fmt_summary(k["player_max_speed_first_1.5s_cm_s"]),
                 "sim": "drive 1450, boost 2300 (boost reaches 2300 within 0.5 s)"})
    sz = real["sizes"]
    rows.append({"quantity": "car length (cm)", "real": "drawn box " + _fmt_summary(sz["player_box_length_cm_at_rest"]),
                 "sim": f"collider {sim['geometry']['car_collider_length_cm']:.0f}"})
    gg = real["goal"]
    rows.append({"quantity": "goal opening top (cm)", "real": _fmt_summary(gg["goal_box_top_z_cm (zoom from ball)"]),
                 "sim": f"{sim['geometry']['goal_top_cm']:.0f}"})
    pc = gg["car_box_bottom_z_inside_goal_pct"]
    rows.append({"quantity": "goal floor: car box bottom deep in goal (cm)",
                 "real": f"p10 {pc.get('p10', float('nan')):.0f}, p25 {pc.get('p25', float('nan')):.0f}, "
                         f"median {pc.get('p50', float('nan')):.0f} (n={pc.get('n_windows', 0)} frames)",
                 "sim": f"{sim['geometry']['goal_floor_cm']:.0f} (+5 ride height)"})
    return rows


def main(argv: Optional[Sequence[str]] = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--kickoff-seeds", type=int, default=200)
    args = ap.parse_args(argv)
    t_start = time.time()
    real = measure_real()
    sim = measure_sim(args.kickoff_seeds)
    sim["matched_gravity"] = sim_matched_gravity(real["gravity"]["windows"])
    out_dir = args.out or ARTIFACT_ROOT / f"sim_fidelity_{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=False)
    result = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "settings": SETTINGS,
              "approved_calibration_file": str(APPROVALS.relative_to(ROOT)),
              "real": real, "sim": sim, "comparison": compare(real, sim),
              "runtime_s": round(time.time() - t_start, 1)}
    path = out_dir / "results.json"
    path.write_text(json.dumps(_r(result, 3), indent=1), encoding="utf-8")
    for row in result["comparison"]:
        print(f"{row['quantity']:<45} | real: {row['real']} | sim: {row['sim']}")
    print(path)
    return path


if __name__ == "__main__":
    main()
