"""Calibration evidence recovery (read-only).

    python evaluation/calibration_evidence_recovery.py [--out evaluation_artifacts/calibration_evidence_<stamp>.json]
    python evaluation/calibration_evidence_recovery.py --runs live_artifacts/launcher_runs/run_*_test.json

``--runs``: replay the per-frame calibration inputs a TEST RUN recorded
(``metrics.extra.calibration_inputs``) through the real StrictSceneCalibration.

Reads every existing numeric source that can hold ref1/ref2 observations,
extracts the genuine pairs (ref1 AND ref2 identified in the same frame, one
box each), and replays the REAL ``StrictSceneCalibration`` on every source
that has per-frame boxes and timestamps.  Writes one new JSON file (never
overwrites); reads and changes nothing else.  No input, no media, no game.

Fact classes in the output:
  measured   - numbers recorded by a detector on real game frames
  constant   - project constants (with their stated provenance)
  derived    - arithmetic on measured values with the project constants
  estimate   - anything that needs an assumption (always labelled)
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT))

from live.calibration_state import (  # noqa: E402
    MAX_SCALE_CM_PER_PX, MIN_REF_SPAN_PX, MIN_SCALE_CM_PER_PX, POOL_SIZE, REF_SPAN_CM,
    CalibrationLimits, StrictSceneCalibration,
)

K_GRID = (1, 2, 3, 5, 10)
T_GRID = (0.5, 1.0, 3.0, 10.0)
SPREAD_GRID = (0.02, 0.05, 0.10)


def centre(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def pair_stats(frames: list[dict]) -> dict:
    """frames: {i, t, ref1:[boxes], ref2:[boxes], car:box|None, vw, vh}"""
    n = len(frames)
    c = {"frames": n, "ref1_exactly_one": 0, "ref2_exactly_one": 0, "ref1_multiple": 0, "ref2_multiple": 0,
         "ref1_only": 0, "ref2_only": 0, "neither": 0, "genuine_pairs": 0, "pairs_rejected_span": 0}
    spans, scales, angles, pair_t = [], [], [], []
    for f in frames:
        r1, r2 = f["ref1"], f["ref2"]
        c["ref1_exactly_one"] += len(r1) == 1
        c["ref2_exactly_one"] += len(r2) == 1
        c["ref1_multiple"] += len(r1) > 1
        c["ref2_multiple"] += len(r2) > 1
        c["ref1_only"] += bool(r1) and not r2
        c["ref2_only"] += bool(r2) and not r1
        c["neither"] += not r1 and not r2
        if len(r1) == 1 and len(r2) == 1:
            (x1, y1), (x2, y2) = centre(r1[0]), centre(r2[0])
            span = math.hypot(x2 - x1, y2 - y1)
            scale = REF_SPAN_CM / span if span > MIN_REF_SPAN_PX else float("inf")
            if span > MIN_REF_SPAN_PX and MIN_SCALE_CM_PER_PX <= scale <= MAX_SCALE_CM_PER_PX:
                c["genuine_pairs"] += 1
            else:
                c["pairs_rejected_span"] += 1
            spans.append(span)
            scales.append(scale)
            angles.append(math.degrees(math.atan2(abs(y2 - y1), abs(x2 - x1))))
            pair_t.append(f["t"])
    out = dict(c)
    out["pair_rate"] = round(c["genuine_pairs"] / n, 4) if n else None
    if spans:
        med = statistics.median(scales)
        out["span_px"] = {"min": round(min(spans), 2), "median": round(statistics.median(spans), 2),
                          "max": round(max(spans), 2), "n": len(spans)}
        out["scale_cm_per_px_with_constant"] = {"min": round(min(scales), 4), "median": round(med, 4),
                                               "max": round(max(scales), 4)}
        out["scale_rel_mad"] = round(statistics.median(abs(s - med) for s in scales) / med, 5)
        out["span_angle_from_horizontal_deg"] = {"min": round(min(angles), 1),
                                                 "median": round(statistics.median(angles), 1),
                                                 "max": round(max(angles), 1)}
        gaps = [b - a for a, b in zip(pair_t, pair_t[1:])]
        out["gap_between_pairs_s"] = None if not gaps else {
            "median": round(statistics.median(gaps), 4), "max": round(max(gaps), 4)}
    return out


def replay(frames: list[dict], ref_timeout_s: float = 30.0) -> list[dict]:
    """The real StrictSceneCalibration over a K/T/spread analysis grid
    (analysis values only - nothing here is approved)."""
    rows = []
    for k in K_GRID:
        for t in T_GRID:
            for sp in SPREAD_GRID:
                cal = StrictSceneCalibration(CalibrationLimits(k, t, sp, ref_timeout_s))
                states: dict[str, int] = {}
                verified = 0
                first_verified_t = None
                for f in frames:
                    cal.begin_frame(frame_index=f["i"], timestamp_s=f["t"], viewport=(f["vw"], f["vh"]))
                    r1 = f["ref1"][0] if len(f["ref1"]) == 1 else None
                    r2 = f["ref2"][0] if len(f["ref2"]) == 1 else None
                    cal.update(ball_bbox=None, car_bbox=f.get("car"), ref1_box=r1, ref2_box=r2,
                               ref_boxes=f.get("ref_boxes", list(f["ref1"]) + list(f["ref2"])))
                    states[cal.state] = states.get(cal.state, 0) + 1
                    if cal.valid_for(f["i"]):
                        verified += 1
                        if first_verified_t is None:
                            first_verified_t = round(f["t"] - frames[0]["t"], 3)
                rows.append({"K": k, "T_s": t, "spread": sp, "verified_frames": verified,
                             "verified_fraction": round(verified / len(frames), 4) if frames else 0.0,
                             "first_verified_after_s": first_verified_t, "states": states})
    return rows


# ---------------------------------------------------------------------------
def load_trace(path: Path) -> list[dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    frames = []
    for r in d["records"]:
        frames.append({"i": int(r["frame_index"]), "t": float(r["packet_timestamp_s"]),
                       "ref1": [tuple(b) for b in r["ref1_boxes"]], "ref2": [tuple(b) for b in r["ref2_boxes"]],
                       "car": None, "vw": 0, "vh": 0})
    return frames


def load_run_inputs(path: Path) -> tuple[list[dict], dict]:
    """Rows recorded by a TEST RUN (policy_runner, calibration_inputs v1)."""
    d = json.loads(path.read_text(encoding="utf-8"))
    block = (d.get("metrics", d).get("extra") or {}).get("calibration_inputs")
    if not block:
        return [], {"recorded": False}
    frames = []
    for i, t, vw, vh, r1, r2, n_ref, car, _ball in (row[:9] for row in block["rows"]):  # v1 columns (v2 appends)
        if t is None:
            continue
        ref1 = [tuple(r1)] if r1 else []
        ref2 = [tuple(r2)] if r2 else []
        frames.append({"i": int(i), "t": float(t), "vw": int(vw), "vh": int(vh), "ref1": ref1, "ref2": ref2,
                       "ref_boxes": ref1 + ref2 + [(0.0, 0.0, 0.0, 0.0)] * max(0, int(n_ref) - len(ref1) - len(ref2)),
                       "car": tuple(car) if car else None})
    return frames, {"recorded": True, "rows": len(block["rows"]), "truncated": block.get("truncated")}


def load_video(path: Path, fps: float) -> list[dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    frames = []
    for r in d["per_frame"]:
        dets = r["detections"]
        r1 = [tuple(x["xyxy"]) for x in dets if x["name"] == "ref1"]
        r2 = [tuple(x["xyxy"]) for x in dets if x["name"] == "ref2"]
        cars = [tuple(x["xyxy"]) for x in dets if x["name"] == "car"]
        frames.append({"i": int(r["frame"]), "t": int(r["frame"]) / fps, "ref1": r1, "ref2": r2,
                       "car": cars[0] if cars else None, "vw": 3118, "vh": 1440})
    return frames


def box_size(frames: list[dict], key: str) -> dict | None:
    ws = [b[2] - b[0] for f in frames for b in f[key]]
    hs = [b[3] - b[1] for f in frames for b in f[key]]
    if not ws:
        return None
    return {"n": len(ws), "width_px_median": round(statistics.median(ws), 1),
            "height_px_median": round(statistics.median(hs), 1)}


def counters(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    m = d.get("metrics", d)
    return {"path": str(path.relative_to(WORKSPACE)), "frames": m.get("frames"),
            "ref_scale_frames_UPPER_BOUND": m.get("ref_scale_frames"),
            "first_ref_scale_at_s": m.get("first_ref_scale_at_s"),
            "invalid_calibration_frames": m.get("invalid_calibration_frames"),
            "aborted": m.get("aborted"), "abort_reason": m.get("abort_reason"),
            "per_frame_boxes": False}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--runs", nargs="*", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.runs is not None:
        return replay_runs(args.runs, args.out)
    la = ROOT / "live_artifacts"
    report: dict = {
        "schema": "gsb.calibration_evidence_recovery.v1", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "read_only": True,
        "constants": {
            "REF_SPAN_CM": {"value": REF_SPAN_CM, "class": "constant",
                            "provenance": "10 units x 104.7765 cm/unit: units_per_span=10 from the reference "
                                          "project, cm/unit from a Basic-arena dataset goal-frame fit; "
                                          "vision-physics-bridge-2026-11-08/calibration_audit.json says "
                                          "calibrated=false (provisional, not physically verified)"},
            "scale_band_cm_per_px": [MIN_SCALE_CM_PER_PX, MAX_SCALE_CM_PER_PX],
            "MIN_REF_SPAN_PX": MIN_REF_SPAN_PX, "POOL_SIZE": POOL_SIZE,
        },
        "sources": {},
    }
    # live no-input traces (per-frame boxes + capture timestamps)
    for name in ("calibration_trace.json", "calibration_trace_solo_free_play.json"):
        p = la / name
        frames = load_trace(p)
        report["sources"][name] = {
            "path": str(p.relative_to(WORKSPACE)), "class": "measured (live PrintWindow capture, YOLO best.pt)",
            "duration_s": round(frames[-1]["t"] - frames[0]["t"], 3), "per_frame_boxes": True,
            "pairs": pair_stats(frames), "ref1_box": box_size(frames, "ref1"), "ref2_box": box_size(frames, "ref2"),
            "replay_strict": replay(frames),
            "note": "no viewport / car boxes recorded in the trace: ground line not replayable from it",
        }
    # recorded match video detections (per-frame boxes; timestamps = frame / fps)
    vp = WORKSPACE / "vision-training" / "video-eval-2026-11-08" / "result_expanded300.json"
    frames = load_video(vp, 30.0)
    report["sources"]["video_1028-16_detections"] = {
        "path": str(vp.relative_to(WORKSPACE)),
        "class": "measured (YOLO on a recorded match video, 3118x1440 @ 30 fps; NOT the live capture viewport)",
        "duration_s": round(frames[-1]["t"] - frames[0]["t"], 3), "per_frame_boxes": True,
        "pairs": pair_stats(frames), "ref1_box": box_size(frames, "ref1"), "ref2_box": box_size(frames, "ref2"),
        "replay_strict_native_resolution": replay(frames),
    }
    # counter-only records
    report["counter_only_sources"] = [counters(Path(p)) for p in
                                      sorted(glob.glob(str(la / "live_match_metrics*.json")))
                                      + sorted(glob.glob(str(la / "launcher_runs" / "*.json")))
                                      + [str(la / "perf_profile_no_input.json")]]
    pf = json.loads((la / "preflight" / "preflight_results.json").read_text(encoding="utf-8"))
    det = pf["checks"]["calibration"]["details"]
    report["counter_only_sources"].append({
        "path": "goal-scoring-brain/live_artifacts/preflight/preflight_results.json",
        "frames_with_two_refs": det.get("frames_with_two_refs"), "frames_with_ball": det.get("frames_with_ball"),
        "scale_sources": det.get("scale_sources"), "per_frame_boxes": False})
    out = args.out or ROOT / "evaluation_artifacts" / f"calibration_evidence_{time.strftime('%Y%m%d-%H%M%S')}.json"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"written {out}")
    return 0


def replay_runs(paths: list[Path], out: Path | None) -> int:
    report: dict = {"schema": "gsb.calibration_run_replay.v1", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "REF_SPAN_CM_provisional": REF_SPAN_CM, "ref_timeout_s_used": 30.0,
                    "note": "K/T/spread below are an ANALYSIS GRID, not approved values", "runs": {}}
    for path in paths:
        frames, meta = load_run_inputs(path)
        entry = dict(meta, path=str(path))
        if frames:
            viewports = sorted({(f["vw"], f["vh"]) for f in frames})
            entry.update(duration_s=round(frames[-1]["t"] - frames[0]["t"], 3), viewports=viewports,
                         ground_line_frames=sum(1 for f in frames if f["car"]),
                         pairs=pair_stats(frames), replay_strict=replay(frames))
        report["runs"][path.name] = entry
        best = max(entry.get("replay_strict", []), key=lambda r: r["verified_fraction"], default=None)
        print(path.name, json.dumps({k: entry.get(k) for k in ("rows", "duration_s", "viewports", "ground_line_frames")}),
              json.dumps(entry.get("pairs", {})), "best-grid:", best and {k: best[k] for k in
                                                                          ("K", "T_s", "spread", "verified_fraction")})
    out = out or ROOT / "evaluation_artifacts" / f"calibration_run_replay_{time.strftime('%Y%m%d-%H%M%S')}.json"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
