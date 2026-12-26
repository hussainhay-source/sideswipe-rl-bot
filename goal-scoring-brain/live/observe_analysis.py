"""Analyse observe-only recordings (numeric JSONL) into approval evidence.

    python live/observe_analysis.py live_artifacts/observations/observe_*.jsonl

Pure offline analysis: reads numbers, prints JSON.  No input, no images.
The candidate grids below are ANALYSIS grids (what-if replays), never
approved values; the decision stays with the user.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live.calibration_state import CalibrationLimits, CalState, StrictSceneCalibration  # noqa: E402

#: what-if grids for the S5 replay (analysis only, not approved values)
K_GRID = (2, 3, 5)
T_GRID = (1.0, 3.0, 10.0)
SPREAD_GRID = (0.02, 0.05, 0.10)
#: the documented sufficiency targets (GSB-S11-KICKOFF-AND-WARMUP.md, S10 protocol)
MIN_KICKOFFS = 10
MIN_OBSERVED_SECONDS = 360.0  # >= 3 matches of about 2 minutes


def load(paths: Iterable[Path]) -> list[list[dict[str, Any]]]:
    sessions = []
    for p in paths:
        with Path(p).open(encoding="utf-8") as fh:
            sessions.append([json.loads(line) for line in fh if line.strip()])
    return sessions


def stats(values: list[float]) -> Optional[dict[str, float]]:
    v = sorted(x for x in values if x is not None and math.isfinite(x))
    if not v:
        return None

    def q(p: float) -> float:
        return round(v[min(len(v) - 1, int(p * len(v)))], 3)

    return {"n": len(v), "mean": round(sum(v) / len(v), 3), "p50": q(0.5), "p95": q(0.95), "p99": q(0.99),
            "max": round(v[-1], 3), "min": round(v[0], 3)}


def _bbox(track: Optional[dict]) -> Optional[tuple]:
    if not track or track.get("cx") is None or track.get("w") is None:
        return None
    cx, cy, w, h = track["cx"], track["cy"], track["w"], track["h"]
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def _runs(flags: list[bool]) -> list[int]:
    runs, n = [], 0
    for f in flags:
        if f:
            n += 1
        elif n:
            runs.append(n)
            n = 0
    if n:
        runs.append(n)
    return runs


def replay_calibration(frames: list[dict], limits: CalibrationLimits) -> list[dict]:
    """The real StrictSceneCalibration over recorded numbers; per frame the
    state and whether the frame would be orientation-eligible."""
    cal = StrictSceneCalibration(limits)
    out = []
    for f in frames:
        ref1 = f["ref1"][0] if len(f.get("ref1", [])) == 1 else None
        ref2 = f["ref2"][0] if len(f.get("ref2", [])) == 1 else None
        ts = f.get("ts") if f.get("ts") is not None else f.get("t")
        cal.begin_frame(frame_index=int(f["i"]), timestamp_s=float(ts), viewport=(f["vw"], f["vh"]))
        cal.update(ball_bbox=_bbox(f.get("ball")), car_bbox=_bbox(f.get("player")), ref1_box=ref1, ref2_box=ref2,
                   ref_boxes=list(f.get("ref1", [])) + list(f.get("ref2", [])))
        verified = cal.valid
        player, opp = f.get("player") or {}, f.get("opponent") or {}
        eligible = bool(verified and player.get("present") and opp.get("present")
                        and not f.get("player_opponent_same") and player.get("cx") is not None
                        and opp.get("cx") is not None)
        side = None
        if eligible:
            origin = cal.origin_x_px
            side = (player["cx"] - origin, opp["cx"] - origin)  # field-x signs (scale > 0)
        out.append({"state": cal.state, "eligible": eligible, "side": side, "t": f["t"]})
    return out


def analyse(sessions: list[list[dict[str, Any]]]) -> dict[str, Any]:
    frames_all: list[dict] = []
    report: dict[str, Any] = {"sessions": len(sessions)}
    cold, loads, viewport_changes, kick_marks, duration = [], [], 0, 0, 0.0
    per_session = []
    for recs in sessions:
        frames = [r for r in recs if r.get("type") == "frame"]
        events = [r for r in recs if r.get("type") == "event"]
        kicks = [r for r in recs if r.get("type") == "kickoff"]
        cold += [e["cold_ms"] for e in events if e.get("event") == "cold_inference"]
        loads += [e["load_ms"] for e in events if e.get("event") == "detector_loaded"]
        viewport_changes += sum(1 for e in events if e.get("event") == "viewport_change")
        kick_marks += len(kicks)
        if frames:
            duration += frames[-1]["t"] - frames[0]["t"]
        per_session.append((frames, kicks))
        frames_all += frames
    report["observed_seconds"] = round(duration, 1)
    report["frames"] = len(frames_all)
    report["kickoffs_marked"] = kick_marks
    report["viewport_changes"] = viewport_changes
    report["detector"] = {"load_ms": stats(loads), "cold_inference_ms": stats(cold),
                          "warm_vision_ms": stats([f["vision_ms"] for f in frames_all])}
    gaps, ts_bad, idx_gaps = [], 0, 0
    for frames, _k in per_session:
        for a, b in zip(frames, frames[1:]):
            gaps.append((b["t"] - a["t"]) * 1000.0)
            if a.get("ts") is not None and b.get("ts") is not None and b["ts"] <= a["ts"]:
                ts_bad += 1
            if a.get("frame_index") is not None and b.get("frame_index") is not None:
                idx_gaps += max(0, int(b["frame_index"]) - int(a["frame_index"]) - 1)
    report["timing_ms"] = {"read": stats([f.get("read_ms") for f in frames_all]),
                           "tracking": stats([f.get("tracking_ms") for f in frames_all]),
                           "queue_age": stats([f.get("queue_age_ms") for f in frames_all]),
                           "frame_gap": stats(gaps)}
    report["timestamps"] = {"non_increasing": ts_bad, "capture_frames_dropped": idx_gaps}
    n = max(1, len(frames_all))
    pairs = [f["pair"] for f in frames_all if "pair" in f]
    plaus = [p for p in pairs if p.get("plausible")]
    scales = [p["scale"] for p in plaus]
    med = statistics.median(scales) if scales else None
    report["markers"] = {
        "ref1_exactly_one": round(sum(1 for f in frames_all if len(f.get("ref1", [])) == 1) / n, 4),
        "ref2_exactly_one": round(sum(1 for f in frames_all if len(f.get("ref2", [])) == 1) / n, 4),
        "genuine_pair": round(len(pairs) / n, 4), "plausible_pair": round(len(plaus) / n, 4),
        "scale": stats(scales),
        "scale_rel_mad": None if not scales else round(statistics.median(abs(s - med) for s in scales) / med, 4),
    }
    ball = [f.get("ball") or {} for f in frames_all]
    player = [f.get("player") or {} for f in frames_all]
    report["tracking"] = {
        "ball_present": round(sum(1 for b in ball if b.get("present")) / n, 4),
        "ball_measured": round(sum(1 for b in ball if b.get("status") == "measured") / n, 4),
        "ball_hits_lt2": sum(1 for b in ball if b.get("present") and (b.get("hits") or 0) < 2),
        "player_present": round(sum(1 for p in player if p.get("present")) / n, 4),
        "player_opponent_same": sum(1 for f in frames_all if f.get("player_opponent_same")),
        "ball_predicted_run_frames": stats([float(r) for r in _runs([b.get("status") == "predicted" for b in ball])]),
        "ball_loss_run_frames": stats([float(r) for r in _runs([not b.get("present") for b in ball])]),
        "player_track_id_changes": sum(1 for a, b in zip(player, player[1:])
                                       if a.get("track_id") is not None and b.get("track_id") is not None
                                       and a["track_id"] != b["track_id"]),
    }
    # -- S5 what-if replay and S4 kickoff analysis ------------------------
    grid = []
    kick_rows = []
    for k in K_GRID:
        for t in T_GRID:
            for sp in SPREAD_GRID:
                limits = CalibrationLimits(min_genuine_samples=k, sample_window_s=t, max_scale_spread_frac=sp,
                                           ref_timeout_s=30.0)
                verified = eligible = total = 0
                for frames, kicks in per_session:
                    rep = replay_calibration(frames, limits)
                    total += len(rep)
                    verified += sum(1 for r in rep if r["state"] == CalState.VERIFIED)
                    eligible += sum(1 for r in rep if r["eligible"])
                    if (k, t, sp) == (3, 10.0, 0.05):  # the S9 candidate set, for the kickoff table
                        kick_rows += _kickoff_rows(frames, kicks, rep)
                grid.append({"K": k, "T": t, "spread": sp, "verified": round(verified / max(1, total), 4),
                             "orientation_eligible": round(eligible / max(1, total), 4)})
    report["s5_replay_grid"] = grid
    report["s4_kickoffs_at_s9_candidates"] = kick_rows
    report["sufficiency"] = {
        "kickoffs": {"have": kick_marks, "need": MIN_KICKOFFS, "ok": kick_marks >= MIN_KICKOFFS},
        "observed_seconds": {"have": round(duration, 1), "need": MIN_OBSERVED_SECONDS,
                             "ok": duration >= MIN_OBSERVED_SECONDS},
    }
    return report


def _kickoff_rows(frames: list[dict], kicks: list[dict], rep: list[dict]) -> list[dict]:
    rows = []
    by_i = {f["i"]: n for n, f in enumerate(frames)}
    for kick in kicks:
        start = by_i.get(kick.get("next_i"))
        if start is None:
            continue
        t0 = frames[start]["t"]
        leave_t = None
        for n in range(start, len(frames)):
            side = rep[n]["side"]
            if side is not None and (side[0] <= 0 or side[1] >= 0):  # a car outside its own half
                leave_t = frames[n]["t"] - t0
                break
        horizon = len(frames) if leave_t is None else next(
            (n for n in range(start, len(frames)) if frames[n]["t"] - t0 >= leave_t), len(frames))
        flags = [rep[n]["eligible"] for n in range(start, horizon)]
        sides = [rep[n]["side"] for n in range(start, horizon) if rep[n]["side"] is not None]
        agree = None
        if sides:
            agree = statistics.median(s[0] for s in sides) > 0 and statistics.median(s[1] for s in sides) < 0
        rows.append({"t_mark": kick["t"], "own_half_time_s": None if leave_t is None else round(leave_t, 3),
                     "frames_before_leaving": horizon - start,
                     "longest_consecutive_eligible": max(_runs(flags), default=0),
                     "orientation_agrees": agree})
    return rows


def main(argv: Optional[list[str]] = None) -> int:
    paths = [Path(p) for p in (argv if argv is not None else sys.argv[1:])]
    if not paths:
        print("usage: observe_analysis.py <observe_*.jsonl> [...]", file=sys.stderr)
        return 2
    print(json.dumps(analyse(load(paths)), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
