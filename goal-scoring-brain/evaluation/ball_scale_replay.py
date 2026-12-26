"""Replay a TEST RUN recording through fix A (false-ball filter) and the
diagnostic B ball-scale model, over a K / T / spread ANALYSIS grid.
(read-only; nothing here approves or writes values)

    python evaluation/ball_scale_replay.py <launcher run record with calibration_inputs>

The recording holds the tracker's ball box.  A box identical to the previous
frame's is a tracker coasting copy (a prediction, not a measurement): it is
treated as "no detection", as the live filter would see it.
"""

from __future__ import annotations

import json
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from live.ball_filter import ScreenFixedBallFilter  # noqa: E402
from live.ball_scale import BallScaleEstimator, BallScaleLimits  # noqa: E402

K_GRID = (1, 3, 5, 10)
T_GRID = (0.5, 1.0, 3.0)
SPREAD_GRID = (0.02, 0.05, 0.10)


def q(v, ps=(5, 25, 50, 75, 95)):
    s = sorted(v)
    return {f"p{p}": round(s[int(p / 100 * (len(s) - 1))], 3) for p in ps} if s else {}


def is_measurement(box, prev) -> bool:
    """The recording holds the TRACKER's box.  A box identical to the previous
    one, or moved with an identical size (to 0.05 px), is a tracker
    prediction / extrapolation, not a detection (an approximation: the
    recording has no measurement status)."""
    if box is None:
        return False
    if prev is None:
        return True
    if box == prev:
        return False
    same_size = abs((box[2] - box[0]) - (prev[2] - prev[0])) < 0.05 and abs((box[3] - box[1]) - (prev[3] - prev[1])) < 0.05
    return not same_size


def accepted_stream(rows: list, gate: bool = True) -> tuple[list, dict]:
    """[(t, viewport, usable ball box or None)] after the false-ball filter.
    ``gate``: also refuse static (ambiguous) balls as calibration samples.

    Record v2 (>= 16 columns): the TRACKER's recorded status and the live
    filter's recorded decision are used - only a ball measured this frame by
    a YOLO detection, with that raw detection box (never a prediction).
    Record v1 (9 columns): the box-movement heuristic ``is_measurement`` is
    the only option (an approximation, reported as such)."""
    if rows and len(rows[0]) >= 16:
        out = []
        for r in rows:
            status, source, det_box, filt = r[10], r[13], r[14], r[15]
            ok = status == "measured" and source == "yolo_detection" and det_box is not None and r[11] == 0
            ok = ok and (filt == "kept" if gate else filt in ("kept", "static"))
            out.append((r[1], (r[2], r[3]), det_box if ok else None))
        return out, {"source": "recorded tracker status (v2)"}
    f = ScreenFixedBallFilter()
    prev, out = None, []
    for r in rows:
        b = r[8]
        det = b if is_measurement(b, prev) else None
        prev = b
        keep = f.classify(t=r[1], viewport=(r[2], r[3]), ball_boxes=[det] if det else [],
                          ref1_boxes=[r[4]] if r[4] else [])
        box = det if (det and keep[0]) else None
        if box is not None and gate:
            ok, _why = f.sample_usable(type("B", (), {"bbox": box, "status": "measured"})())
            box = box if ok else None
        out.append((r[1], (r[2], r[3]), box))
    return out, f.summary()


def replay(stream: list, limits: BallScaleLimits) -> dict:
    est = BallScaleEstimator(limits)
    states: dict[str, int] = {}
    diam, spreads, small = [], [], 0
    for t, vp, box in stream:
        s = est.update(t=t, viewport=vp, ball_box=box)
        states[s] = states.get(s, 0) + 1
        if est.consistent:
            diam.append(est.diameter_px)
            spreads.append(est.spread)
            small += est.diameter_px < 60.0
    n = len(stream)
    return {"K": limits.min_samples, "T_s": limits.window_s, "spread": limits.max_spread,
            "consistent_fraction": round(states.get("CONSISTENT", 0) / n, 4), "states": states,
            "sample_rejections": est.sample_rejections, "consistent_diameter_px": q(diam),
            "consistent_window_spread": q(spreads),
            "consistent_frames_with_diameter_below_60px": small}


def main(path: str) -> int:
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = [r for r in rec["metrics"]["extra"]["calibration_inputs"]["rows"] if r[1] is not None]
    stream, fsum = accepted_stream(rows)
    out = {"schema": "gsb.ball_scale_replay.v1", "recording": path, "frames": len(rows),
           "accepted_ball_frames": sum(1 for _t, _v, b in stream if b), "fix_a": fsum,
           "note": "K/T/spread are an ANALYSIS GRID; scale in cm deliberately not computed (diameter unproven)",
           "grid": [replay(stream, BallScaleLimits(k, t, s)) for k in K_GRID for t in T_GRID for s in SPREAD_GRID]}
    dest = ROOT / "evaluation_artifacts" / f"ball_scale_replay_{time.strftime('%Y%m%d-%H%M%S')}.json"
    if dest.exists():
        raise SystemExit(f"refusing to overwrite {dest}")
    dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "grid"}, indent=1))
    print("K  T    spread consistent  small<60  diameter p5/p50/p95      states")
    for g in out["grid"]:
        d = g["consistent_diameter_px"]
        print(f"{g['K']:<3}{g['T_s']:<5}{g['spread']:<7}{g['consistent_fraction']:<11}{g['consistent_frames_with_diameter_below_60px']:<10}"
              f"{d.get('p5')}/{d.get('p50')}/{d.get('p95')}  {g['states']}")
    print("written", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
