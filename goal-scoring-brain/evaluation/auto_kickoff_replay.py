"""Replay the automatic kickoff detector on a real S.C. Field recording.

For every frame of a v3 TEST RUN recording: the approved S.C. Field calibration
(read only), the ball / player / opponent world x from the detections the
tracker associated THIS frame, the ``KickoffDetector``.  At each automatic mark
the real ``OrientationMonitor`` runs with the approved evidence limits, once
with the recorded orientation (own goal right) and once MIRRORED (own goal
left): the mirror must never confirm.

Ground truth for kickoffs: episodes of a ball resting near the centre
(|x| <= 250 cm) on a still screen position for >= 1.5 s (the countdown).
Numbers only; nothing is written unless ``--out`` is given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from live import approved_values as av  # noqa: E402
from live.kickoff_detect import KickoffDetector, KickoffDetectLimits  # noqa: E402
from live.orientation import FieldOrientation, OrientationEvidenceLimits, OrientationMonitor  # noqa: E402
from live.scfield_calibration import ScFieldCalibration  # noqa: E402

RECORDING = ROOT / "live" / "calibration_evidence" / "run_20261205-233946_test.json"


def _cx(d: list) -> float:
    return (d[2] + d[4]) / 2


def frames_from_recording(path: Path = RECORDING) -> list[dict[str, Any]]:
    approval = av.load_approved_values()
    if not approval.ok:
        raise RuntimeError("no valid operator approval: " + "; ".join(approval.problems))
    rows = json.loads(path.read_text(encoding="utf-8"))["metrics"]["extra"]["calibration_inputs"]["rows"]
    cal = ScFieldCalibration(approval.scfield_calibration, approved=True)
    out = []
    for r in rows:
        dets = r[16] or []
        cal.begin_frame(frame_index=r[0], timestamp_s=r[1], viewport=(r[2], r[3]))
        cal.update(detections=dets)
        h = cal.horizontal_valid_for(r[0])
        f: dict[str, Any] = {"t": float(r[1]), "h": bool(h), "ball_x": None, "player_x": None, "opp_x": None,
                             "static": any(x[0] == "ball" and x[6] == "static" for x in dets)}
        if h:
            for key, cls, assoc in (("ball_x", "ball", "ball_track"), ("player_x", "car", "player"),
                                    ("opp_x", "car", "opponent")):
                hit = [x for x in dets if x[0] == cls and x[7] == assoc
                       and (cls != "ball" or x[6] in ("kept", "static"))]
                if hit:
                    f[key] = cal.world_x_cm(_cx(hit[0]))
        out.append(f)
    return out


def ground_truth_kickoffs(frames: list[dict], min_s: float = 1.5, center_cm: float = 250.0,
                          max_gap_s: float = 0.5) -> list[tuple[float, float]]:
    """Countdowns: a screen-still ball (``static``) that is not seen away from
    the centre, for >= ``min_s`` (gaps <= ``max_gap_s``), seen at the centre at
    least once."""
    eps: list[list] = []
    for f in frames:
        rest = f["static"] and (f["ball_x"] is None or abs(f["ball_x"]) <= center_cm)
        if not rest:
            continue
        centered = f["ball_x"] is not None
        if eps and f["t"] - eps[-1][1] <= max_gap_s:
            eps[-1][1] = f["t"]
            eps[-1][2] = eps[-1][2] or centered
        else:
            eps.append([f["t"], f["t"], centered])
    return [(a, b) for a, b, centered in eps if b - a >= min_s and centered]


def evidence_after(frames: list[dict], mark_t: float, own_goal: str, limits: OrientationEvidenceLimits) -> dict:
    o = FieldOrientation("own_goal_" + own_goal, "orange", True)
    m = OrientationMonitor(o, limits)
    m.mark_kickoff(mark_t)
    for f in frames:
        if f["t"] < mark_t:
            continue
        m.begin_frame(f["t"])
        if m.state != "CONFIGURED_UNVERIFIED":
            break
        m.observe({"calibration_valid": f["h"],
                   "car_cm": None if f["player_x"] is None else (f["player_x"], 0.0),
                   "opponent_cm": None if f["opp_x"] is None else (f["opp_x"], 0.0)})
        if m.state != "CONFIGURED_UNVERIFIED":
            return {"state": m.state, "after_s": round(f["t"] - mark_t, 2)}
    return {"state": m.state, "after_s": None}


def run(path: Path = RECORDING, limits: Optional[KickoffDetectLimits] = None) -> dict:
    approval = av.load_approved_values()
    ev = approval.orientation_evidence
    ev_limits = OrientationEvidenceLimits(kickoff_frames=ev.kickoff_frames, kickoff_window_s=ev.kickoff_window_s)
    frames = frames_from_recording(path)
    t0 = frames[0]["t"]
    det = KickoffDetector(limits)
    marks = [f["t"] for f in frames if det.update(f["t"], horizontal_valid=f["h"], ball_x=f["ball_x"],
                                                   player_x=f["player_x"])]
    truth = ground_truth_kickoffs(frames)
    rows = []
    for m in marks:
        hit = next(((a, b) for a, b in truth if a - 0.2 <= m <= b + 0.2), None)
        rows.append({"mark_s": round(m - t0, 2), "true_kickoff": hit is not None,
                     "after_countdown_start_s": None if hit is None else round(m - hit[0], 2),
                     "evidence_correct_orientation": evidence_after(frames, m, "right", ev_limits),
                     "evidence_mirrored_orientation": evidence_after(frames, m, "left", ev_limits)})
    found = {i for i, (a, b) in enumerate(truth) for m in marks if a - 0.2 <= m <= b + 0.2}
    return {"recording": path.name, "frames": len(frames), "duration_s": round(frames[-1]["t"] - t0, 1),
            "evidence_limits": {"kickoff_frames": ev_limits.kickoff_frames, "kickoff_window_s": ev_limits.kickoff_window_s},
            "ground_truth_kickoffs_s": [[round(a - t0, 2), round(b - t0, 2)] for a, b in truth],
            "detector": det.summary(), "marks": rows,
            "kickoffs_detected": len(found), "kickoffs_total": len(truth),
            "false_marks": sum(1 for r in rows if not r["true_kickoff"]),
            "mirrored_confirmations": sum(1 for r in rows
                                          if r["evidence_mirrored_orientation"]["state"] == "CONFIRMED")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    result = run()
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.out.exists():
            raise SystemExit(f"refusing to overwrite {args.out}")
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
