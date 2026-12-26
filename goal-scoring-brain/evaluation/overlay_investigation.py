"""Score the false-ball filter on a TEST RUN recording (read-only).

    python evaluation/overlay_investigation.py <launcher run record>

Measurements only: the recording holds the tracker's box, so boxes that are
tracker predictions (identical box, or moved with an identical size) are not
counted as detections (approximation; the recording has no status).

Labels for SCORING only (the filter never sees them):
  overlay_column  < 60 px, within 6 px of x = 901 (the right-edge indicator), any y
  genuine         >= 60 px (the real ball's size range)
  unknown_small   < 60 px anywhere else (not classifiable from this data)
Filter outcomes: overlay (rejected) / static (kept, never a calibration sample)
/ usable (kept, may be a calibration sample).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

from ball_scale_replay import is_measurement  # noqa: E402
from live.ball_filter import ScreenFixedBallFilter  # noqa: E402


def label(b) -> str:
    cx = (b[0] + b[2]) / 2
    d = 0.5 * ((b[2] - b[0]) + (b[3] - b[1]))
    if d >= 60:
        return "genuine"
    return "overlay_column" if abs(cx - 901) <= 6 else "unknown_small"


def score(rows: list) -> dict:
    f = ScreenFixedBallFilter()
    table: dict[str, dict[str, int]] = {}
    unusable_wrong, usable_wrong = [], []
    prev = None
    first_proof = None
    for r in rows:
        b = r[8]
        det = b if is_measurement(b, prev) else None
        prev = b
        f.classify(t=r[1], viewport=(r[2], r[3]), ball_boxes=[det] if det else [], ref1_boxes=[r[4]] if r[4] else [])
        if f.fixed and first_proof is None:
            first_proof = round(r[1] - rows[0][1], 2)
        if not det:
            continue
        outcome = f.last_status[0]
        if outcome == "kept":
            ok, _why = f.sample_usable(type("B", (), {"bbox": det, "status": "measured"})())
            outcome = "usable" if ok else "static"
        lab = label(det)
        table.setdefault(lab, {}).setdefault(outcome, 0)
        table[lab][outcome] += 1
        if lab != "genuine" and outcome == "usable":
            usable_wrong.append((round(r[1] - rows[0][1], 2), [round(v, 1) for v in det]))
    return {"by_label": table, "first_overlay_proof_s": first_proof, "filter": f.summary(),
            "incorrect_usable_samples": len(usable_wrong), "incorrect_usable_examples": usable_wrong[:20]}


def main(path: str) -> int:
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = [r for r in rec["metrics"]["extra"]["calibration_inputs"]["rows"] if r[1] is not None]
    out = {"schema": "gsb.overlay_investigation.v1", "recording": path, "frames": len(rows), **score(rows)}
    dest = ROOT / "evaluation_artifacts" / f"overlay_investigation_{time.strftime('%Y%m%d-%H%M%S')}.json"
    if dest.exists():
        raise SystemExit(f"refusing to overwrite {dest}")
    dest.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    print("written", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
