"""Reuse the existing, verified recordings as approval evidence (read-only).

Why: the approval workflow required a TEST RUN recorded by the newest GSB
(per-frame ``processed_timing``).  The S.C. Field recordings of 2026-12-05 and
the older live runs already contain what the approvals need, with two classes
of quality that are kept apart and labelled on every value:

CURRENT  a TEST RUN record of the current detection/tracking pipeline
         (false-ball filter present, calibration-input record v2/v3, the same
         YOLO weights, tracker core and capture source as the calibration
         recording, same viewport aspect).  Frame timestamps, tracker status /
         prediction ages and the detector warm-up are taken from it.
LEGACY   an older live-run metrics file (same weights, tracker core, capture
         source and aspect, but an older pipeline: no false-ball filter, the
         ref-span calibration).  Only its stage-timing SUMMARIES are used, and
         only as BOUNDS - never as a per-frame measurement of today's pipeline.

Everything else is rejected with its reason.  Nothing is invented: a value with
no source stays "not measured".  This module never writes a file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
RUNS_DIR = PROJECT / "live_artifacts" / "launcher_runs"
LEGACY_DIR = PROJECT / "live_artifacts"
MIN_CURRENT_ROWS = 300          # a usable current record has at least this many processed frames
MIN_LEGACY_FRAMES = 300         # a usable legacy timing file has at least this many timed frames
ASPECT_TOL = 0.01               # the same rule as the runtime calibration
CURRENT_SCHEMAS = ("gsb.calibration_inputs.v2", "gsb.calibration_inputs.v3")


@dataclass
class Source:
    path: str
    kind: str                   # "current" | "legacy" | "rejected"
    reason: str
    context: dict = field(default_factory=dict)


@dataclass
class EvidenceBundle:
    reference: dict = field(default_factory=dict)
    sources: list[Source] = field(default_factory=list)
    frame_gap_ms: dict = field(default_factory=dict)
    predicted_age_frames: dict = field(default_factory=dict)
    status_counts: dict = field(default_factory=dict)
    warmup_ms: list = field(default_factory=list)
    legacy_stage_ms: dict = field(default_factory=dict)
    decision_age_bound_ms: Optional[float] = None
    problems: list[str] = field(default_factory=list)

    @property
    def current(self) -> list[Source]:
        return [s for s in self.sources if s.kind == "current"]

    @property
    def legacy(self) -> list[Source]:
        return [s for s in self.sources if s.kind == "legacy"]

    @property
    def sufficient(self) -> bool:
        """Current-pipeline frame timing and tracking, plus stage timings (legacy bounds)."""
        return bool(self.current) and bool(self.legacy) and not self.problems

    def provenance(self) -> list[dict]:
        return [{"path": s.path, "kind": s.kind, "reason": s.reason, "context": s.context} for s in self.sources]


def _stats(values: list) -> dict:
    if not values:
        return {}
    a = np.asarray(values, dtype=float)
    return {"n": int(a.size), "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max())}


def reference_from_recording(recording: Path) -> dict:
    """The pipeline fingerprint of the calibration recording (the S.C. Field evidence)."""
    data = json.loads(Path(recording).read_text(encoding="utf-8"))
    extra = data["metrics"]["extra"]
    rows = extra["calibration_inputs"]["rows"]
    return {"recording": str(recording), "yolo_weights": extra.get("yolo_weights"),
            "tracker_core": extra.get("tracker_core"), "source": extra.get("source"),
            "viewport": [rows[0][2], rows[0][3]]}


def _aspect_ok(w: float, h: float, ref: dict) -> bool:
    rw, rh = ref["viewport"]
    return abs(w / h - rw / rh) / (rw / rh) <= ASPECT_TOL


def _same_pipeline(extra: dict, ref: dict) -> Optional[str]:
    for key in ("yolo_weights", "tracker_core", "source"):
        if extra.get(key) != ref.get(key):
            return f"different {key}: {extra.get(key)!r}"
    return None


def classify_run(path: Path, ref: dict) -> tuple[Source, Optional[dict]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return Source(str(path), "rejected", f"unreadable ({type(exc).__name__})"), None
    metrics = data.get("metrics") or {}
    extra = metrics.get("extra") or {}
    ci = extra.get("calibration_inputs") or {}
    rows = ci.get("rows") or []
    if data.get("live_input") is not False:
        return Source(str(path), "rejected", "not a TEST RUN record"), None
    if len(rows) < MIN_CURRENT_ROWS:
        return Source(str(path), "rejected", f"only {len(rows)} processed frames"), None
    problem = _same_pipeline(extra, ref)
    if problem:
        return Source(str(path), "rejected", problem), None
    if ci.get("schema") not in CURRENT_SCHEMAS or "ball_filter" not in extra:
        return Source(str(path), "rejected", "older pipeline (no false-ball filter / record v1): its ball data "
                                             "is contaminated by the HUD overlay"), None
    w, h = rows[0][2], rows[0][3]
    if any((r[2], r[3]) != (w, h) for r in rows):
        return Source(str(path), "rejected", "viewport changed during the record"), None
    if not _aspect_ok(w, h, ref):
        return Source(str(path), "rejected", f"viewport {w}x{h} has another aspect than {ref['viewport']}"), None
    ts = [r[1] for r in rows]
    ctx = {"schema": ci.get("schema"), "viewport": [w, h], "frames": len(rows),
           "duration_s": round(ts[-1] - ts[0], 1), "first_frame_perf_counter_s": ts[0],
           "file_mtime": path.stat().st_mtime}
    return Source(str(path), "current", "current detection/tracking pipeline (filter, v2/v3 record, same "
                                        "weights/tracker/capture, same aspect)", ctx), data


def classify_legacy(path: Path, ref: dict) -> tuple[Source, Optional[dict]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return Source(str(path), "rejected", f"unreadable ({type(exc).__name__})"), None
    timing = data.get("timing_ms") if isinstance(data, dict) else None
    extra = (data.get("extra") or {}) if isinstance(data, dict) else {}
    if not isinstance(timing, dict) or not isinstance(timing.get("vision"), dict):
        return Source(str(path), "rejected", "no stage-timing summary"), None
    if int(data.get("frames") or 0) < MIN_LEGACY_FRAMES:
        return Source(str(path), "rejected", f"only {data.get('frames')} timed frames"), None
    problem = _same_pipeline(extra, ref)
    if problem:
        return Source(str(path), "rejected", problem), None
    vp = extra.get("viewport") or []
    if len(vp) != 4 or not _aspect_ok(vp[2], vp[3], ref):
        return Source(str(path), "rejected", f"viewport {vp} has another aspect than {ref['viewport']}"), None
    if not isinstance(timing.get("capture_queue_age"), dict):
        return Source(str(path), "rejected", "no frame-queue age (the decision-age bound needs it)"), None
    ctx = {"viewport": vp[2:], "timed_frames": data.get("frames"), "file_mtime": path.stat().st_mtime}
    return Source(str(path), "legacy", "older pipeline (no false-ball filter, ref-span calibration): stage-timing "
                                       "summaries used as BOUNDS only", ctx), data


def collect(recording: Path, runs_dir: Optional[Path] = None, legacy_dir: Optional[Path] = None) -> EvidenceBundle:
    runs_dir = RUNS_DIR if runs_dir is None else Path(runs_dir)
    legacy_dir = LEGACY_DIR if legacy_dir is None else Path(legacy_dir)
    out = EvidenceBundle()
    try:
        out.reference = reference_from_recording(recording)
    except Exception as exc:  # noqa: BLE001
        out.problems.append(f"calibration recording unreadable: {type(exc).__name__}")
        return out
    gaps: list[float] = []
    ages: list[int] = []
    for path in sorted(runs_dir.glob("run_*_test*.json")):
        src, data = classify_run(path, out.reference)
        out.sources.append(src)
        if data is None:
            continue
        extra = data["metrics"]["extra"]
        rows = extra["calibration_inputs"]["rows"]
        ts = np.asarray([r[1] for r in rows], dtype=float)
        gaps += list(np.diff(ts) * 1000.0)
        for r in rows:
            out.status_counts[r[10]] = out.status_counts.get(r[10], 0) + 1
            if r[10] == "predicted" and isinstance(r[11], int):
                ages.append(r[11])
        warm = (extra.get("detector_warmup") or {}).get("ms")
        if warm is not None:
            out.warmup_ms.append(float(warm))
    out.frame_gap_ms = _stats(gaps)
    out.predicted_age_frames = _stats(ages)
    stage_max: dict[str, float] = {}
    for path in sorted(legacy_dir.glob("live_match_metrics*.json")):
        src, data = classify_legacy(path, out.reference)
        out.sources.append(src)
        if data is None:
            continue
        for stage, s in data["timing_ms"].items():
            if isinstance(s, dict) and s.get("max") is not None:
                prev = out.legacy_stage_ms.get(stage, {})
                out.legacy_stage_ms[stage] = {"p95": max(prev.get("p95", 0.0), float(s.get("p95", 0.0))),
                                              "max": max(prev.get("max", 0.0), float(s["max"]))}
                stage_max[stage] = out.legacy_stage_ms[stage]["max"]
    if out.legacy and all(k in stage_max for k in ("capture_queue_age", "vision", "tracking")):
        # a conservative BOUND: the sum of per-stage maxima (different frames), not a measurement
        out.decision_age_bound_ms = sum(stage_max.get(k, 0.0) for k in
                                        ("capture_queue_age", "vision", "tracking", "observation", "policy"))
    if not out.current:
        out.problems.append("no current-pipeline TEST RUN record passed the compatibility checks")
    if not out.legacy:
        out.problems.append("no legacy stage-timing record passed the compatibility checks")
    return out
