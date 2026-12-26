"""The operator approval workflow for the first supervised S.C. Field run.

What it does (no Tk here; the launcher shows it):
* collects every value live control needs, each with its PROPOSED value and
  where that proposal comes from;
* adds what the latest TEST RUN measured (stage timings, frame age / gaps,
  tracking, calibration coverage), so the operator approves values that were
  measured, and warns where a measurement contradicts a proposal;
* builds the approval record that ONLY the launcher writes, ONLY after the
  operator's explicit confirmation (live/approved_values.write_operator_approval).

Nothing here approves anything.  Proposals are never used for real input: a
TEST RUN may rehearse them (no key is ever sent), START BOT needs the file.

Sources of the proposals
------------------------
* S2 runtime limits: the candidates of docs/handoff/GSB-S9-APPROVAL-DECISIONS.md
  §1 (each with its documented basis), shown next to the TEST RUN measurement.
* S4 kickoff evidence: 10 consecutive frames (S9 §2 candidate); window 3.5 s:
  in the S.C. Field recording every kickoff that reached 10 consecutive
  horizontally calibrated frames did so within 3.13 s of the countdown start,
  and both cars stayed in their own halves for at least 3.63 s
  (live_artifacts/scfield_calibration_proposal.json, kickoff_evidence_availability).
* S.C. Field calibration: live_artifacts/scfield_calibration_proposal.json
  (evaluation/scfield_calibration_proposal.py, from the S.C. Field recording).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from live.orientation import OrientationEvidenceLimits
from live.runtime_guard import OPTIONAL_LIMITS, REQUIRED_LIMITS, RuntimeLimits
from live.scfield_calibration import ScFieldCalibrationParams

PROJECT = Path(__file__).resolve().parents[1]
DOCS = PROJECT.parent / "docs" / "handoff"
S9_DOC = DOCS / "GSB-S9-APPROVAL-DECISIONS.md"
SCFIELD_PROPOSAL = PROJECT / "live" / "calibration_evidence" / "scfield_calibration_proposal.json"
RUNS_DIR = PROJECT / "live_artifacts" / "launcher_runs"
LEGACY_DIR = PROJECT / "live_artifacts"  # older live-run metrics (stage-timing bounds)
MIN_MEASURED_FRAMES = 300  # a TEST RUN must have processed at least this many frames to count as a measurement

#: S9 §1 candidates (value, basis) - documented there, not invented here
RUNTIME_LIMIT_CANDIDATES: dict[str, tuple[Any, str]] = {
    "max_decision_frame_age_s": (0.15, "S9: queue age p95 48 ms + vision p95 40 ms + loop p95 44 ms ~ 130 ms"),
    "max_frame_gap_s": (0.15, "S9: loop max 62 ms; the bridge zeroes velocities above 0.5 s"),
    "max_future_timestamp_s": (0.01, "S9: one perf_counter clock; any future stamp is a bug"),
    "freshness_escalation_s": (1.0, "S9: 30 frames"),
    "capture_stall_s": (0.25, "S9: capture read max 36.7 ms (about 7x headroom)"),
    "capture_dead_s": (2.0, "S9: source-derived (the S1 capture wait was 2.0 s)"),
    "loop_stage_limit_s": (1.0, "S9: stage times are tens of ms (needs the measured stage times)"),
    "max_predicted_frames": (2, "S9: 67 ms of coasting"),
    "max_time_since_measured_s": (0.2, "S9: 6 frames"),
    "require_confirmed_ball": (True, "S9: safety default"),
    "min_confirmed_hits": (2, "S9: source-derived (tracker min_hits=2)"),
    "sustained_loss_s": (3.0, "S9: source-derived (max_lost_frames=90 at 30 fps)"),
    "metrics_window": (1800, "S9: 60 s at 30 fps (no safety effect)"),
    "watchdog_tick_s": (0.05, "S9: 1.5 frames"),
    "watchdog_heartbeat_limit_s": (0.5, "S9: 10 ticks"),
    "setup_stage_limit_s": (None, "S9: optional; none = monitor only (cold model load unmeasured)"),
}
#: tracking limits re-derived from an offline replay of the real tracker on the S.C. Field
#: recording (docs/handoff/GSB-TRACKING-LIMITS-INVESTIGATION.md); they replace the S9
#: candidates as PROPOSALS only (the S9 value is quoted in the basis)
TRACKING_LIMITS_DOC = DOCS / "GSB-TRACKING-LIMITS-INVESTIGATION.md"
TRACKING_RECOMMENDATIONS: dict[str, tuple[Any, str]] = {
    "max_predicted_frames": (3, "tracking investigation: real-tracker replay, p90 position error after 3 "
                                "predicted frames ball 0.16 / car 0.23 diameters (<= calibration p90 0.23); "
                                "S9 candidate 2"),
    "max_time_since_measured_s": (0.10, "tracking investigation: p90 ball error 0.16 diameters at 0.05-0.10 s, "
                                        "0.27 at 0.10-0.15 s, 0.38 at 0.15-0.20 s; S9 candidate 0.2 s"),
    "sustained_loss_s": (6.0, "tracking investigation: keys are released during every loss, so this limit only "
                              "decides when the run ENDS; at 6 s the recording ends 0 times (3 s: 3 times in 155 s "
                              "after the ball-selection fix, 4 before; goal resets up to 5.6 s); one recording only; "
                              "S9 candidate 3.0 s"),
}
#: Final per-value decisions (docs/handoff/GSB-FINAL-CALIBRATION-DECISIONS.md).
#: decision: APPROVE (evidence supports the proposal) | CHANGE (the proposed value
#: below replaces it, evidence-based) | REJECT / UNRESOLVED (blocks approval).
#: evidence: CURRENT = 2026-12-05 S.C. Field recordings of today's pipeline or their
#: replay; LEGACY = older-pipeline upper bound; SOURCE = code / physics / S9 design.
#: GSB-LIVE-CALIBRATION-SCALE.md (2026-12-10): the live cm did not match the
#: physics.json geometry the simulator trains on (x read ~9 % wide, y ~6-9 %
#: short).  Measured on wall / floor / ceiling contacts in 7 probes + 7 matches
#: of 2026-12-10 (reading -> geometry).  Effective only after approval.
SCALE_EVIDENCE = ("GSB-LIVE-CALIBRATION-SCALE.md: the detected goal inner edge is not the goal line (cars and ball "
                  "touch the end wall ~0.7 diameters beyond it) and the screen's vertical is compressed against its "
                  "horizontal (~0.86).  Anchors (live cm -> geometry cm): car centre on the end wall 2267 (probes) / "
                  "2312 (opponent, matches) / 2241 (own car, matches) -> 2099; ball on the end wall 2194 -> 1979; "
                  "ball floor->ceiling 163..2395 -> 150..2533; car floor->ceiling 56..2474 -> 30..2653")
CALIBRATION_OVERRIDES: dict[str, tuple[Any, str]] = {
    "x_cm_per_diam": (262.0, "NEW (was 285.98 = 2129.46 / 7.4461 on both axes): horizontal anchors imply "
                             "264.8 / 259.7 / 267.9 / 258.0 cm per diameter (2 % spread); " + SCALE_EVIDENCE),
    "z_cm_per_diam": (306.0, "NEW (was 285.98): floor->ceiling spans imply 305.4 +- 1.3 (ball) and 310.3 +- 4.2 "
                             "(car) cm per diameter; " + SCALE_EVIDENCE),
    "goal_bottom_z_diam": (2.26, "CHANGE from 2.34 (operator value of 2026-12-08): with z_cm_per_diam 306 every "
                                 "height read ~25 cm high (car at rest 60 vs 30, ball at rest 174 vs 150, ball on "
                                 "the ceiling 2563 vs 2533); the ground line moves up 0.08 diameters. Keep 2.34 only "
                                 "together with the old axis scale (GSB-LIVE-CALIBRATION-SCALE.md)"),
    "floor_edge_a_per_d": (2.703, "CHANGE from 2.783 by the same -0.08 diameters as goal_bottom_z_diam (the floor-edge "
                                  "fit reproduces the goal ground line; GSB-LIVE-CALIBRATION-SCALE.md). Fit: "
                                  "GSB-VERTICAL-REFERENCE.md: live run 2026-12-10 03:48, 1,111 goal frames: "
                                  "ground = floor edge + a*d + b, error p50 0.084 / p90 0.205 diameters "
                                  "(held-out half p90 0.235); usable in 1,372 of 1,372 frames that had no goal"),
    "floor_edge_b_px": (-93.419, "as floor_edge_a_per_d (offset in px at the 974 px calibration width)"),
    "vertical_hold_s": (0.25, "CHANGE from 0.5 s: ground-line error p90 0.094 diameters for holds <= 0.25 s, "
                              "0.377 for 0.25-0.5 s (above the calibration p90 0.23, the criterion used for the "
                              "tracking limits); VERIFIED frames 25.6% instead of 27.9%"),
}
DECISIONS: dict[str, dict[str, str]] = {
    # -- S2 ----------------------------------------------------------------------------
    "max_decision_frame_age_s": dict(decision="APPROVE", unit="s", evidence="LEGACY BOUND + CURRENT",
        reason="older-pipeline sum of stage maxima 114 ms < 150 ms; today's frame gaps p99 51 ms; enforced per frame live",
        risk="too high: acts on positions up to 0.15 s old; too low: frequent releases (safe)"),
    "max_frame_gap_s": dict(decision="APPROVE", unit="s", evidence="CURRENT",
        reason="today's processed frame gaps p99 51 ms, max 97 ms (19,767 gaps)",
        risk="too high: velocities from long gaps; too low: releases after normal jitter (safe)"),
    "max_future_timestamp_s": dict(decision="APPROVE", unit="s", evidence="SOURCE",
        reason="one perf_counter clock: any future stamp is a bug", risk="none in practice"),
    "freshness_escalation_s": dict(decision="APPROVE", unit="s", evidence="SOURCE",
        reason="S9 design (30 frames); stale frames never persisted in the recordings",
        risk="too high: keeps running without control longer (keys up)"),
    "capture_stall_s": dict(decision="APPROVE", unit="s", evidence="CURRENT",
        reason="largest frame gap 97 ms: 2.6x headroom", risk="too high: blind frames before release (keys up after it)"),
    "capture_dead_s": dict(decision="APPROVE", unit="s", evidence="SOURCE",
        reason="the S1 capture wait (2.0 s)", risk="ends the run on a dead capture; keys already released"),
    "loop_stage_limit_s": dict(decision="APPROVE", unit="s", evidence="LEGACY BOUND + CURRENT",
        reason="slowest stage 52 ms (older pipeline); today's frame gaps <= 97 ms: 10x headroom",
        risk="too high: a hung stage is detected later (watchdog stops the run)"),
    "max_predicted_frames": dict(decision="APPROVE", unit="frames", evidence="CURRENT (replay)",
        reason="post-fix replay: p90 error 0.16 (ball) / 0.23 (car) diameters <= calibration p90; 67.6% controllable",
        risk="too high: acts on extrapolated positions; too low: more releases (safe)"),
    "max_time_since_measured_s": dict(decision="APPROVE", unit="s", evidence="CURRENT (replay)",
        reason="p90 ball error 0.16 diameters at <= 0.10 s (0.27 at 0.10-0.15 s)",
        risk="too high: prediction errors above the calibration error"),
    "require_confirmed_ball": dict(decision="APPROVE", unit="bool", evidence="SOURCE + CURRENT",
        reason="tracker min_hits=2; unconfirmed primary ball in 3.9% of frames",
        risk="False: a one-frame false ball could drive the policy"),
    "min_confirmed_hits": dict(decision="APPROVE", unit="hits", evidence="SOURCE",
        reason="the tracker's own confirmation (min_hits=2)", risk="too low: false balls; too high: slower start"),
    "sustained_loss_s": dict(decision="APPROVE", unit="s", evidence="CURRENT (replay)",
        reason="keys are up during every loss; 0 run endings at 6 s in the recording (3 at 3 s); goal resets <= 5.6 s",
        risk="no key risk; too low ends runs on goal resets, too high keeps an idle run alive longer"),
    "metrics_window": dict(decision="APPROVE", unit="frames", evidence="SOURCE",
        reason="per-frame metric memory only", risk="none (memory)"),
    "watchdog_tick_s": dict(decision="APPROVE", unit="s", evidence="SOURCE",
        reason="S9 design (1.5 frames)", risk="too high: slower stall detection"),
    "watchdog_heartbeat_limit_s": dict(decision="APPROVE", unit="s", evidence="SOURCE",
        reason="S9 design (10 ticks)", risk="too low: false watchdog stop (safe)"),
    "setup_stage_limit_s": dict(decision="APPROVE", unit="s", evidence="CURRENT",
        reason="left unset (monitor only): detector warm-up measured 230-3,943 ms; no key is sent during setup",
        risk="a hung setup is not timed out (no input is possible then)"),
    # -- S4 ----------------------------------------------------------------------------
    "kickoff_frames": dict(decision="APPROVE", unit="frames", evidence="CURRENT (replay of the real monitor)",
        reason="6 of 6 real S.C. Field kickoffs confirm; a mirrored setting never confirms",
        risk="too low: one noisy frame decides; failure modes are EXPIRED / CONTRADICTED (no control)"),
    "kickoff_window_s": dict(decision="APPROVE", unit="s", evidence="CURRENT (replay of the real monitor)",
        reason="confirmations 0.23-3.13 s after the countdown start; cars stay in their halves >= 3.63 s",
        risk="press F9 at the countdown start: 0.5-1 s late costs one kickoff in six (no control, safe)"),
    # -- S.C. Field calibration ---------------------------------------------------------
    "viewport_w": dict(decision="APPROVE", unit="px", evidence="CURRENT",
        reason="all 12-05 recordings 974x548", risk="other aspect: calibration INVALID (no control)"),
    "viewport_h": dict(decision="APPROVE", unit="px", evidence="CURRENT",
        reason="all 12-05 recordings 974x548", risk="as viewport_w"),
    "beta_per_px": dict(decision="APPROVE", unit="1/px", evidence="CURRENT",
        reason="dolly fit on both goals, sides agree within 1.4%", risk="wrong: positions far from ref1 drift (route check rejects)"),
    "origin_K_diam": dict(decision="APPROVE", unit="ball diameters", evidence="CURRENT",
        reason="goal-midpoint origin (training contract); kickoff positions agree across 3 recordings",
        risk="wrong: all positions shift; the goal route cross-check rejects > 0.6 diameters"),
    "goal_left_x_diam": dict(decision="APPROVE", unit="ball diameters", evidence="CURRENT",
        reason="model fit, symmetric with the right landmark", risk="wrong: scale error (cm per diameter)"),
    "goal_right_x_diam": dict(decision="APPROVE", unit="ball diameters", evidence="CURRENT",
        reason="model fit, symmetric with the left landmark", risk="as goal_left_x_diam"),
    "goal_bottom_z_diam": dict(decision="CHANGE", unit="ball diameters", evidence="CURRENT (live 2026-12-10)",
        reason=CALIBRATION_OVERRIDES["goal_bottom_z_diam"][1],
        risk="wrong: heights offset (ground contact / grounded flag); approve together with z_cm_per_diam"),
    "goal_h_over_d": dict(decision="APPROVE", unit="ratio", evidence="CURRENT",
        reason="549 frames, proxy error 3.5%", risk="wrong: proxy zoom rejected by the agreement gates"),
    "ref1_width_A": dict(decision="APPROVE", unit="ratio", evidence="CURRENT",
        reason="1,627 frames; the three recordings agree within ~1%", risk="as goal_h_over_d"),
    "sigma_zoom_ball": dict(decision="APPROVE", unit="fraction", evidence="CURRENT",
        reason="measured frame-to-frame ball size jitter", risk="fusion weight only"),
    "sigma_zoom_goal": dict(decision="APPROVE", unit="fraction", evidence="CURRENT",
        reason="measured goal-proxy error", risk="fusion weight only"),
    "sigma_zoom_ref1": dict(decision="APPROVE", unit="fraction", evidence="CURRENT",
        reason="measured ref1-proxy error", risk="fusion weight only"),
    "max_proxy_disagreement": dict(decision="APPROVE", unit="fraction", evidence="CURRENT (replay)",
        reason="analysis gate; replay inconsistent frames 0.35%", risk="too high: up to 10% scale error on proxy frames"),
    "max_zoom_jump": dict(decision="APPROVE", unit="fraction", evidence="CURRENT (replay)",
        reason="analysis gate; ball zoom changes 0.7% per frame", risk="as max_proxy_disagreement"),
    "max_zoom_age_s": dict(decision="APPROVE", unit="s", evidence="CURRENT (replay)",
        reason="analysis gate; replay coverage reported", risk="too high: stale zoom reference"),
    "max_route_disagreement_diam": dict(decision="APPROVE", unit="ball diameters", evidence="CURRENT (replay)",
        reason="two-route disagreement p90 0.23; gate at 0.6 rejects gross errors", risk="too high: misplaced landmark accepted"),
    "vertical_hold_s": dict(decision="CHANGE", unit="s", evidence="CURRENT (validation)",
        reason=CALIBRATION_OVERRIDES["vertical_hold_s"][1], risk="too high: height errors up to ~1 m in hold frames"),
    "floor_edge_a_per_d": dict(decision="CHANGE", unit="px per ball-diameter px", evidence="CURRENT (live 2026-12-10)",
        reason=CALIBRATION_OVERRIDES["floor_edge_a_per_d"][1],
        risk="wrong: heights offset when no goal is on screen; clear both floor_edge values to switch it off"),
    "floor_edge_b_px": dict(decision="CHANGE", unit="px", evidence="CURRENT (live 2026-12-10)",
        reason=CALIBRATION_OVERRIDES["floor_edge_b_px"][1], risk="as floor_edge_a_per_d"),
    "x_cm_per_diam": dict(decision="CHANGE", unit="cm per ball diameter", evidence="CURRENT (live 2026-12-10)",
        reason=CALIBRATION_OVERRIDES["x_cm_per_diam"][1],
        risk="wrong: horizontal distances scaled (walls, goals, velocities); set both axis scales or neither "
             "(neither = the old 285.98 on both axes)"),
    "z_cm_per_diam": dict(decision="CHANGE", unit="cm per ball diameter", evidence="CURRENT (live 2026-12-10)",
        reason=CALIBRATION_OVERRIDES["z_cm_per_diam"][1],
        risk="wrong: heights scaled (ceiling, goal opening, jumps, grounded flag); as x_cm_per_diam"),
    "K_anchor_u_r1_px": dict(decision="APPROVE", unit="px", evidence="n/a (reporting only)",
        reason="reporting only, left unset (no effect on control)", risk="none"),
    "sigma_beta": dict(decision="APPROVE", unit="1/px", evidence="n/a (reporting only)",
        reason="reporting only, left unset (no effect on control)", risk="none"),
    "sigma_K_diam": dict(decision="APPROVE", unit="ball diameters", evidence="n/a (reporting only)",
        reason="reporting only, left unset (no effect on control)", risk="none"),
}
BLOCKING_DECISIONS = ("REJECT", "UNRESOLVED")


ORIENTATION_CANDIDATES: dict[str, tuple[Any, str]] = {
    "kickoff_frames": (10, "S9 candidate; S.C. Field recording: reached in 4 of 5 kickoffs (the 5th expires: "
                           "safe, start again at the next kickoff)"),
    "kickoff_window_s": (3.5, "S.C. Field recording: 10 frames reached <= 3.13 s after the countdown start; "
                              "both cars stay in their own halves >= 3.63 s"),
}


@dataclass
class Item:
    group: str
    name: str
    proposed: Any
    basis: str
    measured: str = ""
    warning: str = ""
    unit: str = ""
    decision: str = "UNRESOLVED"
    evidence: str = ""
    reason: str = ""
    risk: str = ""


def _decorate(item: Item) -> Item:
    """Attach the final decision (unit, evidence label, reason, risk).  A value with
    no recorded decision stays UNRESOLVED, which blocks approval."""
    d = DECISIONS.get(item.name)
    if d is not None:
        item.unit, item.decision, item.evidence = d["unit"], d["decision"], d["evidence"]
        item.reason, item.risk = d["reason"], d["risk"]
    return item


@dataclass
class Proposals:
    items: list[Item] = field(default_factory=list)
    scfield_params: Optional[ScFieldCalibrationParams] = None
    scfield_problems: list[str] = field(default_factory=list)
    measurement_file: Optional[str] = None
    measurement_frames: int = 0
    proposal_path: Optional[str] = None
    problems: list[str] = field(default_factory=list)
    #: "test_run" (a record with per-frame timings) or "existing_recordings" (evidence reuse)
    evidence_basis: Optional[str] = None
    reuse: Any = None  # live.evidence_reuse.EvidenceBundle when the existing recordings are used

    @property
    def unresolved(self) -> list["Item"]:
        return [i for i in self.items if i.decision in BLOCKING_DECISIONS]

    @property
    def measured(self) -> bool:
        if self.measurement_file is not None and self.measurement_frames >= MIN_MEASURED_FRAMES:
            return True
        return self.reuse is not None and self.reuse.sufficient

    def measurement_summary(self) -> str:
        if self.evidence_basis == "test_run":
            return f"TEST RUN with per-frame timings: {self.measurement_file} ({self.measurement_frames} frames)"
        if self.reuse is not None and self.reuse.sufficient:
            cur = ", ".join(Path(s.path).name for s in self.reuse.current)
            leg = ", ".join(Path(s.path).name for s in self.reuse.legacy)
            return (f"existing recordings: CURRENT pipeline {cur}; LEGACY stage-timing bounds {leg} "
                    "(older pipeline; bounds only, not per-frame measurements)")
        return "no measurement"


# ---------------------------------------------------------------------------
def load_scfield_proposal(path: Optional[Path] = None) -> tuple[Optional[ScFieldCalibrationParams], list[str], dict]:
    path = SCFIELD_PROPOSAL if path is None else Path(path)
    if not path.is_file():
        return None, [f"proposal file missing: {path}"], {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return None, [f"proposal unreadable: {type(exc).__name__}"], {}
    params, problems = ScFieldCalibrationParams.from_dict(data.get("scfield_calibration"))
    return params, problems, data


def latest_test_run(runs_dir: Optional[Path] = None) -> Optional[Path]:
    """The newest TEST RUN record that contains per-frame timings."""
    runs_dir = RUNS_DIR if runs_dir is None else Path(runs_dir)
    if not runs_dir.is_dir():
        return None
    for p in sorted(runs_dir.glob("run_*_test*.json"), key=lambda q: q.stat().st_mtime, reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if (data.get("metrics", {}).get("extra", {}) or {}).get("processed_timing"):
            return p
    return None


def _pct(values: list, q: float) -> Optional[float]:
    return None if not values else float(np.percentile(np.asarray(values, dtype=float), q))


def measurements(record_path: Path) -> dict[str, Any]:
    data = json.loads(Path(record_path).read_text(encoding="utf-8"))
    extra = data.get("metrics", {}).get("extra", {}) or {}
    proc = extra.get("processed_timing") or {}
    out: dict[str, Any] = {"frames": int(proc.get("frames", 0))}
    for key in ("frame_age_ms", "frame_gap_ms", "loop_ms", "vision_ms", "tracking_ms", "observation_ms"):
        v = proc.get(key) or []
        out[key] = {"p50": _pct(v, 50), "p95": _pct(v, 95), "p99": _pct(v, 99), "max": max(v) if v else None}
    for role in ("ball", "player"):
        ages = proc.get(f"{role}_predicted_age_frames") or []
        out[f"{role}_predicted_age_p95"] = _pct(ages, 95)
        out[f"{role}_status"] = proc.get(f"{role}_status") or {}
    warm = extra.get("detector_warmup") or {}
    out["detector_warmup_ms"] = warm.get("ms")
    cal = (data.get("final_status") or {}).get("calibration") or {}
    out["calibration_state_counts"] = cal.get("state_counts") or {}
    return out


def _fmt(stat: dict, unit: str = "ms") -> str:
    if not stat or stat.get("p50") is None:
        return "not measured"
    return f"p50 {stat['p50']:.0f} / p95 {stat['p95']:.0f} / p99 {stat['p99']:.0f} / max {stat['max']:.0f} {unit}"


def build_proposals(*, proposal_path: Optional[Path] = None, record_path: Optional[Path] = None,
                    runs_dir: Optional[Path] = None, legacy_dir: Optional[Path] = None) -> Proposals:
    out = Proposals()
    record = record_path if record_path is not None else latest_test_run(runs_dir)
    m: dict[str, Any] = {}
    if record is not None:
        try:
            m = measurements(record)
            out.measurement_file, out.measurement_frames = str(record), int(m.get("frames", 0))
        except Exception as exc:  # noqa: BLE001
            out.problems.append(f"TEST RUN record unreadable: {type(exc).__name__}")
    if out.measured:
        out.evidence_basis = "test_run"
    else:
        # evidence reuse: the verified existing recordings (provenance on every value)
        from live import evidence_reuse

        _p, _probs, pdata = load_scfield_proposal(proposal_path)
        recording = PROJECT / pdata["recording"] if pdata.get("recording") else None
        if recording is not None and recording.is_file():
            out.reuse = evidence_reuse.collect(recording, runs_dir=RUNS_DIR if runs_dir is None else runs_dir,
                                               legacy_dir=LEGACY_DIR if legacy_dir is None else legacy_dir)
            if out.reuse.sufficient:
                out.evidence_basis = "existing_recordings"
            else:
                out.problems += [f"existing recordings: {x}" for x in out.reuse.problems]
    if not out.measured:
        out.problems.append(f"no measurement: neither a TEST RUN with per-frame timings (>= {MIN_MEASURED_FRAMES} "
                            "frames) nor compatible existing recordings")

    # -- S2 ------------------------------------------------------------------------
    age, gap, loop = m.get("frame_age_ms") or {}, m.get("frame_gap_ms") or {}, m.get("loop_ms") or {}
    stage_max = max([s.get("max") or 0 for s in (m.get("vision_ms") or {}, m.get("tracking_ms") or {},
                                                  m.get("observation_ms") or {})] or [0]) if m else None
    measured_text = {
        "max_decision_frame_age_s": "frame age at the observation: " + _fmt(age),
        "max_frame_gap_s": "processed frame gaps: " + _fmt(gap),
        "capture_stall_s": "processed frame gaps: " + _fmt(gap),
        "capture_dead_s": "processed frame gaps: " + _fmt(gap),
        "loop_stage_limit_s": "" if not m else f"slowest single stage (vision/tracking/observation): {stage_max:.0f} ms",
        "max_predicted_frames": "" if not m else f"predicted ball age p95: {m.get('ball_predicted_age_p95')}",
        "setup_stage_limit_s": "" if not m else f"detector warm-up: {m.get('detector_warmup_ms')} ms",
    }
    reuse = out.reuse if out.evidence_basis == "existing_recordings" else None
    if reuse is not None:
        measured_text = _reuse_texts(reuse)
    for name in REQUIRED_LIMITS + OPTIONAL_LIMITS:
        value, basis = TRACKING_RECOMMENDATIONS.get(name) or RUNTIME_LIMIT_CANDIDATES[name]
        item = Item("S2 runtime limits", name, value, basis, measured_text.get(name, ""))
        if reuse is not None:
            item.warning = _reuse_warning(name, value, reuse)
        if m:
            if name == "max_decision_frame_age_s" and age.get("p95") and age["p95"] / 1000.0 > value:
                item.warning = "the measured p95 frame age exceeds this limit: control would be released often"
            if name == "max_frame_gap_s" and gap.get("p95") and gap["p95"] / 1000.0 > value:
                item.warning = "the measured p95 frame gap exceeds this limit"
            if name == "loop_stage_limit_s" and stage_max and stage_max / 1000.0 > value:
                item.warning = "a measured stage took longer than this limit"
        out.items.append(_decorate(item))

    # -- S4 ------------------------------------------------------------------------
    for name, (value, basis) in ORIENTATION_CANDIDATES.items():
        out.items.append(_decorate(Item("S4 kickoff evidence", name, value, basis)))

    # -- S.C. Field calibration ---------------------------------------------------
    params, problems, data = load_scfield_proposal(proposal_path)
    out.proposal_path = str(SCFIELD_PROPOSAL if proposal_path is None else proposal_path)
    out.scfield_params, out.scfield_problems = params, problems
    if params is not None:
        cov = ((data.get("evidence") or {}).get("coverage_by_vertical_hold_s") or {}).get(
            str(params.vertical_hold_s), {})
        basis = (f"S.C. Field recording {data.get('recording')} (sha256 {str(data.get('recording_sha256'))[:12]}...); "
                 f"replay: VERIFIED {cov.get('verified_share')}, horizontal {cov.get('horizontal_share')}, "
                 f"inconsistent {cov.get('invalid_share')} of frames")
        cal_counts = m.get("calibration_state_counts") if m else None
        values = params.to_dict()
        for k in ScFieldCalibrationParams.OPTIONAL:   # optional sources are always shown
            values.setdefault(k, getattr(params, k))
        for k, v in values.items():
            measured = ""
            if k == "viewport_w" and cal_counts:
                measured = f"TEST RUN calibration states: {cal_counts}"
            if k in CALIBRATION_OVERRIDES:
                v = CALIBRATION_OVERRIDES[k][0]       # an evidence-based change of the proposal
            out.items.append(_decorate(Item("S.C. Field calibration", k, v, basis if k == "viewport_w" else "",
                                            measured)))
    else:
        out.problems += problems
    return out


def _reuse_texts(r: Any) -> dict[str, str]:
    gap = r.frame_gap_ms
    ages = r.predicted_age_frames
    cur = f"CURRENT ({len(r.current)} S.C. Field TEST RUNs of 2026-12-05)"
    gap_text = (f"{cur}: processed frame gaps p50 {gap['p50']:.0f} / p95 {gap['p95']:.0f} / p99 {gap['p99']:.0f} / "
                f"max {gap['max']:.0f} ms (n={gap['n']})") if gap else "not measured"
    vision = r.legacy_stage_ms.get("vision", {})
    out = {
        "max_frame_gap_s": gap_text, "capture_stall_s": gap_text, "capture_dead_s": gap_text,
        "max_decision_frame_age_s": (
            f"LEGACY BOUND (older pipeline): sum of stage maxima {r.decision_age_bound_ms:.0f} ms - not a per-frame "
            f"measurement of today's pipeline; {gap_text}" if r.decision_age_bound_ms is not None else "not measured"),
        "loop_stage_limit_s": (f"LEGACY BOUND (older pipeline): slowest stage max vision {vision.get('max', 0):.0f} ms"
                               if vision else "not measured"),
        "setup_stage_limit_s": f"CURRENT: detector warm-up {', '.join(f'{w:.0f}' for w in r.warmup_ms)} ms",
    }
    if ages:
        track = (f"{cur}: predicted ball age p50 {ages['p50']:.0f} / p95 {ages['p95']:.0f} frames; status "
                 f"{r.status_counts}. Most predicted frames are a tracker-selection artefact (see the "
                 "tracking investigation)")
        out["max_predicted_frames"] = track
        out["max_time_since_measured_s"] = track
        out["sustained_loss_s"] = track
    return out


def _reuse_warning(name: str, value: Any, r: Any) -> str:
    gap = r.frame_gap_ms
    if name == "max_frame_gap_s" and gap and gap["p95"] / 1000.0 > value:
        return "the measured p95 frame gap exceeds this limit"
    if name == "max_decision_frame_age_s" and r.decision_age_bound_ms and r.decision_age_bound_ms / 1000.0 > value:
        return "the LEGACY bound exceeds this limit"
    if name == "loop_stage_limit_s":
        vmax = r.legacy_stage_ms.get("vision", {}).get("max")
        if vmax and vmax / 1000.0 > value:
            return "a LEGACY stage maximum exceeds this limit"
    return ""


def proposed_values_for_test_run(p: Proposals) -> tuple[RuntimeLimits, OrientationEvidenceLimits,
                                                       Optional[ScFieldCalibrationParams]]:
    """The PROPOSED sets a TEST RUN may rehearse (never used for real input)."""
    rl = {i.name: i.proposed for i in p.items if i.group == "S2 runtime limits"}
    ok = {i.name: i.proposed for i in p.items if i.group == "S4 kickoff evidence"}
    cal = {i.name: i.proposed for i in p.items if i.group == "S.C. Field calibration"}
    # the DECIDED values (proposal file + evidence-based changes), exactly what APPROVE would write
    params = ScFieldCalibrationParams(**cal) if cal else p.scfield_params
    return RuntimeLimits(**rl), OrientationEvidenceLimits(**ok), params


def _coerce(name: str, text: Any, reference: Any) -> Any:
    if text is None or (isinstance(text, str) and text.strip().lower() in ("", "none")):
        return None
    if isinstance(reference, bool) or str(text).strip().lower() in ("true", "false"):
        return str(text).strip().lower() == "true"
    if isinstance(reference, int) and not isinstance(reference, bool):
        return int(str(text).strip())
    return float(str(text).strip())


def approval_record(p: Proposals, edited: dict[tuple[str, str], Any], *, notes: str = "") -> tuple[Optional[dict], list[str]]:
    """The v2 approval record from the operator's (possibly edited) values.
    Returns ``(record, problems)``; the record is None when anything is wrong."""
    from live.approved_values import build_v2_record

    problems: list[str] = []
    if not p.measured:
        problems.append("approve only with a measurement: a TEST RUN, or compatible existing recordings")
    for item in p.unresolved:
        problems.append(f"{item.name}: {item.decision} - {item.reason or 'no decision recorded'}")
    values: dict[str, dict[str, Any]] = {"S2 runtime limits": {}, "S4 kickoff evidence": {},
                                         "S.C. Field calibration": {}}
    for item in p.items:
        raw = edited.get((item.group, item.name), item.proposed)
        try:
            values[item.group][item.name] = _coerce(item.name, raw, item.proposed)
        except ValueError:
            problems.append(f"{item.name}: not a number: {raw!r}")
    if problems:
        return None, problems
    rl = RuntimeLimits(**values["S2 runtime limits"])
    ok = OrientationEvidenceLimits(**values["S4 kickoff evidence"])
    sc = ScFieldCalibrationParams(**values["S.C. Field calibration"])
    problems += [f"runtime_limits.{x}" for x in rl.problems()]
    problems += [f"orientation_evidence.{x}" for x in ok.problems()]
    problems += [f"scfield_calibration.{x}" for x in sc.problems()]
    if problems:
        return None, problems
    evidence = [str(p.proposal_path or SCFIELD_PROPOSAL)]
    if S9_DOC.is_file():
        evidence.append(str(S9_DOC))
    if p.measurement_file and p.evidence_basis == "test_run":
        evidence.append(p.measurement_file)
    if p.evidence_basis == "existing_recordings" and p.reuse is not None:
        evidence += [s.path for s in p.reuse.current + p.reuse.legacy]
    if TRACKING_LIMITS_DOC.is_file():
        evidence.append(str(TRACKING_LIMITS_DOC))
    _params, _probs, data = load_scfield_proposal(p.proposal_path)
    if data.get("recording"):
        evidence.append(str(PROJECT / data["recording"]))
    record = build_v2_record(runtime_limits=rl, orientation_evidence=ok, scfield_calibration=sc,
                             evidence=evidence, approved_at=time.strftime("%Y-%m-%d %H:%M:%S"), notes=notes,
                             proposal_sources={"s2": "GSB-S9-APPROVAL-DECISIONS.md section 1",
                                               "s4": "S9 section 2 + S.C. Field kickoff evidence",
                                               "calibration": "live_artifacts/scfield_calibration_proposal.json",
                                               "tracking_limits": str(TRACKING_LIMITS_DOC.name),
                                               "decisions": {i.name: i.decision for i in p.items},
                                               "evidence_basis": p.evidence_basis,
                                               "measurement": p.measurement_summary(),
                                               "provenance": None if p.reuse is None else p.reuse.provenance()})
    return record, []
