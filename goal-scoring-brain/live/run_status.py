"""GSB S7 - the structured status shown in the launcher panel (I-23, I-25).

The old panel read keys the calibration summary does not have, called an
undefined helper (so it stopped updating), and showed training-only fields
(reward, entropy, explained variance, goal rate) that never exist in a live
run (I-23).  It also could not tell which model was running (I-25).

Every panel field here comes from a real source and carries one kind:

VERIFIED     confirmed by a check or measured by the running session
CONFIGURED   set in the configuration, not (yet) confirmed at runtime
UNAVAILABLE  no source for it right now (e.g. no run in progress)
BLOCKED      a blocker: missing approval, failed check, or refused state

The "Live control" field is never VERIFIED: while any S2 / S4 / S5 approval
is missing it is BLOCKED and lists the blockers; with every approval present
it is only CONFIGURED, because control is still decided frame by frame by
the runtime gates.  Pure functions, no Tk, no file writes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


class Kind:
    VERIFIED = "VERIFIED"
    CONFIGURED = "CONFIGURED"
    UNAVAILABLE = "UNAVAILABLE"
    BLOCKED = "BLOCKED"


COLOURS = {Kind.VERIFIED: "green", Kind.CONFIGURED: "blue", Kind.UNAVAILABLE: "gray", Kind.BLOCKED: "red"}

#: (key, label) in display order
PANEL_FIELDS: tuple[tuple[str, str], ...] = (
    ("live_control", "Live control"),
    ("field", "Field"),
    ("model", "Model"),
    ("model_io", "Inputs / actions"),
    ("time_features", "Time features"),
    ("orientation", "Orientation"),
    ("calibration", "Calibration"),
    ("tracking", "Tracking / FPS"),
    ("policy", "Policy"),
    ("safety_gate", "Safety gate"),
    ("run", "Run"),
)


@dataclass(frozen=True)
class Field:
    kind: str
    text: str

    def label(self) -> str:
        return f"[{self.kind}] {self.text}"

    @property
    def colour(self) -> str:
        return COLOURS[self.kind]


# ---------------------------------------------------------------------------
def static_model_info(checkpoint: str | Path, expected_sha256: Optional[str]) -> dict[str, Any]:
    """Computed once (hashes the checkpoint, reads training_config.json)."""
    from live.model_contract import resolve_observation_horizon, sha256_file, training_config_for

    path = Path(checkpoint)
    info: dict[str, Any] = {"checkpoint": str(path), "expected_sha256": expected_sha256}
    if not path.is_file():
        info.update(sha256=None, hash_ok=False, problem="checkpoint not found")
        return info
    digest = sha256_file(path)
    info.update(sha256=digest, hash_ok=expected_sha256 is not None and digest == expected_sha256)
    config, config_path = training_config_for(path)
    info["training_config"] = None if config_path is None else str(config_path)
    if config is not None:
        info["training_obs_dim"] = config.get("obs_dim")
        info["training_action_nvec"] = config.get("action_nvec")
    horizon, source, problems = resolve_observation_horizon(path)
    info.update(horizon_s=horizon, horizon_source=source, horizon_problems=problems)
    return info


def live_control_blockers(live_config: Any, *, orientation_problems: list[str],
                          orientation_confirmed: bool) -> list[str]:
    """Every reason live control cannot start with this configuration."""
    blockers: list[str] = []
    limits = getattr(live_config, "runtime_limits", None)
    if limits is None:
        blockers.append("S2 runtime limits not approved")
    elif limits.problems():
        blockers.append("S2 runtime limits invalid")
    evidence = getattr(live_config, "orientation_evidence", None)
    if evidence is None or evidence.problems():
        blockers.append("S4 kickoff evidence (kickoff_frames, kickoff_window_s) not approved")
    field = getattr(live_config, "field", "basic_legacy")
    if field == "scfield":
        params = getattr(live_config, "scfield_calibration", None)
        if params is None or params.problems():
            blockers.append("S.C. Field calibration not approved")
        elif not getattr(live_config, "values_approved", False):
            blockers.append("values are not from the operator's approval file")
    else:
        calibration = getattr(live_config, "calibration_limits", None)
        if calibration is None:
            blockers.append("S5 calibration limits (K, T, spread) not approved")
        else:
            problems = [p for p in calibration.problems() if not p.startswith("ref_timeout_s")]
            if problems:
                blockers.append("S5 calibration limits invalid")
        blockers.append("field not verified for live control (select S.C. Field)")
    if orientation_problems:
        blockers.append("orientation configuration invalid")
    if not orientation_confirmed:
        blockers.append("per-run orientation confirmation not given")
    return blockers


#: plain-language reasons of the S.C. Field calibration's per-frame verdicts
CALIBRATION_REASON_TEXT = {
    "vertical_reference_unavailable": "no goal box in view, so the height reference is missing",
    "single_proxy_without_recent_ball": "ball not usable for the scale and only one other size reference",
    "no_zoom_source": "no ball, goal or ref1 to measure the scale",
    "proxy_zoom_jumps": "scale references jumped (rejected)",
    "zoom_proxies_disagree": "scale references disagree (rejected)",
    "no_horizontal_reference": "no ref1 or goal in view",
    "ball_routes_disagree": "ball position cross-check failed (rejected)",
    "car_routes_disagree": "car position cross-check failed (rejected)",
    "viewport_aspect_differs_from_calibration": "the BlueStacks game area has another shape than the calibration (974x548)",
    "frame_timestamp_not_increasing": "frame timestamps not increasing (rejected)",
    "no_detection_records": "no detections for this frame",
    "no_frame_yet": "no frame yet",
}
#: verdicts that are a setup problem for the whole run, not a per-frame state
_PERSISTENT_CAL_REASONS = ("viewport_aspect_differs_from_calibration", "parameters", "update_without_begin_frame")


def _scfield_calibration_field(rc: dict) -> "Field":
    """The calibration row for the S.C. Field model: the loaded parameters and the
    per-frame verdict are reported separately (only VERIFIED is shown as valid)."""
    state, reason, params = rc.get("state"), str(rc.get("reason") or ""), rc.get("params")
    counts = rc.get("state_counts") or {}
    total = sum(counts.values())
    share = f"{counts.get('VERIFIED', 0) / total:.0%}" if total else "n/a"
    loaded = f"params {params}"
    if state == "VERIFIED":
        return Field(Kind.VERIFIED, f"VERIFIED this frame (zoom {rc.get('zoom_source')}, height "
                                    f"{rc.get('ground_source')}); {loaded}; verified in {share} of frames so far")
    why = CALIBRATION_REASON_TEXT.get(reason.split(":")[0], reason)
    text = (f"{state}: {why} - keys released this frame; {loaded}; verified in {share} of frames so far "
            f"(frame {rc.get('frame_index')})")
    params_ok = params == "APPROVED" or str(params).startswith("PROPOSED")
    persistent = any(reason.startswith(p) for p in _PERSISTENT_CAL_REASONS)
    if not params_ok or state == "NOT_APPROVED" or persistent:
        return Field(Kind.BLOCKED, text)
    return Field(Kind.CONFIGURED, text)


def _run_orientation_text(ro: dict, km: Optional[dict] = None) -> str:
    """The orientation row of a running run; ``km`` = the runner's kickoff_mark
    diagnostics (F9 presses, keys received instead of F9, listener state)."""
    from live.kickoff_input import other_key_hint

    state, reason = ro.get("state"), str(ro.get("reason") or "")
    km = km or {}
    if state == "CONFIGURED_UNVERIFIED" and reason == "orientation_awaiting_kickoff_mark":
        notes = []
        early = int(km.get("f9_presses_before_prompt") or 0)
        if early:
            notes.append(f"{early} F9 press(es) before the prompt were not counted")
        hint = other_key_hint(km.get("other_special_keys") or {})
        if hint:
            notes.append(hint)
        listener = (km.get("listener") or {}).get("listener")
        if listener and listener not in ("active", "not_used"):
            notes.append(f"keyboard listener {listener}: F9 is read from the key state only")
        if km.get("auto_kickoff_enabled"):
            notes.insert(0, "the kickoff is detected automatically at the countdown (KICKOFF button if it is not)")
        return (f"{state}: waiting for your KICKOFF click at a kickoff countdown - no KICKOFF received yet; "
                "no control until a kickoff confirms the orientation" + "".join("; " + n for n in notes))
    if state == "CONFIGURED_UNVERIFIED" and reason == "orientation_awaiting_kickoff_evidence":
        limits = ro.get("evidence_limits") or {}
        via = {"button": " (KICKOFF button)", "auto": " (detected automatically)", "keyboard_event": " (F9 key)",
               "key_state": " (F9 key)"}.get(km.get("received_via"), "")
        return (f"{state}: KICKOFF received{via}; kickoff evidence {ro.get('evidence_frames', 0)}/"
                f"{limits.get('kickoff_frames')} frames (the orientation is confirmed only by the evidence)")
    return f"{state}: {reason}"


def _short(sha: Optional[str]) -> str:
    return "none" if not sha else f"{sha[:8]}…{sha[-8:]}"


def _orientation_text(o: Any) -> str:
    return (f"own goal {o.own_goal_side}, attack {'+X' if o.attack_dir > 0 else '-X'}, "
            f"sim role {o.sim_role}, team colour {o.team_colour or 'unset'} (recorded only)")


def build_panel(*, launcher_config: Any, live_config: Any, model_info: dict[str, Any],
                orientation_confirmed: bool, snapshot: Optional[dict[str, Any]] = None,
                last_run: Optional[dict[str, Any]] = None,
                config_error: Optional[str] = None) -> dict[str, Field]:
    """The panel, from the configuration and (when a run exists) the runner's
    ``status_snapshot()``.

    S9: ``last_run`` is the final snapshot of a run that has ended; it is only
    used for the "Live control" and "Run" rows (never shown as live state).
    ``config_error`` (an unreadable / missing configuration file) blocks the
    orientation row and live control.
    """
    from live.orientation import orientation_from_config

    orientation, o_problems = orientation_from_config(launcher_config, operator_confirmed=orientation_confirmed)
    panel: dict[str, Field] = {}
    run = snapshot or {}

    # -- live control ---------------------------------------------------------
    blockers = live_control_blockers(live_config, orientation_problems=o_problems,
                                     orientation_confirmed=orientation_confirmed or bool(run))
    if config_error:
        blockers.insert(0, "configuration file problem")
    if run.get("aborted"):
        panel["live_control"] = Field(Kind.BLOCKED, f"run aborted: {run.get('abort_reason')}")
    elif last_run and last_run.get("aborted"):
        panel["live_control"] = Field(Kind.BLOCKED, f"last run aborted: {last_run.get('abort_reason')}; "
                                                    "not ready: " + "; ".join(blockers or ["-"]))
    elif blockers:
        panel["live_control"] = Field(Kind.BLOCKED, "not ready: " + "; ".join(blockers))
    else:
        panel["live_control"] = Field(Kind.CONFIGURED, "approvals present; runtime gates decide per frame")

    # -- field --------------------------------------------------------------------
    field_name = run.get("field") or getattr(live_config, "field", "basic_legacy")
    fc = run.get("field_contract")
    if field_name == "scfield":
        text = "S.C. Field (Basic layout, elevated goal 748-1796 cm; goal-midpoint origin)"
        if fc and not fc.get("trained_for_field"):
            text += f"; checkpoint trained on {fc.get('checkpoint_training_arenas')}, NOT on S.C. Field"
        panel["field"] = Field(Kind.VERIFIED if run else Kind.CONFIGURED, text)
    else:
        panel["field"] = Field(Kind.BLOCKED, "legacy ref1->ref2 span geometry (not verified; TEST RUN only)")

    # -- model ------------------------------------------------------------------
    contract = run.get("model_contract")
    if contract:
        if contract.get("problems"):
            panel["model"] = Field(Kind.BLOCKED, "contract violated: " + ", ".join(contract["problems"]))
        else:
            panel["model"] = Field(Kind.VERIFIED, f"{Path(contract['checkpoint']).name} sha256 "
                                                  f"{_short(contract.get('checkpoint_sha256'))} (contract OK)")
        panel["model_io"] = Field(Kind.VERIFIED, f"{contract['obs_dim']} inputs / actions {contract['action_dims']} "
                                                 "(loaded checkpoint)")
    else:
        name = Path(model_info.get("checkpoint", "")).name or "none"
        if model_info.get("hash_ok"):
            panel["model"] = Field(Kind.VERIFIED, f"{name} sha256 {_short(model_info.get('sha256'))} matches expected")
        else:
            panel["model"] = Field(Kind.BLOCKED, f"{name}: " + (model_info.get("problem")
                                                               or f"sha256 {_short(model_info.get('sha256'))} "
                                                                  "does not match the expected hash"))
        if model_info.get("training_obs_dim") is not None:
            panel["model_io"] = Field(Kind.CONFIGURED, f"{model_info['training_obs_dim']} inputs / actions "
                                                       f"{model_info.get('training_action_nvec')} (training_config; "
                                                       "checked when a run starts)")
        else:
            panel["model_io"] = Field(Kind.UNAVAILABLE, "no training_config.json next to the checkpoint")

    # -- time features ----------------------------------------------------------
    tf = run.get("time_features")
    if tf:
        if tf.get("horizon_s") is None:
            panel["time_features"] = Field(Kind.BLOCKED, "no trained horizon known (legacy run-duration horizon)")
        else:
            panel["time_features"] = Field(Kind.CONFIGURED, f"horizon {tf['horizon_s']:g} s = {tf['max_steps']} "
                                                            "steps (interim policy)")
    elif model_info.get("horizon_s") is not None:
        panel["time_features"] = Field(Kind.CONFIGURED, f"horizon {model_info['horizon_s']:g} s from training_config "
                                                        "(interim policy)")
    else:
        panel["time_features"] = Field(Kind.BLOCKED, "no trained horizon known")

    # -- orientation ------------------------------------------------------------
    ro = run.get("orientation")
    if ro:
        state = ro.get("state")
        text = _run_orientation_text(ro, run.get("kickoff_mark"))
        kind = {"CONFIRMED": Kind.VERIFIED, "CONFIGURED_UNVERIFIED": Kind.CONFIGURED}.get(state, Kind.BLOCKED)
        panel["orientation"] = Field(kind, text)
    elif config_error:
        panel["orientation"] = Field(Kind.BLOCKED, config_error)
    elif o_problems:
        panel["orientation"] = Field(Kind.BLOCKED, "invalid: " + ", ".join(o_problems))
    else:
        suffix = "" if orientation_confirmed else "; per-run confirmation pending"
        panel["orientation"] = Field(Kind.CONFIGURED, _orientation_text(orientation) + suffix)

    # -- calibration ------------------------------------------------------------
    rc = run.get("calibration")
    if rc and rc.get("model") == "scfield_dolly":
        panel["calibration"] = _scfield_calibration_field(rc)
    elif rc:
        state = rc.get("state")
        kind = Kind.VERIFIED if state == "VERIFIED" else Kind.BLOCKED
        panel["calibration"] = Field(kind, f"{state}: {rc.get('reason')} (frame {rc.get('frame_index')})")
    elif run:
        panel["calibration"] = Field(Kind.UNAVAILABLE, "legacy calibration in this run (no live control); valid="
                                                       f"{run.get('legacy_calibration_valid')}")
    elif getattr(live_config, "field", "basic_legacy") == "scfield":
        params = getattr(live_config, "scfield_calibration", None)
        if params is not None and not params.problems() and getattr(live_config, "values_approved", False):
            panel["calibration"] = Field(Kind.CONFIGURED, "S.C. Field calibration approved; verified per frame")
        else:
            panel["calibration"] = Field(Kind.BLOCKED, "S.C. Field calibration not approved (TEST RUN uses the "
                                                       "proposal; see Calibration & approvals)")
    elif getattr(live_config, "calibration_limits", None) is None:
        panel["calibration"] = Field(Kind.BLOCKED, "strict calibration limits not approved")
    else:
        panel["calibration"] = Field(Kind.CONFIGURED, "strict calibration configured; verified per frame at runtime")

    # -- tracking / fps ------------------------------------------------------------
    if run:
        pf = run.get("processed_fps")
        panel["tracking"] = Field(Kind.VERIFIED if run.get("processed_frames") else Kind.UNAVAILABLE,
                                  f"{run.get('processed_frames', 0)} frames processed, "
                                  f"{'n/a' if not pf else f'{pf:.1f}'} fps")
    else:
        panel["tracking"] = Field(Kind.UNAVAILABLE, "not running")

    # -- policy -----------------------------------------------------------------
    if run:
        keys = run.get("intended_keys")
        wants = "-" if keys is None else ("nothing" if not keys else " + ".join(keys))
        recovery = "recovery movement enabled" if run.get("recovery_enabled") else             "recovery movement disabled (not validated)"
        panel["policy"] = Field(Kind.VERIFIED if run.get("decisions") else Kind.UNAVAILABLE,
                                f"state {run.get('control_state') or '-'}; {run.get('decisions', 0)} decisions; "
                                f"wants: {wants}; {recovery}")
    else:
        panel["policy"] = Field(Kind.UNAVAILABLE, "not running")

    # -- safety gate -----------------------------------------------------------
    gate = run.get("last_gate")
    if gate is None:
        panel["safety_gate"] = Field(Kind.UNAVAILABLE, "not evaluated yet")
    elif gate[0]:
        panel["safety_gate"] = Field(Kind.VERIFIED, "passed on the last evaluated frame")
    else:
        panel["safety_gate"] = Field(Kind.BLOCKED, f"refused: {gate[1]}")

    # -- run --------------------------------------------------------------------
    if not run and last_run:
        reason = f", aborted: {last_run.get('abort_reason')}" if last_run.get("aborted") else ""
        panel["run"] = Field(Kind.BLOCKED if last_run.get("aborted") else Kind.UNAVAILABLE,
                             f"not running; last run: {last_run.get('frames', 0)} frames, "
                             f"{last_run.get('control_applies', 0)} controls{reason}")
    elif not run:
        panel["run"] = Field(Kind.UNAVAILABLE, "not running")
    else:
        fps = run.get("loop_fps")
        fps_text = "n/a" if not fps else f"{fps:.1f} Hz"
        ready = run.get("detector_ready")
        detector_text = "" if ready is None else ("detector ready, " if ready else "detector NOT ready (loading / "
                                                                                     "warming up), ")
        text = (f"stage {run.get('stage')}, {detector_text}{run.get('frames', 0)} frames, "
                f"{run.get('decisions', 0)} decisions, {run.get('control_applies', 0)} controls, loop {fps_text}")
        panel["run"] = Field(Kind.BLOCKED if run.get("aborted") else Kind.VERIFIED, text)
    return panel
