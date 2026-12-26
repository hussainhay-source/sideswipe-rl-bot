"""First supervised S.C. Field run: runtime calibration, approvals, runner gates.

Every value approved in these tests is a TEST value written to a temporary
file; the real project approvals file is never created here.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from live import approval_workflow as aw  # noqa: E402
from live import approved_values as av  # noqa: E402
from live.bridge import ObservationBridge  # noqa: E402
from live.orientation import FieldOrientation, OrientationEvidenceLimits  # noqa: E402
from live.policy_runner import LiveMatchConfig  # noqa: E402
from live.runtime_guard import RuntimeLimits  # noqa: E402
from live.scfield_calibration import ScFieldCalibration, ScFieldCalibrationParams, ScState  # noqa: E402
from test_orientation import RIGHT, S2_TEST_LIMITS, Rig, checkpoint  # noqa: E402,F401
from test_user_run_readiness import SCFIELD_TEST_PARAMS, write_scfield_approved_values  # noqa: E402

OTHER_RECORDINGS = ROOT / "live_artifacts" / "launcher_runs" / "run_20261205-224406_test.json"  # not shipped
REC = ROOT / "live" / "calibration_evidence" / "run_20261205-233946_test.json"
PROPOSAL = ROOT / "live" / "calibration_evidence" / "scfield_calibration_proposal.json"


@pytest.fixture(scope="module")
def rows():
    if not REC.is_file():
        pytest.skip("S.C. Field recording not present")
    return json.loads(REC.read_text(encoding="utf-8"))["metrics"]["extra"]["calibration_inputs"]["rows"]


@pytest.fixture(scope="module")
def params():
    p, problems, _data = aw.load_scfield_proposal(PROPOSAL)
    assert p is not None and problems == [], problems
    return p


def _feed(cal, row, dets=None, ts=None, index=None, viewport=None):
    cal.begin_frame(frame_index=row[0] if index is None else index, timestamp_s=row[1] if ts is None else ts,
                    viewport=(row[2], row[3]) if viewport is None else viewport)
    cal.update(detections=row[16] if dets is None else dets)


# ---------------------------------------------------------------------------
# the runtime calibration
# ---------------------------------------------------------------------------
def test_without_parameters_nothing_is_ever_valid(rows):
    for p in (None, ScFieldCalibrationParams()):
        cal = ScFieldCalibration(p, approved=True)
        assert not cal.approved
        for r in rows[:50]:
            _feed(cal, r)
            assert cal.state == ScState.NOT_APPROVED and not cal.valid and not cal.horizontal_valid_for(r[0])
        with pytest.raises(RuntimeError):
            cal.to_cm(100.0, 100.0)


def test_the_recording_replays_with_physical_results(rows, params):
    cal = ScFieldCalibration(params, approved=False)
    lows, kick = [], []
    for r in rows:
        _feed(cal, r)
        if cal.valid:
            for d in r[16]:
                if d[0] == "ball" and d[7] == "ball_track" and d[6] == "kept":
                    lows.append(cal.to_cm((d[2] + d[4]) / 2, (d[3] + d[5]) / 2)[1])
        if cal.horizontal_valid_for(r[0]):
            for d in r[16]:
                if d[0] == "ball" and d[7] == "ball_track" and d[6] == "static":
                    kick.append(cal.world_x_cm((d[2] + d[4]) / 2))
    counts = cal.state_counts
    n = len(rows)
    assert counts.get(ScState.VERIFIED, 0) / n > 0.25                    # control possible in > 25 % of frames
    assert counts.get(ScState.INVALID, 0) / n < 0.01                      # route disagreements are rare
    assert abs(np.percentile(lows, 1) - 150.0) < 15.0                     # the ball rests on the floor (radius 150)
    assert -140.0 < statistics.median(kick) < -60.0                       # kickoff ball ~98 cm toward the attacked goal


def test_the_calibration_is_valid_only_for_its_frame_and_horizontal_only_is_not_control(rows, params):
    cal = ScFieldCalibration(params, approved=True)
    seen = {ScState.VERIFIED: None, ScState.HORIZONTAL_ONLY: None}
    for r in rows:
        _feed(cal, r)
        if cal.state in seen and seen[cal.state] is None:
            seen[cal.state] = r
            if cal.state == ScState.HORIZONTAL_ONLY:
                with pytest.raises(RuntimeError):
                    cal.to_cm(400.0, 300.0)
                assert np.isfinite(cal.world_x_cm(400.0)) and not cal.valid
            else:
                assert cal.valid and cal.valid_for(r[0]) and not cal.valid_for(r[0] + 1)
                state = cal.state
                cal.update(detections=[])                                  # a second update of the same frame is ignored
                assert cal.state == state
        if all(v is not None for v in seen.values()):
            break
    assert all(v is not None for v in seen.values())


def test_a_different_aspect_ratio_is_refused_and_a_scaled_window_gives_the_same_world(rows, params):
    cal = ScFieldCalibration(params, approved=True)
    row = next(r for r in rows if (_feed(cal, r) or cal.valid))
    x_ref = cal.world_x_cm(500.0)
    other = ScFieldCalibration(params, approved=True)
    _feed(other, row, viewport=(974, 700))
    assert other.state == ScState.INVALID and "viewport" in other.assessment.reason
    scaled = ScFieldCalibration(params, approved=True)
    dets2 = [d[:2] + [v * 2 for v in d[2:6]] + d[6:] for d in row[16]]
    # the zoom gate needs a recent ball: replay the same frame doubled
    _feed(scaled, row, dets=dets2, viewport=(row[2] * 2, row[3] * 2))
    assert scaled.valid, scaled.assessment
    assert abs(scaled.world_x_cm(1000.0) - x_ref) < 1.0


def test_the_vertical_hold_follows_ref1_and_expires(rows, params):
    cal = ScFieldCalibration(params, approved=True)
    row = next(r for r in rows if (_feed(cal, r) or (cal.valid and cal._t.get("ground_source") == "goal"
                                                    and cal._t.get("u_r1") is not None
                                                    and cal._t.get("zoom_source") == "ball")))
    no_goal = [d for d in row[16] if d[0] != "goal"]
    _feed(cal, row, dets=no_goal, ts=row[1] + 0.2, index=10 ** 7)
    assert cal.valid and cal.summary()["ground_source"].startswith("ref1_hold")
    _feed(cal, row, dets=no_goal, ts=row[1] + 0.2 + params.vertical_hold_s + 0.3, index=10 ** 7 + 1)
    assert cal.state in (ScState.HORIZONTAL_ONLY, ScState.MISSING) and not cal.valid


# ---------------------------------------------------------------------------
# approvals v2
# ---------------------------------------------------------------------------
def test_a_valid_v2_file_selects_scfield(tmp_path):
    a = av.load_approved_values(write_scfield_approved_values(tmp_path / "a.json", tmp_path))
    assert a.ok, a.problems
    cfg = av.apply_to(LiveMatchConfig(), a)
    assert cfg.field == "scfield" and cfg.values_approved and cfg.scfield_calibration.to_dict() == SCFIELD_TEST_PARAMS
    assert cfg.runtime_limits == S2_TEST_LIMITS and cfg.calibration_limits is None


@pytest.mark.parametrize("override, problem", [
    ({"field": "basic"}, "field_must_be_one_of"),
    ({"approved_by_operator": False}, "approved_by_operator_must_be_true"),
    ({"scfield_calibration": dict(SCFIELD_TEST_PARAMS, beta_per_px=None)}, "scfield_calibration.beta_per_px"),
    ({"scfield_calibration": dict(SCFIELD_TEST_PARAMS, goal_left_x_diam=7.5)}, "scfield_calibration.goal_landmarks"),
    ({"scfield_calibration": dict(SCFIELD_TEST_PARAMS, typo=1)}, "scfield_calibration.unknown_keys"),
    ({"calibration_limits": {}}, "unknown_keys:calibration_limits"),
])
def test_any_v2_problem_means_nothing_is_used(tmp_path, override, problem):
    a = av.load_approved_values(write_scfield_approved_values(tmp_path / "a.json", tmp_path, **override))
    assert not a.ok and any(p.startswith(problem) for p in a.problems), a.problems
    assert (a.runtime_limits, a.scfield_calibration, a.approved_field) == (None, None, None)


def test_the_writer_validates_first_and_keeps_the_previous_file(tmp_path):
    target = tmp_path / "approved.json"
    record = json.loads(write_scfield_approved_values(tmp_path / "src.json", tmp_path).read_text(encoding="utf-8"))
    bad = dict(record, approved_by_operator=False)
    ok, problems, _ = av.write_operator_approval(bad, target)
    assert not ok and not target.exists() and problems
    ok, problems, backup = av.write_operator_approval(record, target)
    assert ok and problems == [] and backup is None and av.load_approved_values(target).ok
    ok, _p, backup = av.write_operator_approval(record, target)
    assert ok and backup is not None and Path(backup).is_file()


def test_the_real_approvals_file_is_absent_or_a_valid_operator_approval():
    # written only by the operator in the launcher (2026-12-06 19:04); tests never write it
    if av.APPROVED_VALUES_PATH.exists():
        a = av.load_approved_values()
        assert a.ok and a.approved_field == "scfield", a.problems


# ---------------------------------------------------------------------------
# the approval workflow (proposals; the operator approves)
# ---------------------------------------------------------------------------
def _fake_test_run(folder: Path, frames: int = 400) -> Path:
    rng = np.random.default_rng(0)
    proc = {"frames": frames, "truncated": False,
            "frame_age_ms": list(rng.uniform(40, 80, frames)), "frame_gap_ms": list(rng.uniform(20, 40, frames)),
            "loop_ms": list(rng.uniform(25, 40, frames)), "capture_wait_ms": [0.0] * frames,
            "vision_ms": list(rng.uniform(20, 30, frames)), "tracking_ms": [1.0] * frames,
            "observation_ms": [1.0] * frames, "ball_status": {"measured": frames}, "player_status": {},
            "ball_predicted_age_frames": [1, 2], "player_predicted_age_frames": []}
    path = folder / "launcher_runs" / "run_20990101-000000_test.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"live_input": False, "metrics": {"extra": {"processed_timing": proc}},
                                "final_status": {}}), encoding="utf-8")
    return path


def test_the_s2_candidates_are_the_documented_s9_values():
    if not aw.S9_DOC.is_file():
        pytest.skip("S9 decision document not present")
    doc = aw.S9_DOC.read_text(encoding="utf-8")
    for name, (value, _basis) in aw.RUNTIME_LIMIT_CANDIDATES.items():
        line = next(l for l in doc.splitlines() if l.startswith(f"| `{name}`"))
        if value is None:
            assert "none" in line
        else:
            shown = str(value) if isinstance(value, (bool, int)) else f"{value:g}"
            assert shown in line, (name, line)
    assert RuntimeLimits(**{k: v for k, (v, _b) in aw.RUNTIME_LIMIT_CANDIDATES.items()}).problems() == []


def test_without_a_measurement_nothing_can_be_approved(tmp_path):
    p = aw.build_proposals(runs_dir=tmp_path / "none")
    assert not p.measured and any("TEST RUN" in x for x in p.problems)
    record, problems = aw.approval_record(p, {})
    assert record is None and problems


def test_with_a_measurement_the_record_is_a_valid_v2_approval(tmp_path, monkeypatch):
    run = _fake_test_run(tmp_path)
    p = aw.build_proposals(runs_dir=run.parent)
    assert p.measured and p.measurement_file == str(run)
    groups = {i.group for i in p.items}
    assert groups == {"S2 runtime limits", "S4 kickoff evidence", "S.C. Field calibration"}
    record, problems = aw.approval_record(p, {("S4 kickoff evidence", "kickoff_frames"): "8"})
    assert problems == [] and record["schema"] == av.SCHEMA_V2 and record["field"] == "scfield"
    assert record["orientation_evidence"]["kickoff_frames"] == 8           # the operator's edit is used
    target = tmp_path / "approved.json"
    ok, problems, _ = av.write_operator_approval(record, target)
    assert ok, problems
    assert av.load_approved_values(target).scfield_calibration == aw.proposed_values_for_test_run(p)[2]
    bad, problems = aw.approval_record(p, {("S2 runtime limits", "max_frame_gap_s"): "abc"})
    assert bad is None and problems


def test_a_measurement_that_contradicts_a_limit_is_flagged(tmp_path):
    run = _fake_test_run(tmp_path)
    data = json.loads(run.read_text(encoding="utf-8"))
    data["metrics"]["extra"]["processed_timing"]["frame_age_ms"] = [300.0] * 400
    run.write_text(json.dumps(data), encoding="utf-8")
    p = aw.build_proposals(runs_dir=run.parent)
    item = next(i for i in p.items if i.name == "max_decision_frame_age_s")
    assert "exceeds" in item.warning


# ---------------------------------------------------------------------------
# the runner: field, approvals, acknowledgement
# ---------------------------------------------------------------------------
def _scfield_rig(tmp_path, checkpoint, **kw):
    r = Rig(tmp_path, checkpoint, orientation=FieldOrientation(RIGHT, "orange", True), limits=S2_TEST_LIMITS, **kw)
    r.runner.config.field = "scfield"
    r.runner._field = "scfield"
    r.runner.observation_bridge = ObservationBridge("orange", field="scfield")
    return r


def test_real_input_needs_approved_values(tmp_path, checkpoint):
    r = _scfield_rig(tmp_path, checkpoint, backend_none=True)
    r.runner.config.scfield_calibration = ScFieldCalibrationParams(**SCFIELD_TEST_PARAMS)
    m = r.runner.run()
    assert m.aborted and m.abort_reason == "values_not_approved" and r.opened == []


def test_real_input_needs_the_untrained_field_acknowledgement(tmp_path, checkpoint):
    r = _scfield_rig(tmp_path, checkpoint, backend_none=True)
    r.runner.config.scfield_calibration = ScFieldCalibrationParams(**SCFIELD_TEST_PARAMS)
    r.runner.config.values_approved = True
    m = r.runner.run()
    assert m.abort_reason == "checkpoint_not_trained_for_field_not_acknowledged" and r.opened == []
    assert m.extra["field_contract"]["trained_for_field"] is False


def test_real_input_with_a_proposal_only_is_refused(tmp_path, checkpoint):
    r = _scfield_rig(tmp_path, checkpoint, backend_none=True)
    r.runner.config.values_approved = True
    r.runner.config.accept_untrained_field = True
    r.runner.config.scfield_calibration_proposal = ScFieldCalibrationParams(**SCFIELD_TEST_PARAMS)
    m = r.runner.run()
    assert m.abort_reason == "scfield_calibration_not_approved" and r.opened == []


def test_real_input_on_the_legacy_field_is_refused(tmp_path):
    from test_calibration_state import LIMITS
    from test_model_contract import _run_dir

    r = Rig(tmp_path, _run_dir(tmp_path), orientation=FieldOrientation(RIGHT, "orange", True),
            limits=S2_TEST_LIMITS, backend_none=True)
    r.runner.config.calibration_limits = LIMITS
    r.runner.factories.clock = None
    m = r.runner.run()
    assert m.abort_reason == "field_not_verified_for_live_control" and r.opened == []


def test_a_test_run_rehearses_the_proposal_and_records_stage_timings(tmp_path, checkpoint):
    r = _scfield_rig(tmp_path, checkpoint, live_input=False, duration_s=0.4, max_frames=0)
    r.runner.config.scfield_calibration_proposal = ScFieldCalibrationParams(**SCFIELD_TEST_PARAMS)
    m = r.runner.run()
    cal = r.runner.status_snapshot()["calibration"]
    assert cal["model"] == "scfield_dolly" and cal["params"] == "PROPOSED (not approved)"
    proc = m.extra["processed_timing"]
    assert proc["frames"] > 0 and len(proc["loop_ms"]) == proc["frames"]
    assert r.backend.send_calls == 0                                            # TEST RUN: no key, ever
    snap = r.runner.status_snapshot()
    assert snap["field"] == "scfield" and snap["processed_frames"] == proc["frames"]


# ---------------------------------------------------------------------------
# the launcher: approvals dialog and the acknowledgement
# ---------------------------------------------------------------------------
from test_s9_key_order_and_launcher import GOOD_CONFIG, _app, _pump, launcher_env  # noqa: E402,F401
from tkinter import ttk  # noqa: E402


def _toplevels(app):
    import tkinter as tk

    return [w for w in app.winfo_children() if isinstance(w, tk.Toplevel)]


def _all_widgets(widget):
    out = []
    for child in widget.winfo_children():
        out.append(child)
        out += _all_widgets(child)
    return out


def _buttons(widget):
    from tkinter import ttk

    out = []
    for child in widget.winfo_children():
        if isinstance(child, ttk.Button):
            out.append(child)
        out += _buttons(child)
    return out


def test_the_approvals_dialog_needs_a_measurement_and_writes_only_after_confirmation(launcher_env, monkeypatch,
                                                                                   tmp_path):
    env = launcher_env
    real_before = _real_approvals_state()
    env.cfg.write_text(json.dumps(GOOD_CONFIG, indent=2), encoding="utf-8")
    monkeypatch.setattr(aw, "RUNS_DIR", tmp_path / "no_runs")
    app = _app(env)
    try:
        _pump(app, 0.2)
        app._open_approvals()
        win = _toplevels(app)[-1]
        approve = next(b for b in _buttons(win) if b.cget("text") == "APPROVE THESE VALUES")
        assert str(approve.cget("state")) == "disabled"                  # no TEST RUN measurement yet
        win.destroy()
        monkeypatch.setattr(aw, "RUNS_DIR", _fake_test_run(tmp_path / "m").parent)
        answers = []
        monkeypatch.setattr(env.L.messagebox, "askyesno", lambda *a, **k: answers.append(a) or False)
        app._open_approvals()
        win = _toplevels(app)[-1]
        approve = next(b for b in _buttons(win) if b.cget("text") == "APPROVE THESE VALUES")
        assert str(approve.cget("state")) != "disabled"
        approve.invoke()                                                  # not reviewed: refused, nothing written
        assert not answers and not env.approved.exists() and "reviewed every value" in env.boxes[-1][2]
        review = next(w for w in _all_widgets(win) if isinstance(w, ttk.Checkbutton)
                      and str(w.cget("text")).startswith("I reviewed every value"))
        review.invoke()
        approve.invoke()                                                  # the operator says NO
        assert answers and not env.approved.exists()
        monkeypatch.setattr(env.L.messagebox, "askyesno", lambda *a, **k: True)
        approve.invoke()                                                  # the operator says YES
        assert env.approved.exists() and av.load_approved_values(env.approved).ok
        assert _real_approvals_state() == real_before                     # never the real project file
        assert app.approved.ok and app.approved.approved_field == "scfield"
    finally:
        app.destroy()


def test_start_needs_the_untrained_field_acknowledgement(launcher_env):
    # a checkpoint trained on Basic/LongField (the previous Cycle 4 model): the
    # per-run acknowledgement is required before START
    from live.launcher_config import PREVIOUS_CHECKPOINT

    env = launcher_env
    env.cfg.write_text(json.dumps(dict(GOOD_CONFIG, checkpoint_path=PREVIOUS_CHECKPOINT), indent=2), encoding="utf-8")
    write_scfield_approved_values(env.approved, env.tmp)
    app = _app(env)
    try:
        _pump(app, 0.2)
        app.orientation_confirm_var.set(True)
        app._start_bot()
        assert not app.is_running and "not trained on S.C. Field" in env.boxes[-1][2]
        assert "Tick the acknowledgement" in app.next_step_var.get()
    finally:
        app.destroy()


def test_the_deployed_scfield_model_needs_no_untrained_field_acknowledgement(launcher_env):
    env = launcher_env
    env.cfg.write_text(json.dumps(GOOD_CONFIG, indent=2), encoding="utf-8")
    app = _app(env)
    try:
        assert not app._field_untrained()                  # trained on S.C. Field (deployed_models/...)
        assert not any("not trained on S.C. Field" in b for b in app.live_blockers(True))
    finally:
        app.destroy()


def _real_approvals_state():
    """The real approvals file's content hash (None if absent): tests must never change it."""
    import hashlib

    p = av.APPROVED_VALUES_PATH
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


# ---------------------------------------------------------------------------
# evidence reuse: the verified existing recordings (provenance, compatibility)
# ---------------------------------------------------------------------------
from live import evidence_reuse as er  # noqa: E402

CURRENT_RUNS = {"run_20261205-224406_test.json", "run_20261205-225215_test.json", "run_20261205-233946_test.json"}


def _minimal_run(path: Path, *, weights="W", schema="gsb.calibration_inputs.v3", filt=True, vp=(974, 548),
                 rows=320, live=False):
    extra = {"yolo_weights": weights, "tracker_core": "T", "source": "bluestacks_printwindow",
             "detector_warmup": {"ms": 100.0},
             "calibration_inputs": {"schema": schema, "rows": [
                 [i, 10.0 + i * 0.025, vp[0], vp[1]] + [None] * 6 + ["measured" if i % 3 else "predicted",
                                                                     0 if i % 3 else 4] + [None] * 5
                 for i in range(rows)]}}
    if filt:
        extra["ball_filter"] = {}
    path.write_text(json.dumps({"live_input": live, "metrics": {"extra": extra}}), encoding="utf-8")
    return path


def _minimal_legacy(path: Path, *, weights="W", queue=True, frames=500, vp=(923, 519)):
    timing = {"vision": {"p95": 36.0, "max": 52.0}, "tracking": {"p95": 2.0, "max": 3.6},
              "observation": {"p95": 0.6, "max": 1.2}, "policy": {"p95": 0.5, "max": 1.0}}
    if queue:
        timing["capture_queue_age"] = {"p95": 48.0, "max": 56.0}
    path.write_text(json.dumps({"frames": frames, "timing_ms": timing, "extra": {
        "yolo_weights": weights, "tracker_core": "T", "source": "bluestacks_printwindow",
        "viewport": [0, 0, vp[0], vp[1]]}}), encoding="utf-8")
    return path


def test_the_real_recordings_are_classified_with_provenance():
    if not OTHER_RECORDINGS.is_file():
        pytest.skip("recordings not present")
    b = er.collect(REC)
    assert b.sufficient, b.problems
    assert {Path(s.path).name for s in b.current} == CURRENT_RUNS
    assert {Path(s.path).name for s in b.legacy} == {"live_match_metrics_test.json"}
    rejected = {Path(s.path).name: s.reason for s in b.sources if s.kind == "rejected"}
    assert "false-ball filter" in rejected["run_20261205-181845_test.json"]          # contaminated v1 record
    assert all(r for r in rejected.values())                                         # every rejection says why
    assert b.frame_gap_ms["n"] > 15000 and b.frame_gap_ms["p99"] < 150.0
    assert 80.0 < b.decision_age_bound_ms < 150.0                                     # a bound, labelled LEGACY
    assert all({"path", "kind", "reason", "context"} <= set(p) for p in b.provenance())


def test_compatibility_checks_reject_what_does_not_match(tmp_path):
    ref = {"viewport": [974, 548], "yolo_weights": "W", "tracker_core": "T", "source": "bluestacks_printwindow"}
    ok = _minimal_run(tmp_path / "ok.json")
    assert er.classify_run(ok, ref)[0].kind == "current"
    cases = {
        "weights": (_minimal_run(tmp_path / "w.json", weights="OTHER"), "different yolo_weights"),
        "v1": (_minimal_run(tmp_path / "v1.json", schema="gsb.calibration_inputs.v1"), "older pipeline"),
        "nofilter": (_minimal_run(tmp_path / "nf.json", filt=False), "older pipeline"),
        "aspect": (_minimal_run(tmp_path / "a.json", vp=(974, 700)), "another aspect"),
        "short": (_minimal_run(tmp_path / "s.json", rows=10), "processed frames"),
        "live": (_minimal_run(tmp_path / "l.json", live=True), "not a TEST RUN"),
    }
    for name, (path, reason) in cases.items():
        src, _ = er.classify_run(path, ref)
        assert src.kind == "rejected" and reason in src.reason, (name, src.reason)
    assert er.classify_legacy(_minimal_legacy(tmp_path / "g.json"), ref)[0].kind == "legacy"
    assert "queue age" in er.classify_legacy(_minimal_legacy(tmp_path / "q.json", queue=False), ref)[0].reason
    assert "aspect" in er.classify_legacy(_minimal_legacy(tmp_path / "v.json", vp=(800, 800)), ref)[0].reason


def test_legacy_alone_or_current_alone_is_not_enough(tmp_path):
    if not OTHER_RECORDINGS.is_file():
        pytest.skip("recordings not present")
    runs, legacy = tmp_path / "runs", tmp_path / "legacy"
    runs.mkdir(), legacy.mkdir()
    assert not er.collect(REC, runs_dir=runs, legacy_dir=legacy).sufficient
    ref = er.reference_from_recording(REC)
    _minimal_run(runs / "run_x_test.json", weights=ref["yolo_weights"])
    b = er.collect(REC, runs_dir=runs, legacy_dir=legacy)
    assert not b.sufficient                                         # no stage-timing bound
    b2 = er.collect(REC, runs_dir=legacy, legacy_dir=legacy)
    assert not b2.sufficient


def test_reused_evidence_gives_a_valid_v2_record_with_provenance(tmp_path):
    if not OTHER_RECORDINGS.is_file():
        pytest.skip("recordings not present")
    p = aw.build_proposals()
    assert p.measured and p.evidence_basis == "existing_recordings"
    items = {i.name: i for i in p.items}
    assert items["max_decision_frame_age_s"].measured.startswith("LEGACY BOUND")
    assert items["max_frame_gap_s"].measured.startswith("CURRENT")
    assert (items["max_predicted_frames"].proposed, items["max_time_since_measured_s"].proposed,
            items["sustained_loss_s"].proposed) == (3, 0.10, 6.0)
    for name in ("max_predicted_frames", "max_time_since_measured_s", "sustained_loss_s"):
        assert "S9 candidate" in items[name].basis                  # the replaced S9 value stays visible
    record, problems = aw.approval_record(p, {})
    assert problems == [] and record["proposal_sources"]["evidence_basis"] == "existing_recordings"
    kinds = {s["kind"] for s in record["proposal_sources"]["provenance"]}
    assert kinds == {"current", "legacy", "rejected"}
    assert {Path(e).name for e in record["evidence"]} >= CURRENT_RUNS | {"live_match_metrics_test.json"}
    target = tmp_path / "approved.json"
    real_before = _real_approvals_state()
    ok, problems, _ = av.write_operator_approval(record, target)   # a TEMPORARY file only
    assert ok, problems
    assert _real_approvals_state() == real_before


# ---------------------------------------------------------------------------
# final decisions: every value decided, labelled and explained
# ---------------------------------------------------------------------------
def test_every_value_has_a_decision_unit_evidence_and_reason():
    if not OTHER_RECORDINGS.is_file():
        pytest.skip("recordings not present")
    p = aw.build_proposals()
    assert len(p.items) == 42 and p.unresolved == []   # + the two floor-edge values + the two axis scales
    for i in p.items:
        assert i.decision in ("APPROVE", "CHANGE") and i.unit and i.evidence and i.reason and i.risk, i.name
    legacy = [i for i in p.items if "LEGACY" in i.evidence]
    assert {i.name for i in legacy} == {"max_decision_frame_age_s", "loop_stage_limit_s"}
    assert all(i.measured.startswith("LEGACY BOUND") for i in legacy)      # never shown as a measurement
    hold = next(i for i in p.items if i.name == "vertical_hold_s")
    assert hold.decision == "CHANGE" and hold.proposed == 0.25
    params, _probs, _data = aw.load_scfield_proposal()
    assert params.vertical_hold_s == 0.5                                     # the proposal file is unchanged
    record, problems = aw.approval_record(p, {})
    assert problems == [] and record["scfield_calibration"]["vertical_hold_s"] == 0.25
    assert record["proposal_sources"]["decisions"]["vertical_hold_s"] == "CHANGE"


def test_an_unresolved_value_blocks_approval(monkeypatch):
    if not OTHER_RECORDINGS.is_file():
        pytest.skip("recordings not present")
    decisions = dict(aw.DECISIONS)
    del decisions["kickoff_window_s"]
    monkeypatch.setattr(aw, "DECISIONS", decisions)
    p = aw.build_proposals()
    assert [i.name for i in p.unresolved] == ["kickoff_window_s"]
    record, problems = aw.approval_record(p, {})
    assert record is None and any("kickoff_window_s: UNRESOLVED" in x for x in problems)
