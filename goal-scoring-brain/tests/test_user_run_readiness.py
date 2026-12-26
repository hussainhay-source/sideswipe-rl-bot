"""User-run readiness: approved values (all or nothing), the launcher's plain
START refusal, the TEST RUN (no keys), the Bot row and per-run records.

Every value written here is a TEST value (from the existing suites); nothing
here approves anything for the real game.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from live import approved_values as av  # noqa: E402
from live.orientation import FieldOrientation, OrientationEvidenceLimits  # noqa: E402
from live.policy_runner import LiveMatchConfig  # noqa: E402
from test_calibration_state import LIMITS as CAL_LIMITS  # noqa: E402
from test_calibration_state import CalRig  # noqa: E402
from test_orientation import RIGHT, S2_TEST_LIMITS, checkpoint  # noqa: E402,F401


def write_approved_values(path: Path, folder: Path, **override) -> Path:
    """A complete approvals file with TEST values and a real evidence file."""
    evidence = folder / "observe_test.jsonl"
    evidence.write_text('{"type":"meta"}\n', encoding="utf-8")
    data = {
        "schema": av.SCHEMA,
        "approved_by_operator": True,
        "approved_at": "2026-12-05 18:00 (TEST)",
        "evidence": [str(evidence)],
        "runtime_limits": S2_TEST_LIMITS.to_dict(),
        "orientation_evidence": {"kickoff_frames": 3, "kickoff_window_s": 5.0},
        "calibration_limits": CAL_LIMITS.to_dict(),
    }
    data.update(override)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


#: TEST values for the S.C. Field calibration schema (not the real proposal)
SCFIELD_TEST_PARAMS = dict(
    viewport_w=974, viewport_h=548, beta_per_px=0.02, origin_K_diam=10.0, goal_left_x_diam=-7.5,
    goal_right_x_diam=7.5, goal_bottom_z_diam=2.7, goal_h_over_d=3.7, ref1_width_A=9.9, sigma_zoom_ball=0.01,
    sigma_zoom_goal=0.035, sigma_zoom_ref1=0.015, max_proxy_disagreement=0.1, max_zoom_jump=0.1,
    max_zoom_age_s=0.5, max_route_disagreement_diam=0.6, vertical_hold_s=0.5, K_anchor_u_r1_px=None,
    sigma_beta=None, sigma_K_diam=None)


def write_scfield_approved_values(path: Path, folder: Path, **override) -> Path:
    """A complete v2 (S.C. Field) approvals file with TEST values."""
    evidence = folder / "observe_test.jsonl"
    evidence.write_text('{"type":"meta"}\n', encoding="utf-8")
    data = {
        "schema": av.SCHEMA_V2, "approved_by_operator": True, "approved_at": "2026-12-06 12:00 (TEST)",
        "field": "scfield", "evidence": [str(evidence)], "runtime_limits": S2_TEST_LIMITS.to_dict(),
        "orientation_evidence": {"kickoff_frames": 3, "kickoff_window_s": 5.0},
        "scfield_calibration": dict(SCFIELD_TEST_PARAMS),
    }
    data.update(override)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# approved values: all or nothing
# ---------------------------------------------------------------------------
def test_no_file_means_nothing_is_approved_and_says_what_to_do(tmp_path):
    a = av.load_approved_values(tmp_path / "missing.json")
    assert not a.ok and not a.exists and a.problems == ["approved_values_file_missing"]
    assert (a.runtime_limits, a.orientation_evidence, a.calibration_limits) == (None, None, None)
    assert "observe-only" in a.explain()
    cfg = av.apply_to(LiveMatchConfig(), a)
    assert (cfg.runtime_limits, cfg.orientation_evidence, cfg.calibration_limits) == (None, None, None)


def test_the_real_approvals_file_is_absent_or_a_valid_operator_approval():
    # the file exists only after the operator approved in the launcher (2026-12-06 19:04)
    if av.APPROVED_VALUES_PATH.exists():
        a = av.load_approved_values()
        assert a.ok and a.approved_field == "scfield", a.problems


def test_a_complete_valid_file_is_used(tmp_path):
    a = av.load_approved_values(write_approved_values(tmp_path / "a.json", tmp_path))
    assert a.ok, a.problems
    cfg = av.apply_to(LiveMatchConfig(), a)
    assert cfg.runtime_limits == S2_TEST_LIMITS
    assert cfg.orientation_evidence == OrientationEvidenceLimits(3, 5.0)
    assert cfg.calibration_limits == CAL_LIMITS


def test_ref_timeout_may_be_left_to_the_existing_setting(tmp_path):
    cal = CAL_LIMITS.to_dict()
    del cal["ref_timeout_s"]
    a = av.load_approved_values(write_approved_values(tmp_path / "a.json", tmp_path, calibration_limits=cal))
    assert a.ok and a.calibration_limits.ref_timeout_s is None


@pytest.mark.parametrize("override, problem", [
    ({"approved_by_operator": False}, "approved_by_operator_must_be_true"),
    ({"approved_by_operator": "yes"}, "approved_by_operator_must_be_true"),
    ({"approved_at": ""}, "approved_at_missing"),
    ({"evidence": []}, "evidence_must_list_the_measurement_files"),
    ({"evidence": ["live_artifacts/observations/never_recorded.jsonl"]}, "evidence_file_not_found"),
    ({"schema": "something_else"}, "schema_must_be"),
    ({"extra": 1}, "unknown_keys:extra"),
    ({"orientation_evidence": None}, "orientation_evidence:missing_or_not_an_object"),
    ({"orientation_evidence": {"kickoff_frames": 3}}, "orientation_evidence.kickoff_window_s:not_approved"),
    ({"orientation_evidence": {"kickoff_frames": 3, "kickoff_window_s": 5.0, "kickof_frames": 2}},
     "orientation_evidence:unknown_keys"),
    ({"runtime_limits": dict(S2_TEST_LIMITS.to_dict(), loop_stage_limit_s=None)},
     "runtime_limits.loop_stage_limit_s:not_approved"),
    ({"runtime_limits": dict(S2_TEST_LIMITS.to_dict(), watchdog_heartbeat_limit_s=0.001)},
     "runtime_limits.watchdog_heartbeat_limit_s:must_exceed_watchdog_tick_s"),
    ({"calibration_limits": dict(CAL_LIMITS.to_dict(), max_scale_spread_frac=-1)},
     "calibration_limits.max_scale_spread_frac:must_be_positive"),
])
def test_any_problem_means_nothing_is_used(tmp_path, override, problem):
    a = av.load_approved_values(write_approved_values(tmp_path / "a.json", tmp_path, **override))
    assert not a.ok and any(p.startswith(problem) for p in a.problems), a.problems
    assert (a.runtime_limits, a.orientation_evidence, a.calibration_limits) == (None, None, None)
    assert "refused" in a.explain()


def test_an_unreadable_file_is_refused(tmp_path):
    bad = tmp_path / "a.json"
    bad.write_text("{not json", encoding="utf-8")
    a = av.load_approved_values(bad)
    assert not a.ok and a.exists and a.problems[0].startswith("unreadable")


# ---------------------------------------------------------------------------
# launcher: START, TEST RUN, Bot row, records
# ---------------------------------------------------------------------------
from test_s9_key_order_and_launcher import GOOD_CONFIG, _app, _pump, launcher_env  # noqa: E402,F401


class _RecordingRunner:
    instances: list = []
    gate = threading.Event()

    def __init__(self, *a, **k):
        self.kwargs = k
        _RecordingRunner.instances.append(self)
        self.metrics = SimpleNamespace(aborted=False, abort_reason="", frames=3, control_applies=0,
                                       to_dict=lambda: {"frames": 3, "aborted": False})

    def run(self):
        assert _RecordingRunner.gate.wait(5)

    def status_snapshot(self):
        return {"stage": "loop", "frames": 3, "decisions": 3, "control_applies": 0, "aborted": False,
                "abort_reason": "", "loop_fps": 20.0, "last_gate": (True, "ok"), "detector_ready": True,
                "live_input": bool(self.kwargs.get("live_input")), "intended_keys": ("W", "SHIFT"),
                "last_release_reason": "orientation_not_confirmed", "kickoff_marked": False,
                "awaiting_kickoff_mark": True, "orientation": None, "calibration": None,
                "legacy_calibration_valid": None, "model_contract": None, "time_features": None}


@pytest.fixture
def recording(launcher_env, monkeypatch):
    monkeypatch.setattr(launcher_env.L, "LiveMatchRunner", _RecordingRunner)
    _RecordingRunner.instances = []
    _RecordingRunner.gate.clear()
    launcher_env.cfg.write_text(json.dumps(GOOD_CONFIG, indent=2), encoding="utf-8")
    yield launcher_env
    _RecordingRunner.gate.set()


def test_start_without_approvals_starts_nothing_and_explains(recording):
    env = recording
    app = _app(env)
    try:
        _pump(app, 0.3)
        assert "READY" not in app.status_var.get().upper()
        assert "No approved values" in app.next_step_var.get()
        app.orientation_confirm_var.set(True)
        app._start_bot()
        assert not app.is_running and app.runner_thread is None and _RecordingRunner.instances == []
        title, text = env.boxes[-1][1], env.boxes[-1][2]
        assert title == "Live control not possible yet" and "CALIBRATION & APPROVALS" in text and "TEST RUN" in text
        assert app.orientation_confirm_var.get() is True       # not consumed by a refused start
    finally:
        app.destroy()


def test_start_without_the_per_run_confirmation_is_refused_even_with_approvals(recording):
    env = recording
    write_approved_values(env.approved, env.tmp)
    app = _app(env)
    try:
        _pump(app, 0.2)
        app._start_bot()
        assert not app.is_running and _RecordingRunner.instances == []
        assert "Tick the confirmation box" in env.boxes[-1][2]
    finally:
        app.destroy()


def test_test_run_never_enables_live_input_and_writes_a_numeric_record(recording):
    env = recording
    app = _app(env)
    try:
        _pump(app, 0.2)
        app._start_test_run()
        assert app.is_running
        assert _pump(app, 2.0, until=lambda: bool(_RecordingRunner.instances))
        assert _RecordingRunner.instances[0].kwargs["live_input"] is False
        assert str(app.start_btn.cget("state")) == "disabled" and str(app.test_btn.cget("state")) == "disabled"
        assert _pump(app, 1.0, until=lambda: "Bot wants: W + SHIFT" in app.bot_var.get())
        assert "NO (test run" in app.bot_var.get() and "TEST RUN" in app.next_step_var.get()
        _RecordingRunner.gate.set()
        assert _pump(app, 3.0, until=lambda: not app.is_running)
        _pump(app, 0.3)
        records = list((env.tmp / "reports" / "launcher_runs").glob("run_*_test*.json"))
        assert len(records) == 1
        rec = json.loads(records[0].read_text(encoding="utf-8"))
        assert rec["live_input"] is False and rec["media_saved"] is False and rec["metrics"]["frames"] == 3
        assert sorted(p.name for p in (env.tmp / "reports").rglob("*") if p.is_file()) == [records[0].name]
    finally:
        _RecordingRunner.gate.set()
        app.destroy()


def test_with_approvals_and_confirmation_start_is_live_with_the_approved_values(recording):
    env = recording
    write_scfield_approved_values(env.approved, env.tmp)
    app = _app(env)
    try:
        _pump(app, 0.3)
        cfg = app._live_match_config()
        assert cfg.runtime_limits == S2_TEST_LIMITS and cfg.field == "scfield" and cfg.values_approved
        assert cfg.scfield_calibration.to_dict() == SCFIELD_TEST_PARAMS
        live = app.status_labels["live_control"].cget("text")
        assert "not approved" not in live and "S2" not in live
        app.orientation_confirm_var.set(True)
        app.accept_field_var.set(True)  # the checkpoint was not trained on S.C. Field
        app._start_bot()
        assert _pump(app, 2.0, until=lambda: bool(_RecordingRunner.instances))
        runner = _RecordingRunner.instances[0]
        assert runner.kwargs["live_input"] is True
        assert runner.kwargs["config"].orientation_evidence == OrientationEvidenceLimits(3, 5.0)
        assert _pump(app, 1.0, until=lambda: "held back: orientation_not_confirmed" in app.bot_var.get())
    finally:
        _RecordingRunner.gate.set()
        app.destroy()


def test_a_refused_approvals_file_blocks_live_and_names_the_problem(recording):
    env = recording
    write_approved_values(env.approved, env.tmp, approved_by_operator=False)
    app = _app(env)
    try:
        _pump(app, 0.3)
        assert app._live_match_config().runtime_limits is None
        assert "approved_by_operator_must_be_true" in app.next_step_var.get()
    finally:
        app.destroy()


def test_bot_text():
    from live.launcher import GSBLauncher

    t = GSBLauncher._bot_text
    assert t(None) == "Bot: not running"
    assert "sending keys: YES" in t({"live_input": True, "intended_keys": ("A",), "control_applies": 4,
                                     "last_release_reason": None})
    assert "Bot wants: nothing" in t({"live_input": True, "intended_keys": (), "control_applies": 0})


# ---------------------------------------------------------------------------
# runner: a TEST RUN with every gate active sends nothing
# ---------------------------------------------------------------------------
def test_a_test_run_reports_intended_keys_and_sends_nothing(tmp_path, checkpoint, monkeypatch):
    holder = {}
    r = CalRig(tmp_path, checkpoint, orientation=FieldOrientation(RIGHT, "blue", True), duration_s=0.6,
               max_frames=0, kickoff_mark=False, kickoff_pressed=lambda: holder["rig"].n >= 5, live_input=False)
    holder["rig"] = r
    r.runner.config.calibration_limits = CAL_LIMITS
    r.runner.config.orientation_evidence = OrientationEvidenceLimits(kickoff_frames=3, kickoff_window_s=5.0)
    metrics = r.runner.run()
    snap = r.runner.status_snapshot()
    assert snap["live_input"] is False and snap["kickoff_marked"] is True
    assert snap["intended_keys"] is not None and len(snap["intended_keys"]) > 0
    assert metrics.control_applies > 0                       # the gates passed ...
    assert r.backend.send_calls == 0 and r.backend.events == []   # ... and still nothing was sent
    assert snap["orientation"]["state"] == "CONFIRMED"
    assert metrics.f10_stop is False


# ---------------------------------------------------------------------------
# await-foreground: the run waits for the operator to click BlueStacks
# (the launcher / console has the focus when START is clicked)
# ---------------------------------------------------------------------------
from test_safe_controller import BS, OTHER  # noqa: E402


def _await_rig(tmp_path, checkpoint, **kw):
    r = CalRig(tmp_path, checkpoint, orientation=FieldOrientation(RIGHT, "blue", True), duration_s=0.4,
               max_frames=0, **kw)
    r.runner.config.await_foreground = True
    r.backend.fg = OTHER
    return r


def test_the_run_waits_for_bluestacks_and_sends_nothing_while_waiting(tmp_path, checkpoint):
    r = _await_rig(tmp_path, checkpoint)
    seen = {}

    def operator_clicks_bluestacks():
        assert wait_for(lambda: r.runner.session.stage == "setup:await_foreground")
        seen["stage"] = r.runner.status_snapshot()["stage"]
        seen["sends_while_waiting"] = r.backend.send_calls
        seen["controller"] = r.runner.controller if hasattr(r.runner, "controller") else None
        r.backend.fg = BS

    t = threading.Thread(target=operator_clicks_bluestacks)
    t.start()
    metrics = r.runner.run()
    t.join(5)
    assert seen == {"stage": "setup:await_foreground", "sends_while_waiting": 0, "controller": None}
    assert metrics.abort_reason != "bluestacks_not_foreground" and metrics.frames > 0


def test_stop_ends_the_wait_without_input(tmp_path, checkpoint):
    r = _await_rig(tmp_path, checkpoint)
    stop = threading.Event()

    def operator_stops():
        assert wait_for(lambda: r.runner.session.stage == "setup:await_foreground")
        stop.set()

    t = threading.Thread(target=operator_stops)
    t.start()
    metrics = r.runner.run(stop_event=stop)
    t.join(5)
    assert metrics.aborted and metrics.abort_reason == "stop_requested"
    assert r.backend.send_calls == 0 and r.backend.fg == OTHER      # never forced to the front


def test_f10_ends_the_wait_without_input(tmp_path, checkpoint):
    r = _await_rig(tmp_path, checkpoint)
    pressed = {"f10": False}
    r.runner.factories.f10_pressed = lambda: pressed["f10"]
    threading.Timer(0.3, lambda: pressed.update(f10=True)).start()
    metrics = r.runner.run()
    assert metrics.aborted and metrics.f10_stop and metrics.abort_reason == "f10_stop_while_waiting_for_bluestacks"
    assert r.backend.send_calls == 0 and r.backend.fg == OTHER


def test_without_await_the_old_immediate_refusal_stays(tmp_path, checkpoint):
    r = _await_rig(tmp_path, checkpoint)
    r.runner.config.await_foreground = False
    metrics = r.runner.run()
    assert metrics.abort_reason == "bluestacks_not_foreground" and r.backend.send_calls == 0


def test_the_launcher_and_cli_wait_for_bluestacks():
    from live.launcher import GSBLauncher

    cfg = GSBLauncher._live_match_config(SimpleNamespace(approved=av.ApprovedValues(path="x")))
    assert cfg.await_foreground is True
    cli = (ROOT / "live" / "run_live_match.py").read_text(encoding="utf-8")
    assert "await_foreground=True" in cli


def wait_for(cond, timeout=5.0):
    import time

    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return cond()


# ---------------------------------------------------------------------------
# calibration evidence: a TEST RUN records the strict calibration's inputs
# (numbers only); a run that can send keys never does
# ---------------------------------------------------------------------------
def test_a_test_run_records_calibration_inputs_and_they_replay(tmp_path, checkpoint):
    r = CalRig(tmp_path, checkpoint, orientation=FieldOrientation(RIGHT, "blue", True), duration_s=0.5,
               max_frames=0, live_input=False)
    metrics = r.runner.run()
    block = metrics.extra["calibration_inputs"]
    assert block["schema"] == "gsb.calibration_inputs.v3" and not block["truncated"]   # v3 keeps the v1/v2 columns first
    rows = block["rows"]
    assert len(rows) > 5 and all(len(row) == len(block["columns"]) for row in rows)
    assert all(len(row) == 17 for row in rows)
    i, ts, vw, vh, r1, r2, n_ref, car, _ball = rows[0][:9]
    assert (vw, vh) == (923, 519) and r1 and r2 and n_ref == 2 and car and ts is not None
    assert r.backend.send_calls == 0
    # the record round-trips through the replay tool and the real strict calibration
    sys.path.insert(0, str(ROOT / "evaluation"))
    import calibration_evidence_recovery as cer

    record = tmp_path / "run_test.json"
    record.write_text(json.dumps({"metrics": metrics.to_dict()}), encoding="utf-8")
    frames, meta = cer.load_run_inputs(record)
    assert meta["recorded"] and len(frames) == len(rows)
    stats = cer.pair_stats(frames)
    assert stats["genuine_pairs"] == len(frames)
    rows3 = [x for x in cer.replay(frames) if (x["K"], x["T_s"], x["spread"]) == (3, 1.0, 0.05)]
    assert rows3[0]["verified_frames"] > 0          # TEST grid values only


def test_a_live_capable_run_records_no_calibration_inputs(tmp_path, checkpoint):
    r = CalRig(tmp_path, checkpoint, orientation=FieldOrientation(RIGHT, "blue", True), duration_s=0.3,
               max_frames=2)
    metrics = r.runner.run()
    assert "calibration_inputs" not in metrics.extra
