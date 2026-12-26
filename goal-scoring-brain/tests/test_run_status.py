"""S7 - the launcher status panel (I-23, I-25) and the CLI defaults (I-26).

Pure functions and fakes only: no Tk window is opened, no BlueStacks, no
game, no real input.  The configured Cycle 4 checkpoint is only READ.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import live.run_live_match as cli  # noqa: E402
from live import safe_control as sc  # noqa: E402
from live.calibration_state import CalibrationLimits  # noqa: E402
from live.launcher_config import EXPECTED_SHA256, LauncherConfig, load_config  # noqa: E402
from live.orientation import FieldOrientation, OrientationEvidenceLimits  # noqa: E402
from live.policy_runner import LiveMatchConfig  # noqa: E402
from live.run_status import PANEL_FIELDS, Kind, build_panel, live_control_blockers, static_model_info  # noqa: E402
from test_calibration_state import LIMITS as CAL_LIMITS  # noqa: E402
from test_calibration_state import CalRig  # noqa: E402
from test_model_contract import _run_dir  # noqa: E402
from test_orientation import RIGHT, S2_TEST_LIMITS  # noqa: E402

CYCLE4 = Path(load_config().checkpoint_path)
LAUNCHER_LIVE_CONFIG = LiveMatchConfig(duration_s=0, max_frames=0, warmup_frames=5,
                                       expected_checkpoint_sha256=EXPECTED_SHA256)
from test_user_run_readiness import SCFIELD_TEST_PARAMS  # noqa: E402
from live.scfield_calibration import ScFieldCalibrationParams  # noqa: E402

# S.C. Field is the only field live control runs on (the ref-span path is refused)
ALL_APPROVED = LiveMatchConfig(runtime_limits=S2_TEST_LIMITS, orientation_evidence=OrientationEvidenceLimits(3, 5.0),
                               field="scfield", scfield_calibration=ScFieldCalibrationParams(**SCFIELD_TEST_PARAMS),
                               values_approved=True)  # TEST values only


@pytest.fixture(autouse=True)
def _no_real_backend(monkeypatch):
    def refuse(self, *a, **k):
        raise AssertionError("the real Win32 backend must never be constructed in tests")

    monkeypatch.setattr(sc.Win32InputBackend, "__init__", refuse)


@pytest.fixture(scope="module")
def cycle4_info():
    return static_model_info(CYCLE4, EXPECTED_SHA256)


def config(team="blue", **kw):
    base = dict(team=team, own_goal="right", opponent_goal="left", screen_convention=RIGHT)
    base.update(kw)
    return LauncherConfig(**base)


# ---------------------------------------------------------------------------
# the saved launcher configuration (authoritative: always defend right)
# ---------------------------------------------------------------------------
def test_the_saved_configuration_defends_right_whatever_the_colour():
    if not (Path(__file__).resolve().parents[1] / "live" / "launcher_config.json").is_file():
        pytest.skip("no saved launcher configuration yet")
    saved = load_config()
    assert saved.screen_convention == "own_goal_right" and saved.own_goal == "right" and saved.opponent_goal == "left"
    assert saved.is_valid and saved.attack_direction == -1.0
    for colour in ("blue", "orange"):
        o = FieldOrientation(saved.screen_convention, colour, True)
        assert (o.sim_role, o.attack_dir, o.own_goal_side, o.opponent_goal_side) == ("orange", -1.0, "right", "left")


# ---------------------------------------------------------------------------
# live-control readiness is never overstated
# ---------------------------------------------------------------------------
def test_the_launcher_configuration_is_blocked_by_every_missing_approval():
    blockers = live_control_blockers(LAUNCHER_LIVE_CONFIG, orientation_problems=[], orientation_confirmed=False)
    assert blockers == ["S2 runtime limits not approved",
                        "S4 kickoff evidence (kickoff_frames, kickoff_window_s) not approved",
                        "S5 calibration limits (K, T, spread) not approved",
                        "field not verified for live control (select S.C. Field)",
                        "per-run orientation confirmation not given"]
    sc = live_control_blockers(LiveMatchConfig(field="scfield"), orientation_problems=[], orientation_confirmed=True)
    assert sc == ["S2 runtime limits not approved",
                  "S4 kickoff evidence (kickoff_frames, kickoff_window_s) not approved",
                  "S.C. Field calibration not approved"]


def test_with_every_approval_live_control_is_only_configured(cycle4_info):
    assert live_control_blockers(ALL_APPROVED, orientation_problems=[], orientation_confirmed=True) == []
    panel = build_panel(launcher_config=config(), live_config=ALL_APPROVED, model_info=cycle4_info,
                        orientation_confirmed=True)
    assert panel["live_control"].kind == Kind.CONFIGURED  # never VERIFIED


def test_no_panel_field_is_verified_without_a_source(cycle4_info):
    panel = build_panel(launcher_config=config(), live_config=LAUNCHER_LIVE_CONFIG, model_info=cycle4_info,
                        orientation_confirmed=False)
    assert [k for k, _ in PANEL_FIELDS] == list(panel)
    assert panel["live_control"].kind == Kind.BLOCKED and "S2" in panel["live_control"].text
    assert panel["model"].kind == Kind.VERIFIED and EXPECTED_SHA256[:8] in panel["model"].text  # the file hash was checked
    assert panel["model_io"].kind == Kind.CONFIGURED and ("52 inputs" in panel["model_io"].text or "116 inputs" in panel["model_io"].text)
    assert "[3, 2, 2, 5]" in panel["model_io"].text
    assert panel["time_features"].kind == Kind.CONFIGURED and ("30 s" in panel["time_features"].text or "120 s" in panel["time_features"].text)
    assert panel["orientation"].kind == Kind.CONFIGURED
    assert "own goal right, attack -X, sim role orange, team colour blue" in panel["orientation"].text
    assert "confirmation pending" in panel["orientation"].text
    assert panel["calibration"].kind == Kind.BLOCKED
    assert panel["safety_gate"].kind == Kind.UNAVAILABLE and panel["run"].kind == Kind.UNAVAILABLE
    assert {f.kind for f in panel.values()} <= {Kind.VERIFIED, Kind.CONFIGURED, Kind.UNAVAILABLE, Kind.BLOCKED}


@pytest.mark.parametrize("colour", ["blue", "orange"])
def test_both_colours_show_the_same_screen_convention(cycle4_info, colour):
    panel = build_panel(launcher_config=config(team=colour), live_config=LAUNCHER_LIVE_CONFIG,
                        model_info=cycle4_info, orientation_confirmed=True)
    assert f"own goal right, attack -X, sim role orange, team colour {colour}" in panel["orientation"].text


def test_a_contradictory_or_missing_orientation_is_blocked(cycle4_info):
    for cfg in (config(own_goal="left", opponent_goal="right"), config(screen_convention=None)):
        panel = build_panel(launcher_config=cfg, live_config=LAUNCHER_LIVE_CONFIG, model_info=cycle4_info,
                            orientation_confirmed=True)
        assert panel["orientation"].kind == Kind.BLOCKED
        assert "orientation configuration invalid" in panel["live_control"].text


def test_a_wrong_checkpoint_hash_is_blocked(tmp_path):
    ckpt = _run_dir(tmp_path)
    info = static_model_info(ckpt, EXPECTED_SHA256)
    panel = build_panel(launcher_config=config(), live_config=LAUNCHER_LIVE_CONFIG, model_info=info,
                        orientation_confirmed=True)
    assert panel["model"].kind == Kind.BLOCKED and "does not match" in panel["model"].text
    missing = static_model_info(tmp_path / "nope.npz", EXPECTED_SHA256)
    assert build_panel(launcher_config=config(), live_config=LAUNCHER_LIVE_CONFIG, model_info=missing,
                       orientation_confirmed=True)["model"].kind == Kind.BLOCKED


# ---------------------------------------------------------------------------
# the runner publishes the real state of a run
# ---------------------------------------------------------------------------
def _run(tmp_path, *, script=None, confirmed=True, duration_s=0.0, max_frames=8):
    ckpt = _run_dir(tmp_path)
    r = CalRig(tmp_path, ckpt, orientation=FieldOrientation(RIGHT, "blue", confirmed),
               duration_s=duration_s, max_frames=max_frames, script=script)
    r.runner.config.calibration_limits = CAL_LIMITS
    r.runner.run()
    return r


def test_a_controlled_run_reports_verified_state(tmp_path, cycle4_info):
    r = _run(tmp_path)
    snap = r.runner.status_snapshot()
    assert snap["frames"] == 8 and snap["control_applies"] == 8 and snap["last_gate"] == (True, "")
    assert snap["orientation"]["state"] == "CONFIRMED" and snap["calibration"]["state"] == "VERIFIED"
    assert snap["model_contract"]["obs_dim"] == 52 and snap["time_features"]["max_steps"] == 900
    json.dumps(snap)  # numbers and strings only
    panel = build_panel(launcher_config=config(), live_config=ALL_APPROVED, model_info=cycle4_info,
                        orientation_confirmed=False, snapshot=snap)
    for key in ("orientation", "calibration", "safety_gate", "model", "model_io", "run"):
        assert panel[key].kind == Kind.VERIFIED, (key, panel[key])
    assert panel["model_io"].text.startswith("52 inputs / actions [3, 2, 2, 5]")
    assert "8 controls" in panel["run"].text


def test_a_ref1_only_run_reports_the_blocked_calibration_and_gate(tmp_path, cycle4_info):
    r = _run(tmp_path, script=lambda n: {"drop": ("ref2",)}, duration_s=0.3, max_frames=0)
    snap = r.runner.status_snapshot()
    panel = build_panel(launcher_config=config(), live_config=LAUNCHER_LIVE_CONFIG, model_info=cycle4_info,
                        orientation_confirmed=False, snapshot=snap)
    assert panel["calibration"].kind == Kind.BLOCKED and "ESTIMATED" in panel["calibration"].text
    assert panel["orientation"].kind == Kind.CONFIGURED  # no kickoff evidence without calibration
    assert panel["safety_gate"].kind == Kind.UNAVAILABLE  # the gate was never reached
    assert panel["live_control"].kind == Kind.BLOCKED and snap["control_applies"] == 0


def test_an_aborted_run_is_reported_as_blocked(tmp_path, cycle4_info):
    ckpt = _run_dir(tmp_path)
    r = CalRig(tmp_path, ckpt, orientation=FieldOrientation(RIGHT, "blue", True))
    r.runner.config.calibration_limits = CalibrationLimits()  # incomplete: refused
    r.runner.run()
    panel = build_panel(launcher_config=config(), live_config=ALL_APPROVED, model_info=cycle4_info,
                        orientation_confirmed=True, snapshot=r.runner.status_snapshot())
    assert panel["live_control"].kind == Kind.BLOCKED and "calibration_limits_invalid" in panel["live_control"].text
    assert panel["run"].kind == Kind.BLOCKED


# ---------------------------------------------------------------------------
# I-23: the launcher panel code (static; no Tk window is opened)
# ---------------------------------------------------------------------------
def test_the_launcher_panel_uses_the_structured_status_only():
    src = (ROOT / "live" / "launcher.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    poll = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_poll_metrics")
    names = {n.id for n in ast.walk(poll) if isinstance(n, ast.Name)}
    attrs = {n.attr for n in ast.walk(poll) if isinstance(n, ast.Attribute)}
    assert "build_panel" in names and "status_snapshot" in attrs
    assert "cal_valid_text" not in src  # the undefined helper that froze the panel
    for training_only in ("mean_episode_reward", "entropy", "rejected_rate", "goal_rate", "Explained Var"):
        assert training_only not in src
    start = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_run_training")
    assert "_live_match_config" in {n.attr for n in ast.walk(start) if isinstance(n, ast.Attribute)}


# ---------------------------------------------------------------------------
# I-26: the CLI defaults
# ---------------------------------------------------------------------------
def test_the_checkpoint_is_required(capsys):
    with pytest.raises(SystemExit):
        cli.parse_args([])
    assert "--checkpoint" in capsys.readouterr().err


def test_the_default_output_is_new_and_timestamped():
    path = cli.default_output_path(0.0)
    assert path.parent.name == "live_artifacts" and path.name.startswith("live_match_metrics_")
    assert path.name != "live_match_metrics.json"


class _FakeRunner:
    calls: list = []

    def __init__(self, *a, **k):
        self.metrics = SimpleNamespace(to_dict=lambda: {"frames": 0}, f10_stop=False, aborted=False,
                                       abort_reason="")

    def run(self):
        _FakeRunner.calls.append(cli.time.strftime("%Y-%m-%d %H:%M:%S"))


def test_an_existing_output_is_never_overwritten(tmp_path, monkeypatch, capsys):
    out = tmp_path / "metrics.json"
    out.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "LiveMatchRunner", lambda *a, **k: pytest.fail("runner built"))
    assert cli.main(["--checkpoint", str(CYCLE4), "--output", str(out)]) == 3
    assert out.read_text(encoding="utf-8") == "{}" and "never overwritten" in capsys.readouterr().err


@pytest.mark.parametrize("extra, typed", [([], "SEND NAVIGATION INPUT"), (["--authorize-input"], "yes"),
                                          (["--authorize-input"], None)])
def test_navigation_needs_authorization_and_confirmation(tmp_path, monkeypatch, extra, typed):
    monkeypatch.setitem(sys.modules, "live.menu", SimpleNamespace(
        navigate_to_exhibition_match=lambda: pytest.fail("menu navigation ran"),
        match_is_running=lambda: pytest.fail("menu probe ran")))
    monkeypatch.setattr(cli, "LiveMatchRunner", lambda *a, **k: pytest.fail("runner built"))

    def answer(prompt):
        if typed is None:
            raise EOFError
        return typed

    code = cli.main(["--checkpoint", str(CYCLE4), "--navigate", "--output", str(tmp_path / "m.json")] + extra,
                    input_fn=answer)
    assert code == 3 and not (tmp_path / "m.json").exists()


def test_run_start_is_recorded_before_the_run(tmp_path, monkeypatch):
    ticks = iter(f"2026-12-05 00:00:{i:02d}" for i in range(60))
    monkeypatch.setattr(cli.time, "strftime", lambda fmt, *a: next(ticks))
    monkeypatch.setattr(cli, "LiveMatchRunner", _FakeRunner)
    monkeypatch.setattr(cli.atexit, "register", lambda *a, **k: None)
    _FakeRunner.calls = []
    out = tmp_path / "m.json"
    assert cli.main(["--checkpoint", str(CYCLE4), "--output", str(out)]) in (0, None)
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["run_start"] < _FakeRunner.calls[0] < payload["metrics_written_at"]
