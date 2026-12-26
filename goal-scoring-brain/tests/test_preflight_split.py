"""S3 - preflight split: the default preflight sends no input; the input test
is separate, explicitly authorised and goes through the S1 SafeController.

Fakes only: no BlueStacks, no game, no real input.  The real Win32 backend
is guarded against construction.  The configured Cycle 4 checkpoint is only
read (hashed and loaded), never written.
"""

from __future__ import annotations

import ast
import atexit
import hashlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import live.preflight.checks as checks  # noqa: E402
import live.preflight.input_tests as it  # noqa: E402
import live.preflight.run_preflight as rp  # noqa: E402
from live import safe_control as sc  # noqa: E402
from live.orientation import FieldOrientation  # noqa: E402
from live.safe_control import ControlSession, Outcome  # noqa: E402
from test_safe_controller import BS, KEYMAP, OTHER, SPACE, W, FakeBackend  # noqa: E402

DEFAULT_PATH_FILES = ("live/preflight/run_preflight.py", "live/preflight/checks.py")
FORBIDDEN_NAMES = {
    "KeyboardMappingController", "force_foreground", "SafeController", "Win32InputBackend",
    "ControlSession", "SendInput", "keybd_event", "SetForegroundWindow", "AttachThreadInput",
    "BringWindowToTop", "emergency_release", "input_tests", "_dodge_trial", "check_dodge",
}
FORBIDDEN_MODULES = ("bsc.controller", "bsc.winfocus", "live.safe_control", "live.preflight.input_tests")


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    from actions.v3 import N_VEC
    from observations.v3 import OBS_V3_DIM
    from training.ppo import Adam, FactorisedCategoricalPolicy, PPOConfig, RunningNormaliser, save_checkpoint

    rng = np.random.default_rng(5)
    policy = FactorisedCategoricalPolicy(OBS_V3_DIM, tuple(N_VEC), (8,), rng)
    path = tmp_path_factory.mktemp("ckpt") / "tiny_v3.npz"
    save_checkpoint(path, policy, Adam(policy.params, 3e-4), RunningNormaliser(OBS_V3_DIM), PPOConfig(seed=5),
                    {"iteration": 1})
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def _no_real_backend(monkeypatch):
    def refuse(self, *a, **k):
        raise AssertionError("the real Win32 backend must never be constructed in tests")

    monkeypatch.setattr(sc.Win32InputBackend, "__init__", refuse)


# ---------------------------------------------------------------------------
# static: the default preflight path contains no input code
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rel", DEFAULT_PATH_FILES)
def test_static_no_input_in_the_default_preflight_path(rel):
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            found.append(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_NAMES:
            found.append(node.attr)
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "") in FORBIDDEN_MODULES:
                found.append(node.module)
            found += [a.name for a in node.names if a.name in FORBIDDEN_NAMES]
        elif isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name in FORBIDDEN_MODULES]
        elif isinstance(node, ast.FunctionDef) and node.name in FORBIDDEN_NAMES:
            found.append(f"def {node.name}")
        elif isinstance(node, ast.keyword) and node.arg in ("live_input", "allow_live_input"):
            if not (isinstance(node.value, ast.Constant) and node.value.value is False):
                found.append(f"{node.arg}=<not False>")
    assert found == [], f"{rel}: {found}"


def test_the_moved_dodge_code_lives_only_in_input_tests():
    assert not hasattr(checks, "check_dodge") and not hasattr(checks, "_dodge_trial")
    assert callable(it._dodge_trial) and callable(it.run_dodge_test)
    text = (ROOT / "live/preflight/input_tests.py").read_text(encoding="utf-8")
    for token in ("force_foreground", "KeyboardMappingController", "SetForegroundWindow", "AttachThreadInput",
                  "keybd_event", "emergency_release"):
        assert token not in text, token


# ---------------------------------------------------------------------------
# runtime: every default check runs without creating an input controller
# ---------------------------------------------------------------------------
REF1 = (100.0, 200.0, 160.0, 260.0)
REF2 = (258.0, 200.0, 318.0, 260.0)


def _obj(name, box):
    return SimpleNamespace(class_name=name, bbox=box, center_px=((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))


SCREEN_OBJECTS = [_obj("ref1", REF1), _obj("ref2", REF2), _obj("ball", (160.0, 263.0, 205.0, 308.0)),
                  _obj("car", (105.0, 365.0, 175.0, 395.0)), _obj("car", (225.0, 345.0, 295.0, 375.0))]


class _Screen:
    """Fake PrintWindowSource / YoloDetector: reads pixels never, inputs never."""

    opened = 0

    def __init__(self, *a, **k):
        self.viewport = SimpleNamespace(window=SimpleNamespace(hwnd=BS), width=923, height=519)
        self.n = 0

    def open(self):
        _Screen.opened += 1

    def read(self):
        import time
        time.sleep(0.002)
        self.n += 1
        return SimpleNamespace(frame_index=self.n, timestamp_s=float(self.n), frame_bgr=None)

    def close(self):
        pass

    def infer(self, packet):
        return SimpleNamespace(objects=list(SCREEN_OBJECTS))


class _ExplodingModule(types.ModuleType):
    def __getattr__(self, name):
        raise AssertionError(f"the default preflight touched {self.__name__}.{name}")


@pytest.fixture
def offline_preflight(monkeypatch, tiny_checkpoint, tmp_path):
    """Fake screen modules, an exploding input stack, a test configuration."""
    calls = []

    def refuse_controller(self, *a, **k):
        calls.append("SafeController")
        raise AssertionError("the default preflight created an input controller")

    monkeypatch.setattr(sc.SafeController, "__init__", refuse_controller)
    bsc_pkg = types.ModuleType("bsc")
    bsc_pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "bsc", bsc_pkg)
    monkeypatch.setitem(sys.modules, "bsc.capture", SimpleNamespace(PrintWindowSource=_Screen))
    monkeypatch.setitem(sys.modules, "bsc.vision", SimpleNamespace(YoloDetector=_Screen))
    for name in ("bsc.controller", "bsc.winfocus", "bsc.types", "bsc.config", "bsc.tracking"):
        monkeypatch.setitem(sys.modules, name, _ExplodingModule(name))
    monkeypatch.setattr(rp, "configured", lambda: {
        "checkpoint": tiny_checkpoint, "expected_sha256": _sha(tiny_checkpoint), "team": "orange",
        "orientation": FieldOrientation("own_goal_right", "orange"), "orientation_problems": []})
    monkeypatch.setattr(checks, "ROOT", tmp_path)  # no recorded-arena file is read
    original = checks.check_calibration
    monkeypatch.setattr(checks, "check_calibration", lambda seconds=6.0: original(seconds=0.3))
    return calls


def test_every_default_check_runs_without_an_input_controller(offline_preflight, tmp_path, capsys):
    results = tmp_path / "preflight_results.json"
    codes = {name: rp.main(["--check", name, "--seconds", "0.3"], results_path=results) for name in rp.ALL_CHECKS}
    code_all = rp.main(["--check", "all", "--seconds", "0.3"], results_path=results)
    assert offline_preflight == []
    assert codes["model"] == 0
    assert codes["calibration"] in (0, 2) and codes["pipeline"] in (0, 2) and code_all in (0, 2)
    assert set(rp.load_results(results)["checks"]) == set(rp.ALL_CHECKS)
    assert rp.ALL_CHECKS == ("model", "bridge", "calibration", "pipeline")
    assert _Screen.opened >= 2  # the screen checks did run (on fakes)


def test_dodge_is_refused_by_the_preflight(offline_preflight, tmp_path, capsys):
    results = tmp_path / "preflight_results.json"
    assert rp.main(["--check", "dodge"], results_path=results) == 2
    assert "input_tests.py" in capsys.readouterr().out
    assert not results.exists() and offline_preflight == []


# ---------------------------------------------------------------------------
# check_model: the configured checkpoint, its hash and its contract
# ---------------------------------------------------------------------------
def test_check_model_verifies_the_configured_cycle4_checkpoint():
    from live.launcher_config import EXPECTED_SHA256, load_config

    conf = rp.configured()
    assert conf["checkpoint"] == Path(load_config().checkpoint_path)
    assert conf["expected_sha256"] == EXPECTED_SHA256
    assert "best_v2.npz" != conf["checkpoint"].name
    outcome = rp.check_model()
    assert outcome["passed"], outcome["problems"]
    d = outcome["details"]
    assert d["sha256"] == EXPECTED_SHA256 and d["obs_dim"] in (52, 116) and d["action_dims"] == [3, 2, 2, 5]


def test_check_model_fails_on_a_hash_mismatch_or_a_missing_file(tiny_checkpoint, tmp_path):
    wrong = rp.check_model(tiny_checkpoint, "0" * 64)
    assert not wrong["passed"] and "is not the expected" in wrong["problems"][0]
    good = rp.check_model(tiny_checkpoint, _sha(tiny_checkpoint))
    assert good["passed"], good["problems"]
    missing = rp.check_model(tmp_path / "nope.npz", "0" * 64)
    assert not missing["passed"] and "missing" in missing["problems"][0]


# ---------------------------------------------------------------------------
# check_bridge: the runner's own bridge, gate and orientation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("convention, role", [("own_goal_right", "orange"), ("own_goal_left", "blue")])
def test_check_bridge_exercises_orientation_identified_markers_and_the_gate(tiny_checkpoint, monkeypatch,
                                                                            convention, role):
    monkeypatch.setattr(sc.SafeController, "__init__",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("controller created")))
    outcome = rp.check_bridge(tiny_checkpoint, FieldOrientation(convention, "orange"))
    d = outcome["details"]
    assert d["runner_bridge_team"] == role and d["runner_action_bridge_team"] == role  # S4 / I-01
    ident = d["identified"]
    assert ident["gate_refused_before_confirmation"] and ident["orientation_state"] == "CONFIRMED"
    assert ident["ref_identity_ok"] and ident["calibration_valid"]
    assert ident["gate_ok"] and ident["scale_source"] == "ref1_ref2_span"
    assert d["mirrored_kickoff"]["orientation_state"] == "CONTRADICTED"
    assert d["mirrored_kickoff"]["gate_ok_frames"] == 0
    assert d["refused_scenes"]["both_markers_labelled_ref1"]["gate_ok_frames"] == 0
    assert d["projected_dim"] == 52 and d["order_mismatches"] == 0 and d["actions_tested"] == 60
    # The known calibration defect I-06 (S5) is reported, not hidden.
    if d["refused_scenes"]["ref2_never_seen"]["gate_ok_frames"]:
        assert not outcome["passed"]
        assert any("I-06" in p for p in outcome["problems"])


def test_check_bridge_reports_a_missing_orientation(tiny_checkpoint):
    outcome = rp.check_bridge(tiny_checkpoint, FieldOrientation(None, "orange"))
    assert not outcome["passed"]
    assert any("screen_convention:missing" in p for p in outcome["problems"])
    assert "identified" not in outcome["details"]  # no gate exercise without a valid orientation


# ---------------------------------------------------------------------------
# input_tests: authorisation, confirmation, Policy B, match check, S1 path
# ---------------------------------------------------------------------------
def _never(*a, **k):
    raise AssertionError("opened before authorisation")


NEVER = it.InputTestFactories(source=_never, detector=_never, tracker=_never, backend=_never,
                              keymap=_never, f10_pressed=_never)


def test_input_test_needs_the_authorize_flag(tmp_path, capsys):
    asked = []
    code = it.main(["--results", str(tmp_path / "r.json")], input_fn=asked.append, factories=NEVER)
    assert code == it.EXIT_REFUSED and asked == []
    assert "--authorize-input" in capsys.readouterr().out
    assert not (tmp_path / "r.json").exists()


@pytest.mark.parametrize("typed", ["", "send dodge input", "yes", None])
def test_input_test_needs_the_typed_confirmation(tmp_path, typed):
    def answer(prompt):
        if typed is None:
            raise EOFError
        return typed

    code = it.main(["--authorize-input", "--results", str(tmp_path / "r.json")], input_fn=answer, factories=NEVER)
    assert code == it.EXIT_REFUSED and not (tmp_path / "r.json").exists()


class _Rig:
    """A fake game: the player's sprite turns tall while W (up) and Space are down."""

    def __init__(self, *, fg=BS, refs=("ref1", "ref2"), on_frame=None):
        self.backend = FakeBackend(fg=fg)
        self.refs = refs
        self.on_frame = on_frame
        self.frames = 0
        self.controllers = []
        self.tall = False

    def factories(self):
        rig = self

        class Source(_Screen):
            def read(self):
                rig.frames += 1
                if rig.on_frame:
                    rig.on_frame(rig)
                if W in rig.backend.down and SPACE in rig.backend.down:
                    rig.tall = True
                return super().read()

        class Detector:
            def infer(self, packet):
                objs = [_obj(name, box) for name, box in (("ref1", REF1), ("ref2", REF2)) if name in rig.refs]
                return SimpleNamespace(objects=objs + [_obj("ball", (160.0, 263.0, 205.0, 308.0))])

        class Tracker:
            def update(self, vision):
                box = (100.0, 300.0, 130.0, 360.0) if rig.tall else (100.0, 350.0, 170.0, 380.0)
                player = SimpleNamespace(present=True, bbox=box, track_id=2, status="measured", age_frames=0,
                                         hits=5, confidence=0.9, role="player", track_key="car:2")
                return SimpleNamespace(player=player, ball=SimpleNamespace(present=True),
                                       player_opponent_same=False)

        class Intent:
            def __init__(self, steer=0.0, move_y=0.0, jump=False, boost=False, release_all=False):
                self.steer, self.move_y, self.jump, self.boost = steer, move_y, jump, boost
                self.release_all, self.timestamp_s = release_all, None

        return it.InputTestFactories(source=Source, detector=Detector, tracker=lambda w, h: Tracker(),
                                     backend=lambda: self.backend, keymap=lambda: KEYMAP,
                                     f10_pressed=lambda: False, intent_cls=Intent)


def _session(tmp_path):
    return ControlSession(report_dir=tmp_path / "reports", confirm_interval_s=0.0, quiescence_timeout_s=0.1,
                          release_lock_timeout_s=0.5, report_wait_s=0.5)


def _run(rig, tmp_path, **kw):
    session = _session(tmp_path)
    try:
        return it.run_dodge_test(input_fn=lambda p: it.CONFIRM_PHRASE, factories=rig.factories(), session=session,
                                 trial_seconds=0.6, pause_s=0.0, results_path=tmp_path / "r.json",
                                 out=lambda m: None, **kw), session
    finally:
        atexit.unregister(session.atexit_fallback)


def test_input_test_refuses_when_bluestacks_is_not_in_front(tmp_path):
    rig = _Rig(fg=OTHER)
    (code, outcome), _s = _run(rig, tmp_path)
    assert code == it.EXIT_REFUSED and "bluestacks_not_foreground" in outcome["details"]["refused"]
    assert rig.backend.send_calls == 0 and rig.backend.fg == OTHER  # never forced


def test_input_test_refuses_when_no_match_is_running(tmp_path):
    rig = _Rig(refs=("ref1",))
    (code, outcome), _s = _run(rig, tmp_path)
    assert code == it.EXIT_REFUSED and "match_not_running" in outcome["details"]["refused"]
    assert outcome["details"]["match_check"]["identified_markers"] == 0
    assert rig.backend.send_calls == 0 and outcome["details"]["controller_attached"] is False


def test_the_dodge_test_runs_through_the_s1_safe_controller(tmp_path):
    rig = _Rig()
    (code, outcome), session = _run(rig, tmp_path)
    d = outcome["details"]
    assert code == 0 and outcome["passed"], outcome["problems"]
    assert d["max_aspect_dodge_up"] > 1.0 > d["max_aspect_control"]
    assert all(fg == BS for _vk, _down, fg in rig.backend.events)  # Policy B
    assert {vk for vk, down, _fg in rig.backend.events if down} == {SPACE, W}
    assert rig.backend.down == set() and d["key_safety"]["outcome"] in (Outcome.NO_KEYS_OWNED,
                                                                        Outcome.RELEASE_CONFIRMED)
    assert set(d["apply_results"]) <= {sc.ApplyResult.APPLIED, sc.ApplyResult.NO_CHANGE}
    assert session.locked_out and (tmp_path / "r.json").exists()


def test_focus_loss_aborts_and_sends_nothing_outside_bluestacks(tmp_path):
    def lose_focus(rig):
        if rig.frames == 30:
            rig.backend.fg = OTHER

    rig = _Rig(on_frame=lose_focus)
    (code, outcome), session = _run(rig, tmp_path, pending_timeout=0.2)
    assert not outcome["passed"]
    assert any("REFUSED_NOT_FOREGROUND" in p for p in outcome["problems"])
    assert session.locked_out and session.stop_reason == "focus_lost_pre_send"
    assert all(fg == BS for _vk, _down, fg in rig.backend.events)
    assert rig.backend.fg == OTHER  # never forced back
    if rig.backend.down:
        assert code == sc.EXIT_ABANDONED and outcome["details"]["release_wait"] == "abandoned_timeout"


def test_f10_stops_the_dodge_test_and_releases(tmp_path):
    rig = _Rig()
    f = rig.factories()
    presses = {"n": 0}

    def f10():
        presses["n"] += 1
        return presses["n"] > 2

    f.f10_pressed = f10
    session = _session(tmp_path)
    try:
        code, outcome = it.run_dodge_test(input_fn=lambda p: it.CONFIRM_PHRASE, factories=f, session=session,
                                          trial_seconds=0.6, pause_s=0.0, results_path=None, out=lambda m: None)
    finally:
        atexit.unregister(session.atexit_fallback)
    assert code == it.EXIT_REFUSED and "F10" in outcome["details"]["aborted"]
    assert rig.backend.down == set() and session.stop_reason in ("f10", "input_test_done")
