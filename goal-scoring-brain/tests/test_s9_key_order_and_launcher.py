"""S9 - I-15 key order, and the launcher's lifecycle, threading and config.

Fakes only.  The launcher tests open a real Tk window (withdrawn) against a
TEMPORARY configuration file and a fake runner: no BlueStacks, no game, no
real input, no live runner.  The real launcher_config.json is never touched.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live import safe_control as sc  # noqa: E402
from live.bridge import ActionBridge  # noqa: E402
from live.safe_control import ApplyResult, Outcome  # noqa: E402
from test_safe_controller import A, BS, D, KEYMAP, S, SHIFT, SPACE, W, intent, make  # noqa: E402

DIRECTIONS = {"up": (0.0, 1.0, W), "down": (0.0, -1.0, S), "left": (-1.0, 0.0, A), "right": (1.0, 0.0, D)}


@pytest.fixture(autouse=True)
def _no_real_backend(monkeypatch):
    def refuse(self, *a, **k):
        raise AssertionError("the real Win32 backend must never be constructed in tests")

    monkeypatch.setattr(sc.Win32InputBackend, "__init__", refuse)


def downs(backend):
    return [vk for vk, down, _fg in backend.events if down]


# ---------------------------------------------------------------------------
# I-15: the dodge direction is down before Jump
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(DIRECTIONS))
@pytest.mark.parametrize("boost", [False, True])
def test_direction_then_boost_then_jump_in_one_batch(tmp_path, name, boost):
    session, backend, controller = make(tmp_path)
    steer, move_y, vk = DIRECTIONS[name]
    assert controller.apply(intent(steer=steer, move_y=move_y, jump=True, boost=boost)) == ApplyResult.APPLIED
    expected = [vk] + ([SHIFT] if boost else []) + [SPACE]
    assert downs(backend) == expected
    assert backend.send_calls == 1  # still one batch: no delay was introduced


def test_diagonal_and_held_direction_orders(tmp_path):
    session, backend, controller = make(tmp_path)
    controller.apply(intent(steer=1.0, move_y=1.0, jump=True))      # two directions + jump
    assert downs(backend) == [W, D, SPACE]
    controller.apply(intent(steer=1.0))                                # jump and up released
    controller.apply(intent(steer=-1.0, move_y=0.0, jump=True))        # change direction + jump
    last = backend.events[-3:]
    assert [(vk, d) for vk, d, _ in last] == [(D, False), (A, True), (SPACE, True)]  # ups first, then A, then Space


def test_the_ordering_is_deterministic(tmp_path):
    orders = []
    for i in range(3):
        _s, backend, controller = make(tmp_path / str(i))
        controller.apply(intent(steer=-1.0, move_y=-1.0, jump=True, boost=True))
        orders.append(downs(backend))
    assert orders == [[S, A, SHIFT, SPACE]] * 3


def test_a_partial_insert_delivers_the_direction_without_the_jump(tmp_path):
    session, backend, controller = make(tmp_path)
    backend.insert_limit = 1
    assert controller.apply(intent(move_y=1.0, jump=True)) == ApplyResult.PARTIAL
    assert downs(backend) == [W]                     # never a jump without its direction
    assert session.locked_out
    owned = {k.name for k in session.snapshot().owned}
    assert owned == {"W"}
    backend.insert_limit = None
    result = session.key_safety(wait_s=1.0)
    assert result.outcome == Outcome.RELEASE_CONFIRMED and backend.down == set()


def test_stop_and_cleanup_are_unchanged(tmp_path):
    session, backend, controller = make(tmp_path)
    controller.apply(intent(move_y=1.0, jump=True, boost=True))
    session.request_stop("user_stop")
    assert controller.apply(intent(steer=1.0, jump=True)) == ApplyResult.REFUSED_LOCKED
    result = session.key_safety(wait_s=1.0)
    assert result.outcome == Outcome.RELEASE_CONFIRMED and backend.down == set()
    ups = [vk for vk, down, _ in backend.events if not down]
    assert sorted(ups) == sorted([W, SHIFT, SPACE])


@pytest.mark.parametrize("flip", [1, 2, 3, 4])
def test_the_bridge_dodge_reaches_the_keys_direction_first(tmp_path, flip):
    """A V3 dodge on a jump edge: the bridge puts the dodge direction on the
    stick; the controller sends it before Space."""
    session, backend, controller = make(tmp_path)
    bridge = ActionBridge("orange")
    # frame 1: the direction alone (the game reads the stick that is already
    # held when Jump goes down - GSB-PHYSICS-PROBE.md)
    intent_, diag = bridge.to_intent((1, 1, 0, flip), 0.0, False, False)
    assert diag["flip_prepress"] is True and intent_.jump is False
    assert controller.apply(intent_) == ApplyResult.APPLIED
    sent = downs(backend)
    assert len(sent) == 1 and sent[0] in (W, A, S, D)
    # the direction stays alone for flip_prepress_frames frames in total
    for _ in range(bridge.flip_prepress_frames - 1):
        mid, mid_diag = bridge.to_intent((1, 1, 0, flip), 0.0, False, False)
        assert mid_diag["flip_prepress"] is True and mid.jump is False
        assert controller.apply(mid) in (ApplyResult.APPLIED, ApplyResult.NO_CHANGE)
    # then Jump, with the same direction still held
    intent2, diag2 = bridge.to_intent((1, 1, 0, flip), 0.0, False, False)
    assert diag2["flip_prepress"] is False and intent2.jump is True
    assert (intent2.steer, intent2.move_y) == (intent_.steer, intent_.move_y)
    assert controller.apply(intent2) == ApplyResult.APPLIED
    sent = downs(backend)
    assert sent[-1] == SPACE and sent[0] in (W, A, S, D)


# ---------------------------------------------------------------------------
# the launcher (real Tk window, withdrawn; temp config; fake runner)
# ---------------------------------------------------------------------------
from live.launcher_config import DEFAULT_CHECKPOINT, EXPECTED_SHA256  # noqa: E402

GOOD_CONFIG = {"team": "blue", "own_goal": "right", "opponent_goal": "left",
               # the deployed model (live/launcher_config.py DEFAULT_CHECKPOINT)
               "checkpoint_path": DEFAULT_CHECKPOINT,
               "window_width": 900, "window_height": 700, "window_x": 100, "window_y": 100,
               "screen_convention": "own_goal_right"}


@pytest.fixture
def launcher_env(tmp_path, monkeypatch):
    import live.launcher as L
    import live.launcher_config as lc

    cfg = tmp_path / "launcher_config.json"
    monkeypatch.setattr(lc, "CONFIG_PATH", cfg)
    boxes = []
    monkeypatch.setattr(L.messagebox, "showerror", lambda *a, **k: boxes.append(("error",) + a))
    monkeypatch.setattr(L.messagebox, "showwarning", lambda *a, **k: boxes.append(("warning",) + a))
    monkeypatch.setattr(L, "REPORT_DIR", tmp_path / "reports")
    # never the real approvals file: absent unless a test writes one here
    monkeypatch.setattr(L, "APPROVED_VALUES_FILE", tmp_path / "approved_runtime_values.json")
    monkeypatch.setattr(L.atexit, "register", lambda *a, **k: None)
    return SimpleNamespace(L=L, cfg=cfg, boxes=boxes, tmp=tmp_path,
                           approved=tmp_path / "approved_runtime_values.json")


def _app(env):
    # Creating many Tk interpreters in one process occasionally fails on
    # Windows with "couldn't read file init.tcl: No error"; retry (the
    # launcher itself creates exactly one).
    import tkinter

    for attempt in range(3):
        try:
            app = env.L.GSBLauncher()
            break
        except tkinter.TclError:
            if attempt == 2:
                raise
            time.sleep(0.2)
    app.withdraw()
    return app


def _pump(app, seconds=0.5, until=None):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.update()
        if until is not None and until():
            return True
        time.sleep(0.01)
    return until() if until is not None else True


def _texts(app):
    return {k: lbl.cget("text") for k, lbl in app.status_labels.items()}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_startup_does_not_rewrite_the_configuration(launcher_env):
    env = launcher_env
    legacy = dict(GOOD_CONFIG)
    del legacy["screen_convention"]  # a pre-S4 file: own goal right, no convention
    env.cfg.write_text(json.dumps(legacy, indent=4), encoding="utf-8")
    before = _sha(env.cfg)
    app = _app(env)
    try:
        _pump(app, 0.6)
        assert _sha(env.cfg) == before                  # nothing written at startup
        assert app.config.screen_convention is None    # never derived silently
        texts = _texts(app)
        assert texts["orientation"].startswith("[BLOCKED]") and "screen_convention:missing" in texts["orientation"]
        assert texts["live_control"].startswith("[BLOCKED]")
    finally:
        app.destroy()


@pytest.mark.parametrize("content, fragment", [(None, "not found"), ("{not json", "unreadable"),
                                               ("[1, 2]", "unreadable")])
def test_a_missing_or_corrupt_configuration_is_reported_not_hidden(launcher_env, content, fragment):
    env = launcher_env
    if content is not None:
        env.cfg.write_text(content, encoding="utf-8")
    before = env.cfg.read_bytes() if env.cfg.exists() else None
    app = _app(env)
    try:
        _pump(app, 0.4)
        assert app._config_error and fragment in app._config_error
        assert fragment in app.log_text.get("1.0", "end")
        texts = _texts(app)
        assert texts["orientation"].startswith("[BLOCKED]") and fragment in texts["orientation"]
        assert "configuration file problem" in texts["live_control"]
        assert (env.cfg.read_bytes() if env.cfg.exists() else None) == before  # untouched
    finally:
        app.destroy()


def test_the_panel_shows_real_values_and_keeps_updating(launcher_env):
    env = launcher_env
    env.cfg.write_text(json.dumps(GOOD_CONFIG, indent=2), encoding="utf-8")
    app = _app(env)
    try:
        _pump(app, 0.5)
        texts = _texts(app)
        assert set(texts) == {"live_control", "field", "model", "model_io", "time_features", "orientation",
                              "calibration", "tracking", "policy", "safety_gate", "run"}
        assert all(t.startswith("[") and t != "—" for t in texts.values())
        assert texts["model"].startswith("[VERIFIED]") and EXPECTED_SHA256[:8] in texts["model"]
        assert "own goal right, attack -X, sim role orange, team colour blue" in texts["orientation"]
        assert "READY" not in " ".join(texts.values()).upper().replace("NOT READY", "")
        app.orientation_confirm_var.set(True)          # the panel reacts on the next poll
        assert _pump(app, 1.0, until=lambda: "pending" not in app.status_labels["orientation"].cget("text"))
        assert "per-run orientation confirmation" not in app.status_labels["live_control"].cget("text")
    finally:
        app.destroy()


class _FakeRunner:
    """Stands in for LiveMatchRunner: no capture, no input; logs from its thread."""

    gate = threading.Event()

    def __init__(self, *a, **k):
        self.metrics = SimpleNamespace(aborted=True, abort_reason="runtime_limits_not_approved",
                                       frames=0, control_applies=0)

    def run(self):
        assert _FakeRunner.gate.wait(5)

    def status_snapshot(self):
        return {"stage": "cleanup:done", "frames": 0, "decisions": 0, "control_applies": 0, "aborted": True,
                "abort_reason": "runtime_limits_not_approved", "loop_fps": None, "last_gate": None,
                "orientation": None, "calibration": None, "legacy_calibration_valid": None,
                "model_contract": None, "time_features": None}


def test_runner_thread_never_touches_tk_and_start_waits_for_cleanup(launcher_env, monkeypatch):
    env = launcher_env
    env.cfg.write_text(json.dumps(GOOD_CONFIG, indent=2), encoding="utf-8")
    monkeypatch.setattr(env.L, "LiveMatchRunner", _FakeRunner)
    _FakeRunner.gate.clear()
    from test_user_run_readiness import write_scfield_approved_values  # TEST values only

    write_scfield_approved_values(env.approved, env.tmp)  # so START reaches the runner thread
    app = _app(env)
    tk_threads = []
    original_insert = app.log_text.insert

    def insert(*a, **k):
        tk_threads.append(threading.current_thread().name)
        return original_insert(*a, **k)

    app.log_text.insert = insert
    try:
        _pump(app, 0.3)
        app.orientation_confirm_var.set(True)
        app.accept_field_var.set(True)
        app._start_bot()
        assert app.is_running and str(app.start_btn.cget("state")) == "disabled"
        assert app.orientation_confirm_var.get() is False          # one confirmation per run
        _pump(app, 0.3)
        app._stop_bot()                                              # stop while the runner is busy
        assert str(app.start_btn.cget("state")) == "disabled"       # not re-enabled before cleanup
        thread_before = app.runner_thread
        app._start_bot()                                             # refused: still stopping
        assert app.runner_thread is thread_before and app.is_running
        _FakeRunner.gate.set()
        assert _pump(app, 3.0, until=lambda: str(app.start_btn.cget("state")) == "normal")
        _pump(app, 0.4)
        log = app.log_text.get("1.0", "end")
        assert "run refused or aborted: runtime_limits_not_approved" in log
        assert "returned normally" not in log
        assert set(tk_threads) == {threading.current_thread().name}  # only the GUI thread wrote
        assert "last run aborted: runtime_limits_not_approved" in app.status_labels["live_control"].cget("text")
        assert str(app.stop_btn.cget("state")) == "disabled" and not app.is_running
        lines = [l for l in log.splitlines() if l.startswith("[RUNNER]")]
        assert lines[0] == "[RUNNER] Thread starting..." and lines[-1] == "[RUNNER] Thread finished"
    finally:
        _FakeRunner.gate.set()
        app.destroy()


def test_closing_without_a_run_closes_cleanly(launcher_env):
    env = launcher_env
    env.cfg.write_text(json.dumps(GOOD_CONFIG, indent=2), encoding="utf-8")
    app = _app(env)
    _pump(app, 0.2)
    app.on_closing()
    with pytest.raises(Exception):
        app.winfo_exists()  # destroyed


# ---------------------------------------------------------------------------
# config loader and CLI consistency
# ---------------------------------------------------------------------------
def test_load_config_checked(tmp_path, monkeypatch):
    import live.launcher_config as lc

    path = tmp_path / "c.json"
    monkeypatch.setattr(lc, "CONFIG_PATH", path)
    cfg, err = lc.load_config_checked()
    assert err and "not found" in err and cfg.screen_convention is None
    path.write_text(json.dumps(GOOD_CONFIG), encoding="utf-8")
    cfg, err = lc.load_config_checked()
    assert err is None and cfg.screen_convention == "own_goal_right" and cfg.is_valid


def test_the_cli_requires_the_expected_model_for_live_runs():
    text = (ROOT / "live" / "run_live_match.py").read_text(encoding="utf-8")
    assert "expected_checkpoint_sha256=EXPECTED_SHA256 if args.live else None" in text
