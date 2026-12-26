"""Final mission - Observe-only cannot control the game; analysis; D1-D3 fixes.

Fakes only: no BlueStacks, no game, no real input, no images.
"""

from __future__ import annotations

import ast
import importlib.abc
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import live.observe_analysis as oa  # noqa: E402
import live.observe_only as oo  # noqa: E402
from live.runtime_guard import RuntimeLimits  # noqa: E402

REF1 = (100.0, 200.0, 160.0, 260.0)
REF2 = (258.0, 200.0, 318.0, 260.0)
FORBIDDEN_NAMES = {"SafeController", "Win32InputBackend", "ControlSession", "LiveMatchRunner", "SendInput",
                   "keybd_event", "mouse_event", "SetForegroundWindow", "force_foreground", "emergency_release",
                   "navigate_to_exhibition_match", "KeyboardMappingController", "apply", "release_all",
                   "load_checkpoint", "act"}


# ---------------------------------------------------------------------------
# static: no route to input
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("rel", ["live/observe_only.py", "live/observe_analysis.py"])
def test_observation_code_has_no_route_to_input(rel):
    tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
    imported, names = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    assert not imported & set(oo.FORBIDDEN_MODULES), imported & set(oo.FORBIDDEN_MODULES)
    assert not names & FORBIDDEN_NAMES, names & FORBIDDEN_NAMES


def test_the_imported_live_modules_do_not_import_input_code():
    for rel in ("live/bridge.py", "live/calibration_state.py", "live/__init__.py"):
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not mods & set(oo.FORBIDDEN_MODULES), (rel, mods & set(oo.FORBIDDEN_MODULES))
        assert "bsc.controller" not in mods and "bsc.winfocus" not in mods


# ---------------------------------------------------------------------------
# runtime: forbidden modules cannot even be imported during an observation
# ---------------------------------------------------------------------------
class _ForbidImports(importlib.abc.MetaPathFinder):
    def __init__(self):
        self.attempts = []

    def find_spec(self, name, path=None, target=None):
        if name in oo.FORBIDDEN_MODULES:
            self.attempts.append(name)
            raise ImportError(f"observe-only tried to import {name}")
        return None


@pytest.fixture
def sealed(monkeypatch):
    """Remove every input-capable module and forbid importing any of them;
    make every input constructor explode in case a reference survives."""
    import live.safe_control as sc

    for cls in (sc.SafeController, sc.Win32InputBackend, sc.ControlSession):
        monkeypatch.setattr(cls, "__init__", lambda *a, **k: (_ for _ in ()).throw(AssertionError("input path")))
    for name in oo.FORBIDDEN_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    finder = _ForbidImports()
    monkeypatch.setattr(sys, "meta_path", [finder] + sys.meta_path)
    return finder


class Rig:
    def __init__(self, *, refs=True, fail_at=None, viewport_change_at=None, track_error_at=None, read_delay=0.0):
        self.reads = 0
        self.closed = 0
        self.refs, self.fail_at, self.vc, self.te, self.delay = refs, fail_at, viewport_change_at, track_error_at, read_delay
        self.infer_calls = 0

    def factories(self):
        rig = self

        class Source:
            def __init__(self):
                self.viewport = SimpleNamespace(width=923, height=519)

            def open(self):
                pass

            def read(self):
                rig.reads += 1
                if rig.fail_at is not None and rig.reads >= rig.fail_at:
                    raise RuntimeError("PrintWindow failed (fake)")
                if rig.vc is not None and rig.reads == rig.vc:
                    self.viewport = SimpleNamespace(width=1000, height=600)
                time.sleep(rig.delay)
                return SimpleNamespace(frame_index=rig.reads, timestamp_s=time.perf_counter(),
                                       frame_bgr=np.zeros((4, 4, 3), np.uint8))

            def close(self):
                rig.closed += 1

        class Detector:
            model_load_ms = 12.0

            def infer(self, packet):
                rig.infer_calls += 1
                objs = [SimpleNamespace(class_name="ball", bbox=(160, 263, 240, 337)),
                        SimpleNamespace(class_name="car", bbox=(205, 365, 275, 395)),
                        SimpleNamespace(class_name="car", bbox=(5, 345, 75, 375))]
                if rig.refs:
                    objs += [SimpleNamespace(class_name="ref1", bbox=REF1), SimpleNamespace(class_name="ref2", bbox=REF2)]
                return SimpleNamespace(objects=objs)

        class Tracker:
            n = 0

            def update(self, vision):
                Tracker.n += 1
                if rig.te is not None and Tracker.n == rig.te:
                    raise RuntimeError("tracker hiccup")

                def snap(box, tid):
                    return SimpleNamespace(present=True, bbox=box, center_px=((box[0] + box[2]) / 2, (box[1] + box[3]) / 2),
                                           status=SimpleNamespace(value="measured"), age_frames=0, hits=5, track_id=tid)

                return SimpleNamespace(ball=snap((160, 263, 240, 337), 1), player=snap((205, 365, 275, 395), 2),
                                       opponent=snap((5, 345, 75, 375), 3), player_opponent_same=False)

        return oo.ObserveFactories(source=Source, detector=Detector, tracker=lambda w, h: Tracker(),
                                   hotkey=getattr(rig, "hotkey", None) or (lambda: False))


def _observe(tmp_path, rig, *, seconds=0.4, commands=(), pipeline=True, stop_after=None):
    cmds: "queue.Queue[str]" = queue.Queue()
    for c in commands:
        cmds.put(c)
    out = tmp_path / "obs.jsonl"
    stop = threading.Event()
    if stop_after is not None:
        threading.Timer(stop_after, stop.set).start()
    summary = oo.run_observation(out_path=out, max_seconds=seconds, commands=cmds, factories=rig.factories(),
                                 pipeline=pipeline, stop_event=stop, log=lambda m: None)
    recs = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    return summary, recs, out


def _numeric_only(value):
    if isinstance(value, dict):
        return all(isinstance(k, str) and _numeric_only(v) for k, v in value.items())
    if isinstance(value, list):
        return len(value) <= 64 and all(_numeric_only(v) for v in value)
    return value is None or isinstance(value, (bool, int, float, str)) and (not isinstance(value, str) or len(value) < 400)


@pytest.mark.parametrize("pipeline", [True, False])
@pytest.mark.parametrize("commands", [(), ("w", "space", "jump", "boost", "left", "apply", "live"), ("k", "k")])
def test_every_observation_path_stays_input_free(tmp_path, sealed, pipeline, commands):
    rig = Rig()
    summary, recs, out = _observe(tmp_path, rig, commands=commands, pipeline=pipeline)
    assert sealed.attempts == []
    assert summary["frames"] > 3 and summary["stop_reason"] == "max_seconds"
    assert summary["kickoffs"] == commands.count("k")
    meta = recs[0]
    assert meta["type"] == "meta" and meta["input_possible"] is False and meta["policy_loaded"] is False
    assert meta["media_saved"] is False
    assert all(_numeric_only(r) for r in recs)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["obs.jsonl"]   # no media, no other file
    assert rig.closed == 1


def test_the_cli_has_no_live_switch(tmp_path, sealed, capsys):
    with pytest.raises(SystemExit):
        oo.main(["--live", "--out", str(tmp_path / "x.jsonl")])
    assert not (tmp_path / "x.jsonl").exists() and sealed.attempts == []


def test_records_carry_the_measurements_the_approvals_need(tmp_path, sealed):
    _s, recs, _o = _observe(tmp_path, Rig(), commands=("k",))
    events = {r.get("event") for r in recs if r["type"] == "event"}
    assert {"capture_open", "detector_loaded", "cold_inference"} <= events
    f = next(r for r in recs if r["type"] == "frame")
    for key in ("t", "ts", "queue_age_ms", "read_ms", "vision_ms", "tracking_ms", "vw", "vh", "ref1", "ref2",
                "pair", "ball", "player", "opponent", "player_opponent_same"):
        assert key in f, key
    assert f["pair"]["plausible"] and math.isclose(f["pair"]["scale"], oo.REF_SPAN_CM / 158.0, rel_tol=1e-3)
    assert any(r["type"] == "kickoff" for r in recs) and recs[-1]["type"] == "summary"


def test_stop_q_capture_error_viewport_change_and_tracking_error(tmp_path, sealed):
    s, recs, _ = _observe(tmp_path / "q", Rig(), seconds=10, commands=("q",))
    assert s["stop_reason"] == "operator"
    s, recs, _ = _observe(tmp_path / "e", Rig(fail_at=6), seconds=10)
    assert s["stop_reason"].startswith("capture_error") and s["capture_errors"] == 1
    s, recs, _ = _observe(tmp_path / "v", Rig(viewport_change_at=5), seconds=0.3)
    assert s["viewport_changes"] == 1
    s, recs, _ = _observe(tmp_path / "t", Rig(track_error_at=2), seconds=0.3)
    assert any("tracking_error" in r for r in recs if r["type"] == "frame")
    s, recs, _ = _observe(tmp_path / "s", Rig(read_delay=0.01), seconds=10, stop_after=0.3)
    assert s["stop_reason"] == "operator" and sealed.attempts == []


def test_an_existing_output_is_never_overwritten(tmp_path, sealed):
    out = tmp_path / "obs.jsonl"
    out.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        oo.run_observation(out_path=out, max_seconds=0.1, commands=queue.Queue(), factories=Rig().factories())
    assert out.read_text(encoding="utf-8") == "keep"


def test_observation_refuses_to_run_with_input_modules_loaded(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "live.safe_control", SimpleNamespace())
    with pytest.raises(RuntimeError, match="input-capable"):
        oo.run_observation(out_path=tmp_path / "o.jsonl", max_seconds=0.1, commands=queue.Queue(),
                           factories=Rig().factories())
    assert not (tmp_path / "o.jsonl").exists()


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------
def test_the_analysis_reports_evidence_and_insufficiency(tmp_path, sealed):
    _s, recs, out = _observe(tmp_path, Rig(), seconds=0.6, commands=("k",))
    report = oa.analyse(oa.load([out]))
    assert report["frames"] > 3 and report["kickoffs_marked"] == 1
    assert report["markers"]["genuine_pair"] == 1.0 and report["markers"]["plausible_pair"] == 1.0
    assert report["detector"]["cold_inference_ms"]["n"] == 1
    assert len(report["s5_replay_grid"]) == len(oa.K_GRID) * len(oa.T_GRID) * len(oa.SPREAD_GRID)
    assert any(row["verified"] > 0 for row in report["s5_replay_grid"])
    kick = report["s4_kickoffs_at_s9_candidates"][0]
    assert kick["orientation_agrees"] is True and kick["longest_consecutive_eligible"] >= 1
    assert report["sufficiency"]["kickoffs"]["ok"] is False and report["sufficiency"]["observed_seconds"]["ok"] is False


def test_the_analysis_without_markers_never_verifies(tmp_path, sealed):
    _s, recs, out = _observe(tmp_path, Rig(refs=False), seconds=0.4)
    report = oa.analyse(oa.load([out]))
    assert report["markers"]["genuine_pair"] == 0.0
    assert all(row["verified"] == 0 and row["orientation_eligible"] == 0 for row in report["s5_replay_grid"])


# ---------------------------------------------------------------------------
# D1 - D3 regressions
# ---------------------------------------------------------------------------
def test_d3_heartbeat_must_exceed_the_tick():
    from test_orientation import S2_TEST_LIMITS

    bad = RuntimeLimits(**{**S2_TEST_LIMITS.to_dict(), "watchdog_tick_s": 0.5, "watchdog_heartbeat_limit_s": 0.5})
    assert "watchdog_heartbeat_limit_s:must_exceed_watchdog_tick_s" in bad.problems()
    assert S2_TEST_LIMITS.problems() == []


def _rig(tmp_path, **kw):
    from test_orientation import Rig as RunnerRig

    import live.safe_control as sc
    r = RunnerRig(tmp_path, checkpoint_path(tmp_path), orientation=None, **kw)
    return r, sc


def checkpoint_path(tmp_path):
    from actions.v3 import N_VEC
    from observations.v3 import OBS_V3_DIM
    from training.ppo import Adam, FactorisedCategoricalPolicy, PPOConfig, RunningNormaliser, save_checkpoint

    path = tmp_path / "ck" / "tiny.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(5)
        policy = FactorisedCategoricalPolicy(OBS_V3_DIM, tuple(N_VEC), (8,), rng)
        save_checkpoint(path, policy, Adam(policy.params, 3e-4), RunningNormaliser(OBS_V3_DIM), PPOConfig(seed=5),
                        {"iteration": 1})
    return path


@pytest.mark.parametrize("output", [
    (np.array([[2, 1, 1, 0]]), np.array([np.nan]), np.array([0.0]), np.array([0.0])),   # NaN logits
    (np.array([[2, 1, 1, 0]]), np.array([0.0]), np.array([0.0]), np.array([np.inf])),   # Inf value
    (np.array([[3, 0, 0, 0]]), None, None, None),                                        # drive head has 3 values
    (np.array([[2, 0, 1]]), None, None, None),                                           # wrong number of heads
])
def test_d2_an_invalid_policy_output_is_never_applied(tmp_path, monkeypatch, output):
    import live.safe_control as sc
    import live.policy_runner as pr

    monkeypatch.setattr(sc.Win32InputBackend, "__init__", lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    r, _sc = _rig(tmp_path, duration_s=0.3, max_frames=0)
    r.runner.policy = SimpleNamespace(obs_dim=52, act=lambda b, rng, greedy=True: output)
    applied = []
    original = sc.SafeController.apply
    monkeypatch.setattr(sc.SafeController, "apply",
                        lambda c, i: (applied.append(i is pr._RELEASE_INTENT), original(c, i))[1])
    metrics = r.runner.run()
    assert metrics.extra.get("policy_output_invalid", 0) >= 1
    assert False not in applied and r.downs() == []
    assert metrics.release_reasons.get("policy_output_invalid", 0) >= 1


def test_d1_first_ref_scale_time_is_the_first(tmp_path, monkeypatch):
    import live.safe_control as sc

    monkeypatch.setattr(sc.Win32InputBackend, "__init__", lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    r, _sc = _rig(tmp_path, max_frames=6)
    seen = []
    original = r.runner.observation_bridge.build

    def build(**kw):
        seen.append(kw["elapsed_s"])
        return original(**kw)

    r.runner.observation_bridge.build = build
    metrics = r.runner.run()
    assert metrics.ref_scale_frames >= 2
    assert metrics.first_ref_scale_at_s == pytest.approx(seen[0])
    assert metrics.first_ref_scale_at_s < seen[-1]


# ---------------------------------------------------------------------------
# F9 kickoff hotkey (read-only key state; BlueStacks keeps the focus)
# ---------------------------------------------------------------------------
def test_f9_press_edges_mark_kickoffs_and_a_held_key_counts_once(tmp_path, sealed):
    rig = Rig(read_delay=0.01)
    calls = {"n": 0}

    def hotkey():  # held at start (ignored), released, then two separate presses
        calls["n"] += 1
        n = calls["n"]
        return n <= 3 or 6 <= n <= 9 or 12 <= n <= 14

    rig.hotkey = hotkey
    summary, recs, _out = _observe(tmp_path, rig, seconds=0.6, commands=("k",))
    kicks = [r for r in recs if r["type"] == "kickoff"]
    assert summary["kickoffs"] == 3 and sorted(k["via"] for k in kicks) == ["console", "f9", "f9"]
    assert sealed.attempts == []


def test_the_f9_reader_only_reads_key_state():
    import inspect

    src = inspect.getsource(oo.f9_down)
    assert "GetAsyncKeyState" in src and "0x8000" in src
    for forbidden in ("SendInput", "keybd_event", "SetForegroundWindow", "PostMessage", "SendMessage"):
        assert forbidden not in src
