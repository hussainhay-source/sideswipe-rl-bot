"""S1 runner lifecycle tests (fake capture, vision, tracking and input only).

No BlueStacks, no real input: every dependency is injected through
``RunnerFactories`` and the real Win32 backend is guarded against construction.
"""

from __future__ import annotations

import hashlib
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

import live.policy_runner as pr  # noqa: E402
from live import safe_control as sc  # noqa: E402
from live.policy_runner import CaptureFailedError, LiveMatchConfig, LiveMatchRunner, RunnerFactories  # noqa: E402
from live.safe_control import ControlSession, KeyState, Outcome  # noqa: E402
from test_safe_controller import BS, D, KEYMAP, OTHER, SHIFT, FakeBackend  # noqa: E402

# ---------------------------------------------------------------------------
# fakes for the live pipeline
# ---------------------------------------------------------------------------
REF1 = (100.0, 200.0, 160.0, 260.0)
REF2 = (258.0, 200.0, 318.0, 260.0)
BALL_BOX = (160.0, 263.0, 240.0, 337.0)
CAR_BOX = (105.0, 365.0, 175.0, 395.0)
OPP_BOX = (225.0, 345.0, 295.0, 375.0)
OBJECTS = [SimpleNamespace(class_name=n, bbox=b) for n, b in (
    ("ref1", REF1), ("ref2", REF2), ("ball", BALL_BOX), ("car", CAR_BOX), ("car", OPP_BOX),
    ("boost_avail", (820.0, 240.0, 860.0, 280.0)), ("jump_avail", (620.0, 360.0, 700.0, 430.0)),
)]


def _center(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


class Recorder:
    """Counts every created/closed resource and lets tests inject hooks."""

    def __init__(self, backend: FakeBackend) -> None:
        self.backend = backend
        self.sources: list = []
        self.detectors: list = []
        self.trackers: list = []
        self.f10 = False
        self.read_fail_at: int | None = None
        self.detector_hooks: dict[int, object] = {}
        self.tracker_hooks: dict[int, object] = {}
        self.block_detector_at: int | None = None
        self.detector_blocked = threading.Event()
        self.detector_release = threading.Event()
        self.detector_raises: BaseException | None = None
        self.close_raises: BaseException | None = None
        self.on_source_open = None
        self.on_backend = None
        self.on_keymap = None
        self.on_detector = None
        self.on_tracker = None
        self.order: list[str] = []

    # factories ----------------------------------------------------------
    def source(self):
        rec = self

        class FakeSource:
            name = "fake_source"

            def __init__(self):
                self.opened = 0
                self.closed = 0
                self.reads = 0
                self.viewport = SimpleNamespace(window=SimpleNamespace(hwnd=BS), width=923, height=519,
                                                global_rect=(0, 0, 923, 519))
                rec.sources.append(self)

            def open(self):
                self.opened += 1
                if rec.on_source_open:
                    rec.on_source_open()

            def read(self):
                self.reads += 1
                if rec.read_fail_at is not None and self.reads >= rec.read_fail_at:
                    raise RuntimeError("PrintWindow failed (fake)")
                time.sleep(0.001)
                return SimpleNamespace(frame_index=self.reads, timestamp_s=time.perf_counter(), frame_bgr=None)

            def close(self):
                self.closed += 1
                rec.order.append("source.close")
                if rec.close_raises is not None:
                    raise rec.close_raises

        return FakeSource()

    def detector(self, device=0):
        if self.detector_raises is not None:
            raise self.detector_raises
        rec = self

        class FakeDetector:
            def __init__(self):
                self.calls = 0
                rec.detectors.append(self)

            def infer(self, packet):
                self.calls += 1
                hook = rec.detector_hooks.get(self.calls)
                if hook is not None:
                    hook()
                if rec.block_detector_at is not None and self.calls == rec.block_detector_at:
                    rec.detector_blocked.set()
                    assert rec.detector_release.wait(10), "detector was never released"
                return SimpleNamespace(objects=list(OBJECTS))

        if self.on_detector:
            self.on_detector()
        return FakeDetector()

    def tracker(self, width, height, tracker_core_path=None):
        rec = self

        class FakeTracker:
            def __init__(self):
                self.calls = 0
                rec.trackers.append(self)

            def update(self, vision):
                self.calls += 1
                hook = rec.tracker_hooks.get(self.calls)
                if hook is not None:
                    hook()

                def obj(box):
                    return SimpleNamespace(present=True, center_px=_center(box), bbox=box)

                return SimpleNamespace(ball=obj(BALL_BOX), player=obj(CAR_BOX), opponent=obj(OPP_BOX),
                                       player_opponent_same=False)

        if self.on_tracker:
            self.on_tracker()
        return FakeTracker()

    def make_backend(self):
        if self.on_backend:
            self.on_backend()
        return self.backend

    def keymap(self):
        if self.on_keymap:
            self.on_keymap()
        return KEYMAP

    def factories(self) -> RunnerFactories:
        return RunnerFactories(
            source=self.source, detector=self.detector, tracker=self.tracker,
            backend=self.make_backend, keymap=self.keymap, f10_pressed=lambda: self.f10,
            tracker_core_path="fake_tracker_core", yolo_weights="fake_weights",
        )


class StubPolicy:
    """Always drive forward with boost: the runner holds D (heading 0) + Shift."""

    obs_dim = 52

    def __init__(self):
        self.raises: BaseException | None = None

    def act(self, batch, rng, greedy=True):
        if self.raises is not None:
            raise self.raises
        return np.array([[2, 0, 1, 0]]), None, None, None


class StubNormaliser:
    def normalise(self, x):
        return x


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    from actions.v3 import N_VEC
    from observations.v3 import OBS_V3_DIM
    from training.ppo import Adam, FactorisedCategoricalPolicy, PPOConfig, RunningNormaliser, save_checkpoint

    rng = np.random.default_rng(5)
    policy = FactorisedCategoricalPolicy(OBS_V3_DIM, tuple(N_VEC), (8,), rng)
    normaliser = RunningNormaliser(OBS_V3_DIM)
    path = tmp_path_factory.mktemp("ckpt") / "tiny_v3.npz"
    save_checkpoint(path, policy, Adam(policy.params, 3e-4), normaliser, PPOConfig(seed=5), {"iteration": 1})
    return path


@pytest.fixture(autouse=True)
def _no_real_backend(monkeypatch):
    def refuse(self, *a, **k):
        raise AssertionError("the real Win32 backend must never be constructed in tests")

    monkeypatch.setattr(sc.Win32InputBackend, "__init__", refuse)


def make_runner(tmp_path, checkpoint, *, fg=BS, max_frames=4, pipeline=False, backend=None, **cfg):
    backend = backend or FakeBackend(fg=fg)
    rec = Recorder(backend)
    session = ControlSession(report_dir=tmp_path / "reports", confirm_interval_s=0.0,
                             quiescence_timeout_s=0.1, release_lock_timeout_s=0.5, report_wait_s=0.5)
    config = LiveMatchConfig(duration_s=0, max_frames=max_frames, required_ready_streak=1,
                             pipeline_capture=pipeline, **cfg)
    runner = LiveMatchRunner(checkpoint, config=config, live_input=True, session=session,
                             factories=rec.factories())
    runner.policy = StubPolicy()
    runner.normaliser = StubNormaliser()
    return runner, rec, backend, session


def run_in_thread(runner):
    box: dict = {}

    def target():
        try:
            box["metrics"] = runner.run()
        except BaseException as exc:  # noqa: BLE001
            box["exc"] = exc

    t = threading.Thread(target=target, name="gsb-runner", daemon=True)
    t.start()
    return t, box


def gsb_threads():
    return [t.name for t in threading.enumerate() if t.name.startswith("gsb-") and t.is_alive()]


def wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


# ---------------------------------------------------------------------------
# normal run, single creation, thread inventory (T11, T20)
# ---------------------------------------------------------------------------
def test_normal_run_presses_and_releases_under_policy_b(tmp_path, checkpoint):
    runner, rec, backend, session = make_runner(tmp_path, checkpoint)
    metrics = runner.run()
    assert metrics.control_applies >= 1 and not metrics.aborted
    downs = [(vk, fg) for vk, down, fg in backend.events if down]
    ups = [(vk, fg) for vk, down, fg in backend.events if not down]
    assert sorted(vk for vk, _ in downs) == sorted([D, SHIFT])
    assert sorted(vk for vk, _ in ups) == sorted([D, SHIFT])
    assert all(fg == BS for _vk, _d, fg in backend.events)
    assert metrics.extra["key_safety"]["outcome"] == Outcome.RELEASE_CONFIRMED
    assert session.snapshot().owned == ()


def test_t11_each_resource_is_created_once_and_closed_once(tmp_path, checkpoint):
    runner, rec, backend, session = make_runner(tmp_path, checkpoint, pipeline=True)
    runner.run()
    assert len(rec.sources) == 1 and rec.sources[0].opened == 1 and rec.sources[0].closed == 1
    assert len(rec.detectors) == 1 and len(rec.trackers) == 1
    assert gsb_threads() == []


def test_t11_partial_setup_failure_closes_what_was_opened(tmp_path, checkpoint):
    runner, rec, backend, session = make_runner(tmp_path, checkpoint)
    boom = RuntimeError("YOLO failed to load (fake)")
    rec.detector_raises = boom
    with pytest.raises(RuntimeError) as info:
        runner.run()
    assert info.value is boom
    assert rec.sources[0].closed == 1 and rec.trackers == []
    assert backend.send_calls == 0
    assert runner.metrics.extra["exception"]["stage"] == "setup:detector"


def test_t20_no_gsb_thread_survives_any_scenario(tmp_path, checkpoint):
    for kind in ("normal", "capture_fail", "stop"):
        runner, rec, backend, session = make_runner(tmp_path / kind, checkpoint, pipeline=True, max_frames=6)
        if kind == "capture_fail":
            rec.read_fail_at = 3
        if kind == "stop":
            rec.detector_hooks[2] = lambda s=session: s.request_stop("user_stop")
        try:
            runner.run()
        except CaptureFailedError:
            pass
        assert gsb_threads() == [], kind


# ---------------------------------------------------------------------------
# focus (T1, T8) and start-up refusals (T9/T10 at runner level)
# ---------------------------------------------------------------------------
def test_t1_focus_loss_parks_keys_then_two_confirmations_release_them(tmp_path, checkpoint):
    runner, rec, backend, session = make_runner(tmp_path, checkpoint, max_frames=20)
    rec.detector_hooks[3] = lambda: setattr(backend, "fg", OTHER)
    metrics = runner.run()
    assert metrics.aborted and metrics.abort_reason == "focus_lost"
    assert not any(not down for _vk, down, _fg in backend.events)  # no key-up while unfocused
    assert metrics.extra["key_safety"]["outcome"] == Outcome.RELEASE_PENDING
    assert {k.state for k in session.snapshot().owned} == {KeyState.PENDING}
    assert "Click the BlueStacks window" in session.status()["alert"]
    calls = backend.send_calls
    backend.fg = BS
    assert session.poll_once().outcome == Outcome.RELEASE_PENDING
    assert backend.send_calls == calls
    result = session.poll_once()
    assert result.outcome == Outcome.RELEASE_CONFIRMED
    assert backend.send_calls == calls + 1
    assert sorted(vk for vk, down, fg in backend.events[-2:] if not down and fg == BS) == sorted([D, SHIFT])
    assert session.snapshot().owned == ()


def test_t8_bluestacks_not_in_front_at_start_aborts_without_input(tmp_path, checkpoint):
    runner, rec, backend, session = make_runner(tmp_path, checkpoint, fg=OTHER)
    metrics = runner.run()
    assert metrics.aborted and metrics.abort_reason == "bluestacks_not_foreground"
    assert backend.send_calls == 0
    assert rec.detectors == [] and rec.sources[0].closed == 1


def test_t9_runner_refuses_when_a_mapped_key_is_already_down(tmp_path, checkpoint):
    runner, rec, backend, session = make_runner(tmp_path, checkpoint)
    backend.down.add(SHIFT)
    metrics = runner.run()
    assert metrics.abort_reason.startswith("mapped_key_already_down")
    assert backend.send_calls == 0 and rec.detectors == []


def test_t10_runner_refuses_an_unsafe_keymap(tmp_path, checkpoint):
    runner, rec, backend, session = make_runner(tmp_path, checkpoint)
    runner.factories.keymap = lambda: SimpleNamespace(**{**vars(KEYMAP), "jump": "Alt"})
    metrics = runner.run()
    assert metrics.abort_reason.startswith("unsafe_keymap")
    assert backend.send_calls == 0 and rec.detectors == []


# ---------------------------------------------------------------------------
# setup stops (T12)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("step", ["source_open", "backend", "keymap", "detector", "tracker"])
def test_t12_stop_at_every_setup_step_returns_cleanly(tmp_path, checkpoint, step):
    runner, rec, backend, session = make_runner(tmp_path, checkpoint)
    stop = lambda: session.request_stop("user_stop")  # noqa: E731
    setattr(rec, {"source_open": "on_source_open", "backend": "on_backend", "keymap": "on_keymap",
                  "detector": "on_detector", "tracker": "on_tracker"}[step], stop)
    metrics = runner.run()
    assert metrics.aborted and metrics.abort_reason == "stop_requested"
    assert backend.send_calls == 0
    assert rec.sources[0].closed == 1
    assert gsb_threads() == []


# ---------------------------------------------------------------------------
# exits, exceptions, capture failure (T4, T5, T6, T7)
# ---------------------------------------------------------------------------
def _exit_setup(kind, runner, rec, backend, session, monkeypatch):
    if kind == "duration":
        return None
    if kind == "stop":
        rec.detector_hooks[3] = lambda: session.request_stop("user_stop")
        return None
    if kind == "f10":
        rec.detector_hooks[3] = lambda: setattr(rec, "f10", True)
        return None
    if kind == "capture_failure":
        runner.config.pipeline_capture = True
        rec.read_fail_at = 4
        return CaptureFailedError
    exc = RuntimeError(f"injected {kind}")

    def raiser(*a, **k):
        raise exc

    if kind == "vision":
        rec.detector_hooks[3] = raiser
    elif kind == "tracking":
        rec.tracker_hooks[3] = raiser
    elif kind == "hud":
        monkeypatch.setattr(pr, "hud_from_objects", raiser)
    elif kind == "observation":
        monkeypatch.setattr(runner.observation_bridge, "build", raiser)
    elif kind == "policy":
        runner.policy.raises = exc
    elif kind == "action":
        monkeypatch.setattr(runner.action_bridge, "to_intent", raiser)
    elif kind == "control":
        rec.detector_hooks[2] = lambda: setattr(backend, "raise_on_send", exc)
        runner.policy.act = (lambda calls=[0]: (lambda batch, rng, greedy=True: (  # noqa: E731
            calls.__setitem__(0, calls[0] + 1)
            or np.array([[2 if calls[0] < 2 else 0, 0, 1, 0]]), None, None, None)))()
    return exc


EXIT_KINDS = ["duration", "stop", "f10", "capture_failure", "vision", "tracking", "hud",
              "observation", "policy", "action", "control"]


@pytest.mark.parametrize("kind", EXIT_KINDS)
def test_t5_every_exit_path_goes_through_one_cleanup_keys_first(tmp_path, checkpoint, monkeypatch, kind):
    runner, rec, backend, session = make_runner(tmp_path, checkpoint, max_frames=8)
    expected = _exit_setup(kind, runner, rec, backend, session, monkeypatch)
    calls = {"cleanup": 0}
    original_cleanup = runner._cleanup_once

    def counting_cleanup(state):
        calls["cleanup"] += 1
        return original_cleanup(state)

    runner._cleanup_once = counting_cleanup
    original_key_safety = session.key_safety

    def recording_key_safety(*a, **k):
        rec.order.append("key_safety")
        return original_key_safety(*a, **k)

    session.key_safety = recording_key_safety
    if expected is None:
        runner.run()
    elif isinstance(expected, BaseException):
        with pytest.raises(type(expected)) as info:
            runner.run()
        assert info.value is expected
    else:
        with pytest.raises(expected):
            runner.run()
    assert calls["cleanup"] == 1
    assert rec.order.index("key_safety") < rec.order.index("source.close")
    assert session.attempt_started_by == "runner_finally"
    ups = [vk for vk, down, _fg in backend.events if not down]
    assert len(ups) == len(set(ups))  # each owned key released at most once
    assert gsb_threads() == []


def test_t6_the_original_exception_and_traceback_are_preserved(tmp_path, checkpoint):
    runner, rec, backend, session = make_runner(tmp_path, checkpoint, max_frames=8)
    boom = ValueError("boom-tracking")

    def raiser():
        raise boom

    rec.tracker_hooks[3] = raiser
    rec.close_raises = OSError("close failed (fake)")
    with pytest.raises(ValueError) as info:
        runner.run()
    assert info.value is boom
    diag = runner.metrics.extra["exception"]
    assert diag["stage"] == "tracking" and diag["type"] == "ValueError"
    assert "boom-tracking" in diag["traceback"] and "raiser" in diag["traceback"]
    assert any("GSB cleanup error" in note for note in getattr(boom, "__notes__", []))
    assert runner.metrics.extra["key_safety"]["outcome"] == Outcome.RELEASE_CONFIRMED


def test_t7_capture_thread_failure_is_propagated(tmp_path, checkpoint):
    runner, rec, backend, session = make_runner(tmp_path, checkpoint, pipeline=True, max_frames=50)
    rec.read_fail_at = 5
    t0 = time.monotonic()
    with pytest.raises(CaptureFailedError) as info:
        runner.run()
    assert time.monotonic() - t0 < 3.0
    assert isinstance(info.value.__cause__, RuntimeError)
    assert "PrintWindow failed" in str(info.value.__cause__)
    assert runner.metrics.abort_reason.startswith("capture_failed")
    assert "PrintWindow failed" in runner.metrics.extra["capture_exception"]["traceback"]
    assert rec.sources[0].closed == 1 and gsb_threads() == []


def test_t4_concurrent_stop_requests_and_an_exception_clean_up_once(tmp_path, checkpoint):
    runner, rec, backend, session = make_runner(tmp_path, checkpoint, max_frames=200)
    rec.block_detector_at = 5
    boom = RuntimeError("vision exploded (fake)")
    rec.detector_hooks[5] = lambda: None
    thread, box = run_in_thread(runner)
    assert rec.detector_blocked.wait(5)
    assert sorted(backend.down) == sorted([D, SHIFT])

    def raise_on_resume():
        raise boom

    rec.detector_hooks[6] = raise_on_resume
    barrier = threading.Barrier(51)
    stoppers = [threading.Thread(target=lambda: (barrier.wait(), runner.request_stop("user_stop")))
                for _ in range(50)]
    for s in stoppers:
        s.start()
    barrier.wait()
    for s in stoppers:
        s.join(5)
    rec.detector_release.set()
    thread.join(10)
    assert not thread.is_alive()
    assert runner._cleanup_done
    ups = [vk for vk, down, _fg in backend.events if not down]
    assert sorted(ups) == sorted([D, SHIFT])  # each owned key released exactly once
    assert session.stop_reason == "user_stop"


# ---------------------------------------------------------------------------
# abandonment while the runner is blocked (T23, T24, T31, T42)
# ---------------------------------------------------------------------------
def _blocked_runner(tmp_path, checkpoint):
    runner, rec, backend, session = make_runner(tmp_path, checkpoint, max_frames=200)
    rec.block_detector_at = 4
    thread, box = run_in_thread(runner)
    assert rec.detector_blocked.wait(5)
    assert sorted(backend.down) == sorted([D, SHIFT])
    return runner, rec, backend, session, thread, box


def test_t23_close_anyway_while_the_runner_is_blocked_sends_nothing(tmp_path, checkpoint):
    runner, rec, backend, session, thread, box = _blocked_runner(tmp_path, checkpoint)
    backend.fg = OTHER  # the launcher window is in front when the user clicks
    calls = backend.send_calls
    lockout = session.request_stop("window_close")
    assert lockout.confirmed is True
    report = session.abandon("user_close_anyway")
    assert backend.send_calls == calls
    assert report.data["runner"] == {"stage": "vision", "alive": True}
    assert {(k["name"], k["state"]) for k in report.data["keys"]} == {("D", "ABANDONED"), ("SHIFT", "ABANDONED")}
    rec.detector_release.set()
    thread.join(10)
    assert not thread.is_alive() and "exc" not in box
    assert backend.send_calls == calls
    assert runner.metrics.extra["key_safety"]["outcome"] == Outcome.RELEASE_ABANDONED
    assert rec.sources[0].closed == 1
    assert len(list((tmp_path / "reports").glob("abandonment_report_*.json"))) == 1
    assert gsb_threads() == []


def test_t31_runner_resuming_after_abandonment_with_bluestacks_in_front_sends_nothing(tmp_path, checkpoint):
    runner, rec, backend, session, thread, box = _blocked_runner(tmp_path, checkpoint)
    assert backend.fg == BS
    calls = backend.send_calls
    session.abandon("user_close_anyway")
    rec.detector_release.set()
    thread.join(10)
    assert backend.send_calls == calls
    assert runner.metrics.extra["key_safety"]["outcome"] == Outcome.RELEASE_ABANDONED
    assert rec.sources[0].closed == 1 and gsb_threads() == []
    assert sorted(backend.down) == sorted([D, SHIFT])  # left held by design


def test_t24_atexit_while_the_runner_is_blocked_is_abandon_only(tmp_path, checkpoint):
    runner, rec, backend, session, thread, box = _blocked_runner(tmp_path, checkpoint)
    assert backend.fg == BS  # BlueStacks in front: still no input
    calls = backend.send_calls
    called = []
    original_key_safety = session.key_safety
    original_poll = session.poll_once
    session.key_safety = lambda *a, **k: (called.append("key_safety"), original_key_safety(*a, **k))[1]
    session.poll_once = lambda *a, **k: (called.append("poll_once"), original_poll(*a, **k))[1]
    t0 = time.monotonic()
    report = session.atexit_fallback()
    assert time.monotonic() - t0 < 1.3
    assert called == []
    assert session.abandoned and session.locked_out
    assert report.data["reason"] == "process_exit"
    assert {k["state"] for k in report.data["keys"]} == {"ABANDONED"}
    assert backend.send_calls == calls
    rec.detector_release.set()
    thread.join(10)
    assert backend.send_calls == calls
    assert runner.metrics.extra["key_safety"]["outcome"] == Outcome.RELEASE_ABANDONED


def test_t42_atexit_racing_runner_finally_and_close_anyway(tmp_path, checkpoint):
    runner, rec, backend, session = make_runner(tmp_path, checkpoint, max_frames=3)
    backend.block_send = threading.Event()
    backend.block_ups_only = True  # block the runner's key-safety release batch
    thread, box = run_in_thread(runner)
    assert backend.send_entered.wait(5)
    assert wait_until(lambda: session.attempt_state == sc.AttemptState.IN_PROGRESS)
    calls = backend.send_calls
    barrier = threading.Barrier(2)
    reports = []

    def call(fn):
        barrier.wait()
        reports.append(fn())

    racers = [threading.Thread(target=call, args=(f,)) for f in (
        lambda: session.abandon("user_close_anyway"), session.atexit_fallback)]
    for r in racers:
        r.start()
    for r in racers:
        r.join(5)
    assert len(reports) == 2 and reports[0] is reports[1] is session.report
    assert reports[0].data["quiescence_confirmed"] is False
    assert reports[0].data["inflight"]["uncertain"] is True
    waiter = sc.ControlSession.key_safety(session, wait_s=0.1, origin="probe")
    assert waiter.reason == "attempt_in_progress" and not waiter.is_safe
    backend.block_send.set()
    thread.join(10)
    assert not thread.is_alive()
    assert backend.send_calls == calls  # only the batch already executing completed
    final = runner.metrics.extra["key_safety"]
    assert final["outcome"] in (Outcome.RELEASE_CONFIRMED, Outcome.RELEASE_UNCONFIRMED)
    assert rec.sources[0].closed == 1
    assert len(list((tmp_path / "reports").glob("abandonment_report_*.json"))) == 1


# ---------------------------------------------------------------------------
# compatibility and S0 preservation (T22)
# ---------------------------------------------------------------------------
def test_runner_init_touches_no_win32_and_keeps_compat(tmp_path, checkpoint):
    runner = LiveMatchRunner(checkpoint, config=LiveMatchConfig(duration_s=1.0), live_input=False)
    assert isinstance(runner.session, ControlSession)
    assert runner.release_all().confirmed is True
    assert runner.session.stop_reason == "user_stop"


S0_HASHES = {
    "tests/test_sim_observation_fingerprint.py": "d864752b7d40969d7a80ef41a815a84fb59a4eac49f5211fad9571867af7b25d",
    "tests/baselines/sim_observation_fingerprint.json": "b2e0ad9bf6516e3cffcdb1a4bba78daabd209df9482a6030a2564e9094786ad6",  # 2026-12-10 game-rule physics (GSB-PHYSICS-PROBE.md)
    "tests/baselines/s0_test_results.json": "5e7194595427c8e733c1f63a667d0ba4840131f7e7d5ddc94e7e6bac086b8ecf",
}


@pytest.mark.parametrize("rel", sorted(S0_HASHES))
def test_t22_s0_files_are_unchanged(rel):
    assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == S0_HASHES[rel]
