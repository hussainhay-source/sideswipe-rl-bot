"""S2 runner-integration tests (fake capture, vision, tracking and input only).

A ``ManualClock`` drives every timestamp: frames are stamped by the fake
source, delays are simulated by advancing the clock inside fake components.
All thresholds are explicit TEST values, never approved operational values.
The real Win32 backend is guarded against construction.
"""

from __future__ import annotations

import io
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
from live import runtime_guard as rg  # noqa: E402
from live import safe_control as sc  # noqa: E402
from live.policy_runner import CaptureFailedError, LiveMatchConfig, LiveMatchRunner, RunnerFactories  # noqa: E402
from live.runtime_guard import ManualClock, RuntimeLimits  # noqa: E402
from live.safe_control import ControlSession, Outcome  # noqa: E402
from test_safe_controller import BS, D, KEYMAP, OTHER, SHIFT, FakeBackend  # noqa: E402

TEST_LIMITS = dict(
    max_decision_frame_age_s=0.15, max_frame_gap_s=0.15, max_future_timestamp_s=0.01,
    freshness_escalation_s=1.0, capture_stall_s=0.25, capture_dead_s=2.0, loop_stage_limit_s=1.0,
    max_predicted_frames=2, max_time_since_measured_s=0.2, require_confirmed_ball=True,
    min_confirmed_hits=2, sustained_loss_s=3.0, metrics_window=50, watchdog_tick_s=0.002,
    watchdog_heartbeat_limit_s=1e6,
)
FRAME_DT = 0.033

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


def wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.002)
    return False


def gsb_threads():
    return [t.name for t in threading.enumerate() if t.name.startswith("gsb-") and t.is_alive()]


_HARNESSES: list = []


class Harness:
    """Fake live pipeline driven by a manual clock."""

    def __init__(self, tmp_path, checkpoint, *, limits=None, pipeline=False, fg=BS, max_frames=6,
                 watchdog=None, backend_none=False, live_input=True, clock_override=None, source_none=False):
        _HARNESSES.append(self)
        self.clock = ManualClock(1000.0)
        self.backend = FakeBackend(fg=fg)
        self.pipeline = pipeline
        self.read_hooks: dict[int, object] = {}
        self.detector_hooks: dict[int, object] = {}
        self.tracker_hooks: dict[int, object] = {}
        self.track_states: dict[int, dict] = {}
        self.read_block_at: int | None = None
        self.read_released = threading.Event()
        self.read_blocked = threading.Event()
        self.detector_block_at: int | None = None
        self.detector_blocked = threading.Event()
        self.detector_released = threading.Event()
        self.read_fail_at: int | None = None
        self.on_detector_factory = None
        self.sources: list = []
        self.frames: list = []
        self.apply_log: list = []
        self.session = ControlSession(report_dir=tmp_path / "reports", confirm_interval_s=0.0,
                                      quiescence_timeout_s=0.1, release_lock_timeout_s=0.5,
                                      report_wait_s=0.5)
        rl = None if limits is False else RuntimeLimits(**{**TEST_LIMITS, **(limits or {})})
        config = LiveMatchConfig(duration_s=0, max_frames=max_frames, required_ready_streak=1,
                                 pipeline_capture=pipeline, runtime_limits=rl)
        factories = RunnerFactories(
            source=None if source_none else self.make_source,
            detector=self.make_detector, tracker=self.make_tracker,
            backend=None if backend_none else (lambda: self.backend),
            keymap=lambda: KEYMAP, f10_pressed=lambda: False,
            clock=clock_override if clock_override is not None else self.clock,
            tracker_core_path="fake", yolo_weights="fake", watchdog=watchdog,
        )
        self.runner = LiveMatchRunner(checkpoint, config=config, live_input=live_input,
                                      session=self.session, factories=factories)
        self.runner.policy = StubPolicy()
        self.runner.normaliser = SimpleNamespace(normalise=lambda x: x)

    # -- fakes --------------------------------------------------------------
    def make_source(self):
        h = self

        class FakeSource:
            name = "fake_source"

            def __init__(self):
                self.reads = 0
                self.closed = 0
                self.viewport = SimpleNamespace(window=SimpleNamespace(hwnd=BS), width=923, height=519,
                                                global_rect=(0, 0, 923, 519))
                h.sources.append(self)

            def open(self):
                pass

            def read(self):
                self.reads += 1
                n = self.reads
                if h.read_fail_at is not None and n >= h.read_fail_at:
                    raise RuntimeError("PrintWindow failed (fake)")
                if h.read_block_at is not None and n == h.read_block_at:
                    h.read_blocked.set()
                    assert h.read_released.wait(10), "read never released"
                if h.pipeline:
                    time.sleep(0.001)
                    h.clock.advance(1e-6)  # strictly increasing, negligible age
                else:
                    h.clock.advance(FRAME_DT)
                pkt = SimpleNamespace(frame_index=n, timestamp_s=h.clock(), frame_bgr=None)
                hook = h.read_hooks.get(n)
                if hook is not None:
                    pkt = hook(pkt) or pkt
                h.frames.append(pkt)
                return pkt

            def close(self):
                self.closed += 1

        return FakeSource()

    def make_detector(self, device=0):
        h = self
        if h.on_detector_factory:
            h.on_detector_factory()

        class FakeDetector:
            calls = 0

            def infer(self, packet):
                FakeDetector.calls += 1
                n = FakeDetector.calls
                if h.detector_block_at is not None and n == h.detector_block_at:
                    h.detector_blocked.set()
                    assert h.detector_released.wait(10), "detector never released"
                hook = h.detector_hooks.get(n)
                if hook is not None:
                    hook()
                return SimpleNamespace(objects=list(OBJECTS))

        return FakeDetector()

    def make_tracker(self, width, height, tracker_core_path=None):
        h = self

        class FakeTracker:
            calls = 0

            def update(self, vision):
                FakeTracker.calls += 1
                n = FakeTracker.calls
                hook = h.tracker_hooks.get(n)
                if hook is not None:
                    hook()
                st = h.track_states.get(n, {})

                def obj(box, role, track_id):
                    status, age, hits, tid, present = st.get(role, ("measured", 0, 5, track_id, True))
                    return SimpleNamespace(present=present, center_px=_center(box), bbox=box, status=status,
                                           age_frames=age, hits=hits, track_id=tid)

                return SimpleNamespace(ball=obj(BALL_BOX, "ball", 1), player=obj(CAR_BOX, "player", 2),
                                       opponent=obj(OPP_BOX, "opponent", 3), player_opponent_same=False)

        return FakeTracker()

    # -- helpers --------------------------------------------------------------
    def spy_apply(self):
        original = sc.SafeController.apply
        h = self

        def spy(controller, intent):
            guard = h.runner._runtime
            tripped = bool(guard is not None and guard.recorder.tripped)
            result = original(controller, intent)
            h.apply_log.append((tripped, intent is pr._RELEASE_INTENT, result))
            return result

        return spy

    def applied_after_trip(self):
        """Control intents applied while the latch was set (must be empty).

        S1 releases also go through ``apply(_RELEASE_INTENT)``; after a trip the
        session is locked out, so every such release must have been refused.
        """
        after = [e for e in self.apply_log if e[0]]
        assert all(result == sc.ApplyResult.REFUSED_LOCKED for _t, release, result in after if release), after
        return [e for e in after if not e[1]]

    def run(self):
        return self.runner.run()

    def run_in_thread(self):
        box: dict = {}

        def target():
            try:
                box["metrics"] = self.runner.run()
            except BaseException as exc:  # noqa: BLE001
                box["exc"] = exc

        t = threading.Thread(target=target, name="gsb-runner", daemon=True)
        t.start()
        return t, box

    @property
    def guard(self):
        return self.runner._runtime


class StubPolicy:
    obs_dim = 52

    def __init__(self):
        self.hook = None

    def act(self, batch, rng, greedy=True):
        if self.hook is not None:
            self.hook()
        return np.array([[2, 0, 1, 0]]), None, None, None


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    from actions.v3 import N_VEC
    from observations.v3 import OBS_V3_DIM
    from training.ppo import Adam, FactorisedCategoricalPolicy, PPOConfig, RunningNormaliser, save_checkpoint

    rng = np.random.default_rng(5)
    policy = FactorisedCategoricalPolicy(OBS_V3_DIM, tuple(N_VEC), (8,), rng)
    path = tmp_path_factory.mktemp("ckpt") / "tiny_v3.npz"
    save_checkpoint(path, policy, Adam(policy.params, 3e-4), RunningNormaliser(OBS_V3_DIM), PPOConfig(seed=5),
                    {"iteration": 1})
    return path


@pytest.fixture(autouse=True)
def _guards(monkeypatch):
    def refuse(self, *a, **k):
        raise AssertionError("the real Win32 backend must never be constructed in tests")

    monkeypatch.setattr(sc.Win32InputBackend, "__init__", refuse)
    monkeypatch.setattr(sys, "stderr", io.StringIO())  # fault reports are text only; keep output quiet
    yield
    # Teardown: a failed assertion must not leave a blocked fake (and its
    # threads) behind for the next test.
    while _HARNESSES:
        h = _HARNESSES.pop()
        h.read_released.set()
        h.detector_released.set()
    wait_until(lambda: gsb_threads() == [], timeout=10)


# ---------------------------------------------------------------------------
# fail closed on missing / invalid limits, clock contract
# ---------------------------------------------------------------------------
def test_real_input_without_approved_limits_is_refused(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, limits=False, backend_none=True)
    metrics = h.run()
    assert metrics.aborted and metrics.abort_reason == "runtime_limits_not_approved"
    assert metrics.extra["runtime_limits_missing"] == list(rg.REQUIRED_LIMITS)
    assert h.sources == [] and h.session.locked_out


def test_fake_backend_without_limits_keeps_s1_behaviour(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, limits=False)
    metrics = h.run()
    assert h.runner._runtime is None and not metrics.aborted and metrics.control_applies >= 1


def test_invalid_limits_are_refused(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, limits={"capture_dead_s": None, "metrics_window": 0})
    metrics = h.run()
    assert metrics.abort_reason == "runtime_limits_invalid"
    assert "capture_dead_s:not_approved" in metrics.extra["runtime_limits_problems"]
    assert "metrics_window:must_be_a_positive_integer" in metrics.extra["runtime_limits_problems"]
    assert h.backend.send_calls == 0 and h.sources == []


def test_clock_contract_with_the_real_source_is_enforced(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, source_none=True)
    metrics = h.run()
    assert metrics.abort_reason == "clock_contract_violation"
    assert h.backend.send_calls == 0


# ---------------------------------------------------------------------------
# normal guarded run, metrics, cleanup order, observation timestamps
# ---------------------------------------------------------------------------
def test_guarded_run_controls_and_releases_under_policy_b(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, max_frames=6)
    metrics = h.run()
    assert not metrics.aborted and metrics.control_applies == 6
    assert sorted(vk for vk, down, _fg in h.backend.events if down) == sorted([D, SHIFT])
    assert metrics.extra["key_safety"]["outcome"] == Outcome.RELEASE_CONFIRMED
    assert len(metrics.decision_age_ms) == 6 and len(metrics.frame_gap_ms) >= 5
    assert all(age >= 0 for age in metrics.decision_age_ms)
    summary = metrics.extra["runtime_guard"]
    assert summary["tripped"] is False and summary["watchdog_stopped"] is True
    assert metrics.to_dict()["runtime_reliability"]["decision_age_ms"]["max"] >= 0
    assert gsb_threads() == []


def test_metrics_storage_is_bounded(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, limits={"metrics_window": 4}, max_frames=12)
    metrics = h.run()
    for name in pr._BOUNDED_METRIC_FIELDS:
        values = getattr(metrics, name)
        assert getattr(values, "maxlen", None) == 4, name
        assert len(values) <= 4, name
    assert metrics.control_applies == 12


def test_cleanup_stops_the_watchdog_before_key_safety(tmp_path, checkpoint, monkeypatch):
    h = Harness(tmp_path, checkpoint)
    order = []
    original_shutdown = rg.RuntimeGuardState.shutdown

    def shutdown(self, join_timeout):
        order.append("watchdog_shutdown")
        return original_shutdown(self, join_timeout)

    monkeypatch.setattr(rg.RuntimeGuardState, "shutdown", shutdown)
    original_key_safety = h.session.key_safety
    h.session.key_safety = lambda *a, **k: (order.append("key_safety"), original_key_safety(*a, **k))[1]
    h.run()
    assert order == ["watchdog_shutdown", "key_safety"]
    assert gsb_threads() == []


def test_observation_timing_uses_frame_timestamps(tmp_path, checkpoint, monkeypatch):
    h = Harness(tmp_path, checkpoint, max_frames=5)
    seen = []
    original_build = h.runner.observation_bridge.build

    def build(**kw):
        seen.append((kw["now_s"], kw["elapsed_s"]))
        return original_build(**kw)

    monkeypatch.setattr(h.runner.observation_bridge, "build", build)
    h.detector_hooks = {n: (lambda: h.clock.advance(0.02)) for n in range(1, 10)}  # processing delay
    h.run()
    stamps = [p.timestamp_s for p in h.frames][: len(seen)]
    assert [s[0] for s in seen] == stamps  # capture time, not processing time
    assert all(b > a for a, b in zip(stamps, stamps[1:]))
    assert all(elapsed >= 0.0 for _now, elapsed in seen)


# ---------------------------------------------------------------------------
# freshness at dequeue and at the decision point
# ---------------------------------------------------------------------------
def _aged(seconds):
    def hook(pkt):
        h_clock = hook.clock
        h_clock.advance(seconds)
        return pkt
    return hook


def test_a_stale_frame_is_dropped_without_control(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, max_frames=4)
    hook = _aged(0.5)
    hook.clock = h.clock
    h.read_hooks[2] = hook
    metrics = h.run()
    assert metrics.stale_frames_dropped == 1
    # frame 3 follows the hole left by the dropped frame: rejected for frame_gap
    assert metrics.decision_rejections == {"frame_gap": 1}
    assert metrics.control_applies == 4 and len(h.frames) == 6
    assert metrics.release_reasons.get("frame_stale") == 1


@pytest.mark.parametrize("kind, counter", [
    ("nan", "invalid_timestamp_frames"),
    ("future", "future_timestamp_frames"),
    ("out_of_order", "out_of_order_frames"),
])
def test_invalid_timestamps_are_rejected_without_control(tmp_path, checkpoint, kind, counter):
    h = Harness(tmp_path, checkpoint, max_frames=4)

    def hook(pkt):
        if kind == "nan":
            return SimpleNamespace(frame_index=pkt.frame_index, timestamp_s=float("nan"), frame_bgr=None)
        if kind == "future":
            return SimpleNamespace(frame_index=pkt.frame_index, timestamp_s=pkt.timestamp_s + 1.0, frame_bgr=None)
        return SimpleNamespace(frame_index=pkt.frame_index, timestamp_s=pkt.timestamp_s - 0.5, frame_bgr=None)

    h.read_hooks[3] = hook
    metrics = h.run()
    assert getattr(metrics, counter) == 1
    assert metrics.control_applies == 4 and len(h.frames) == 5


@pytest.mark.parametrize("where", ["vision", "tracking", "policy"])
def test_processing_delay_rejects_the_decision(tmp_path, checkpoint, where):
    h = Harness(tmp_path, checkpoint, max_frames=3)
    delay = lambda: h.clock.advance(0.2)  # noqa: E731
    if where == "vision":
        h.detector_hooks[2] = delay
    elif where == "tracking":
        h.tracker_hooks[2] = delay
    else:
        calls = {"n": 0}

        def policy_hook():
            calls["n"] += 1
            if calls["n"] == 2:
                delay()

        h.runner.policy.hook = policy_hook
    metrics = h.run()
    # frame 2 is too old when decided; in synchronous capture the delay also
    # opens a gap before frame 3, which is rejected for frame_gap
    assert metrics.decision_rejections == {"stale": 1, "frame_gap": 1}
    assert metrics.control_applies == 3 and len(h.frames) == 5


def test_a_frame_gap_rejects_the_decision(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, max_frames=3)
    h.read_hooks[3] = lambda pkt: None
    original = h.make_source

    def gap_source():
        src = original()
        read = src.read

        def read_with_gap():
            if src.reads == 2:
                h.clock.advance(0.2)  # the 3rd frame arrives 0.233 s after the 2nd
            return read()

        src.read = read_with_gap
        return src

    h.runner.factories.source = gap_source
    metrics = h.run()
    assert metrics.decision_rejections == {"frame_gap": 1}
    assert metrics.control_applies == 3


def test_sustained_stale_decisions_trip_and_stop_all_control(tmp_path, checkpoint, monkeypatch):
    h = Harness(tmp_path, checkpoint, max_frames=50)
    monkeypatch.setattr(sc.SafeController, "apply", h.spy_apply())
    h.detector_hooks = {n: (lambda: h.clock.advance(0.2)) for n in range(3, 200)}
    metrics = h.run()
    assert metrics.aborted and metrics.abort_reason == "runtime:stale_decisions_sustained"
    assert h.guard.recorder.tripped and h.session.locked_out
    assert h.session.stop_reason == "runtime:stale_decisions_sustained"
    assert h.applied_after_trip() == []  # no apply while the latch was set
    assert metrics.control_applies == 2


def test_sustained_stale_frames_trip(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, max_frames=50)

    def make_stale(pkt):
        h.clock.advance(0.5)
        return pkt

    h.read_hooks = {n: make_stale for n in range(2, 200)}
    metrics = h.run()
    assert metrics.abort_reason == "runtime:stale_frames_sustained"
    assert metrics.control_applies == 1


# ---------------------------------------------------------------------------
# tracking reliability
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("state, reason", [
    (("predicted", 3, 5, 1, True), "ball_predicted_too_many_frames"),
    (("measured", 0, 1, 1, True), "ball_unconfirmed"),
    (("predicted", 1, 5, 7, True), "ball_predicted_without_measurement"),
])
def test_unreliable_tracks_take_the_vision_loss_path(tmp_path, checkpoint, state, reason):
    h = Harness(tmp_path, checkpoint, max_frames=3)
    h.track_states[2] = {"ball": state}
    metrics = h.run()
    assert metrics.tracking_rejections == {reason: 1}
    assert metrics.control_applies == 3 and metrics.vision_loss_frames == 1


def test_a_short_prediction_after_a_measurement_is_accepted(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, max_frames=3)
    h.track_states[2] = {"ball": ("predicted", 1, 5, 1, True)}
    metrics = h.run()
    assert metrics.tracking_rejections == {} and metrics.control_applies == 3


def test_a_prediction_too_long_after_the_measurement_is_rejected(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, max_frames=3)
    h.track_states[2] = {"player": ("predicted", 1, 5, 2, True)}
    h.detector_hooks[2] = lambda: None
    h.read_hooks[2] = lambda pkt: None
    original = h.make_source

    def slow_source():
        src = original()
        read = src.read

        def read_late():
            if src.reads == 1:
                h.clock.advance(0.1)  # 0.133 s since the measurement: still inside 0.2
            return read()

        src.read = read_late
        return src

    h.runner.factories.source = slow_source
    h.track_states[3] = {"player": ("predicted", 2, 5, 2, True)}
    h.tracker_hooks[3] = lambda: h.clock.advance(0.0)
    metrics = h.run()
    # frame 2 predicted 0.133 s after the measurement: accepted; frame 3 0.166 s: accepted
    assert metrics.tracking_rejections == {}
    h2 = Harness(tmp_path / "late", checkpoint, max_frames=2)
    h2.track_states[2] = {"player": ("predicted", 1, 5, 2, True)}

    def late_hook(pkt):
        h2.clock.advance(0.0)
        return pkt

    h2.read_hooks[2] = late_hook
    original2 = h2.make_source

    def late_source():
        src = original2()
        read = src.read

        def read_late():
            if src.reads == 1:
                h2.clock.advance(0.3)  # measurement 0.333 s old by frame 2 (gap also > limit)
            return read()

        src.read = read_late
        return src

    h2.runner.factories.source = late_source
    metrics2 = h2.run()
    assert metrics2.tracking_rejections == {"player_measurement_too_old": 1}


def test_sustained_tracking_loss_ends_the_run(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, max_frames=500)
    for n in range(2, 500):
        h.track_states[n] = {"ball": ("measured", 0, 5, 1, False)}
    metrics = h.run()
    assert metrics.aborted and metrics.abort_reason == "vision_lost_sustained"
    assert h.session.stop_reason == "vision_lost_sustained"
    assert metrics.control_applies == 1
    assert not h.guard.recorder.tripped  # a controlled stop, not a fault


# ---------------------------------------------------------------------------
# capture stalls, failures, blocked reads
# ---------------------------------------------------------------------------
def test_capture_stall_releases_then_capture_dead_trips(tmp_path, checkpoint, monkeypatch):
    h = Harness(tmp_path, checkpoint, pipeline=True, max_frames=500)
    monkeypatch.setattr(sc.SafeController, "apply", h.spy_apply())
    h.read_block_at = 4
    thread, box = h.run_in_thread()
    assert h.read_blocked.wait(5)
    assert wait_until(lambda: h.runner.metrics.control_applies >= 3 and h.guard.heartbeats.stage == "capture")
    time.sleep(0.1)  # the runner has computed its wait deadline
    downs_before = sum(1 for _vk, down, _fg in h.backend.events if down)
    h.clock.advance(0.3)
    assert wait_until(lambda: h.runner.metrics.capture_stall_releases == 1)
    h.clock.advance(2.0)
    assert wait_until(lambda: h.guard is not None and h.guard.recorder.tripped)
    h.read_released.set()
    thread.join(10)
    metrics = box["metrics"]
    kind = h.guard.recorder.first_fault.kind
    assert kind in ("capture_dead", "capture_read_blocked")
    assert metrics.abort_reason.endswith(kind)
    assert sum(1 for _vk, down, _fg in h.backend.events if down) == downs_before
    assert h.applied_after_trip() == []
    assert gsb_threads() == []


def test_capture_thread_crash_is_still_propagated(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, pipeline=True, max_frames=500)
    h.read_fail_at = 4
    with pytest.raises(CaptureFailedError):
        h.run()
    assert gsb_threads() == []


def test_synchronous_capture_failure_is_propagated(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, pipeline=False, max_frames=500)
    h.read_fail_at = 3
    with pytest.raises(CaptureFailedError) as info:
        h.run()
    assert "PrintWindow failed" in str(info.value.__cause__)


def test_a_blocked_synchronous_read_trips_the_watchdog(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, pipeline=False, max_frames=500)
    h.read_block_at = 3
    thread, box = h.run_in_thread()
    assert h.read_blocked.wait(5)
    calls = h.backend.send_calls
    h.clock.advance(2.5)
    assert wait_until(lambda: h.guard.recorder.tripped)
    assert h.guard.recorder.reason == "watchdog:capture_read_blocked"
    assert h.backend.send_calls == calls
    h.read_released.set()
    thread.join(10)
    assert box["metrics"].abort_reason == "watchdog:capture_read_blocked"


# ---------------------------------------------------------------------------
# watchdog: runner stall (W-A), health, start failure, setup monitoring
# ---------------------------------------------------------------------------
def _spy_session(session, names=("poll_once", "key_safety", "abandon", "atexit_fallback")):
    calls = []
    for name in names:
        original = getattr(session, name)

        def wrapper(*a, _name=name, _original=original, **k):
            calls.append((_name, threading.current_thread().name))
            return _original(*a, **k)

        setattr(session, name, wrapper)
    return calls


def _blocked_and_tripped(h):
    h.detector_block_at = 4
    thread, box = h.run_in_thread()
    assert h.detector_blocked.wait(5)
    assert sorted(h.backend.down) == sorted([D, SHIFT])
    calls_before = h.backend.send_calls
    h.clock.advance(1.5)
    assert wait_until(lambda: h.guard.recorder.tripped)
    return thread, box, calls_before


def test_runner_stall_is_w_a_alert_only(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, max_frames=500)
    spied = _spy_session(h.session)
    thread, box, calls_before = _blocked_and_tripped(h)
    assert h.guard.recorder.reason == "watchdog:runner_stall"
    assert h.session.locked_out and h.session.stop_reason == "watchdog:runner_stall"
    assert h.backend.send_calls == calls_before  # nothing sent or released by the watchdog
    assert [k.name for k in h.session.snapshot().owned] == ["SHIFT", "D"] or \
        sorted(k.name for k in h.session.snapshot().owned) == ["D", "SHIFT"]
    assert spied == []
    h.detector_released.set()
    thread.join(10)
    metrics = box["metrics"]
    assert metrics.abort_reason == "watchdog:runner_stall"
    # the resumed runner's S1 cleanup releases the keys under Policy B
    assert metrics.extra["key_safety"]["outcome"] == Outcome.RELEASE_CONFIRMED
    assert [c for c in spied if c[1] == "gsb-watchdog"] == []
    assert sum(1 for _vk, down, _fg in h.backend.events if not down) == 2
    assert gsb_threads() == []


def test_user_paths_still_work_while_the_runner_is_unresponsive(tmp_path, checkpoint):
    # Wait: GUI poll_once releases under Policy B
    h = Harness(tmp_path / "wait", checkpoint, max_frames=500)
    thread, box, calls_before = _blocked_and_tripped(h)
    h.session.poll_once()
    assert h.session.poll_once().outcome == Outcome.RELEASE_CONFIRMED
    assert all(fg == BS for _vk, _down, fg in h.backend.events)
    h.detector_released.set()
    thread.join(10)
    assert box["metrics"].extra["key_safety"]["outcome"] == Outcome.NO_KEYS_OWNED
    # Close anyway: zero events even with BlueStacks in front
    h2 = Harness(tmp_path / "anyway", checkpoint, max_frames=500)
    thread2, box2, calls_before2 = _blocked_and_tripped(h2)
    h2.session.abandon("user_close_anyway")
    h2.detector_released.set()
    thread2.join(10)
    assert h2.backend.send_calls == calls_before2
    assert box2["metrics"].extra["key_safety"]["outcome"] == Outcome.RELEASE_ABANDONED


def test_concurrent_trip_close_anyway_and_atexit(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, max_frames=500)
    thread, box, calls_before = _blocked_and_tripped(h)
    barrier = threading.Barrier(2)
    reports = []

    def call(fn):
        barrier.wait()
        reports.append(fn())

    racers = [threading.Thread(target=call, args=(f,)) for f in (
        lambda: h.session.abandon("user_close_anyway"), h.session.atexit_fallback)]
    for r in racers:
        r.start()
    for r in racers:
        r.join(5)
    assert reports[0] is reports[1]
    h.detector_released.set()
    thread.join(10)
    assert h.backend.send_calls == calls_before
    assert len(list((tmp_path / "reports").glob("abandonment_report_*.json"))) == 1
    assert gsb_threads() == []


class _FakeWatchdog:
    """Starts, ticks once, then stops ticking (or dies)."""

    def __init__(self, recorder, heartbeats, limits, clock, flags, *, dead_after=None):
        self.heartbeats = heartbeats
        self.clock = clock
        self.checks = 0
        self.dead_after = dead_after

    def start(self):
        self.heartbeats.watchdog_tick_t = self.clock()

    def alive(self):
        self.checks += 1
        return self.dead_after is None or self.checks <= self.dead_after

    def stop(self, timeout):
        return True


@pytest.mark.parametrize("mode, reason", [("stale", "watchdog_heartbeat_stale"), ("dead", "watchdog_dead")])
def test_watchdog_failure_makes_the_runner_fail_closed(tmp_path, checkpoint, monkeypatch, mode, reason):
    factory = (lambda *a: _FakeWatchdog(*a)) if mode == "stale" else (lambda *a: _FakeWatchdog(*a, dead_after=4))
    h = Harness(tmp_path, checkpoint, max_frames=500, watchdog=factory,
                limits={"watchdog_heartbeat_limit_s": 0.1})
    monkeypatch.setattr(sc.SafeController, "apply", h.spy_apply())
    metrics = h.run()
    assert metrics.abort_reason == "runtime:watchdog_failed"
    assert h.guard.recorder.first_fault.detail == reason
    assert h.applied_after_trip() == [] and h.session.locked_out


def test_watchdog_start_failure_aborts_before_any_input(tmp_path, checkpoint):
    def failing(*_a):
        raise RuntimeError("cannot start")

    h = Harness(tmp_path, checkpoint, watchdog=failing)
    metrics = h.run()
    assert metrics.abort_reason.startswith("watchdog_start_failed")
    assert h.backend.send_calls == 0


def test_setup_is_monitored_without_a_timeout_by_default(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, max_frames=2)

    def slow_yolo():
        h.clock.advance(600.0)
        assert wait_until(lambda: h.guard.watchdog.ticks >= 3)

    h.on_detector_factory = slow_yolo
    metrics = h.run()
    assert not metrics.aborted and metrics.control_applies == 2
    assert metrics.extra["runtime_guard"]["progress"]["setup"]["stage"] == "setup:detector"
    assert metrics.extra["runtime_guard"]["tripped"] is False


def test_an_approved_setup_limit_trips_without_input(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, limits={"setup_stage_limit_s": 5.0})

    def slow_yolo():
        h.clock.advance(10.0)
        assert wait_until(lambda: h.guard.recorder.tripped)

    h.on_detector_factory = slow_yolo
    metrics = h.run()
    assert metrics.abort_reason == "watchdog:setup_stall"
    assert h.backend.send_calls == 0


def test_a_runner_that_resumes_after_a_trip_exits_through_s1_cleanup(tmp_path, checkpoint, monkeypatch):
    h = Harness(tmp_path, checkpoint, max_frames=500)
    monkeypatch.setattr(sc.SafeController, "apply", h.spy_apply())
    h.detector_hooks[3] = lambda: h.guard.critical("injected_fault", "test")
    metrics = h.run()
    assert metrics.abort_reason == "runtime:injected_fault"
    assert h.applied_after_trip() == []
    assert metrics.extra["key_safety"]["outcome"] == Outcome.RELEASE_CONFIRMED
    assert sum(1 for _vk, down, _fg in h.backend.events if not down) == 2


@pytest.mark.parametrize("fault", ["runner_stall", "capture_dead", "stale_frames_sustained", "watchdog_failed"])
def test_no_apply_after_any_critical_fault(tmp_path, checkpoint, monkeypatch, fault):
    h = Harness(tmp_path, checkpoint, max_frames=500)
    monkeypatch.setattr(sc.SafeController, "apply", h.spy_apply())
    h.detector_hooks[3] = lambda: h.guard.recorder.trip("watchdog", rg.Fault(fault, True, "test", h.clock()))
    metrics = h.run()
    assert metrics.abort_reason == f"watchdog:{fault}"
    assert h.applied_after_trip() == []
    assert h.guard.recorder.latch.is_set() and h.session.locked_out


def test_stage_heartbeats_advance_with_the_loop(tmp_path, checkpoint):
    h = Harness(tmp_path, checkpoint, max_frames=3)
    h.run()
    assert h.guard.heartbeats.stage_seq > 10
