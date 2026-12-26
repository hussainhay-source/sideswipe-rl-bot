"""S1 tests for live/safe_control.py (fake backend only).

The real Win32 backend is never constructed here: an autouse fixture makes its
constructor raise.  These tests prove the control *logic*; they do not prove
real Windows timing (see the SendInput focus race in live/safe_control.py).
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import live.policy_runner  # noqa: E402,F401  (puts bluestacks-connection on sys.path)
from live import safe_control as sc  # noqa: E402
from live.safe_control import (  # noqa: E402
    ApplyResult,
    ControlSession,
    KeyAlreadyDownError,
    KeyState,
    Outcome,
    SafeController,
    UnsafeKeymapError,
    closing_decision,
    is_safe_result,
    wait_for_release,
)

BS = 1001
OTHER = 2002
W, A, S, D, SPACE, SHIFT = 0x57, 0x41, 0x53, 0x44, 0x20, 0x10
KEYMAP = SimpleNamespace(move_up="W", move_down="S", move_left="A", move_right="D",
                         jump="Space", boost="Shift")


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------
class FakeBackend:
    """Records every delivered event with the window that was in front."""

    def __init__(self, fg: int = BS, alive: bool = True) -> None:
        self.fg = fg
        self.alive = alive
        self.down: set[int] = set()
        self.events: list[tuple[int, bool, int]] = []
        self.send_calls = 0
        self.insert_limit: int | None = None
        self.stuck: set[int] = set()
        self.block_send: threading.Event | None = None
        self.block_ups_only = False
        self.send_entered = threading.Event()
        self.flip_on_send: int | None = None
        self.raise_on_send: BaseException | None = None

    def send(self, events):
        self.send_calls += 1
        has_up = any(not e.down for e in events)
        if self.block_send is not None and (not self.block_ups_only or has_up):
            self.send_entered.set()
            assert self.block_send.wait(10), "test block was never released"
        else:
            self.send_entered.set()
        if self.raise_on_send is not None:
            raise self.raise_on_send
        if self.flip_on_send is not None:
            self.fg = self.flip_on_send
        n = len(events) if self.insert_limit is None else min(self.insert_limit, len(events))
        for e in list(events)[:n]:
            self.events.append((e.vk, e.down, self.fg))
            if e.down:
                self.down.add(e.vk)
            elif e.vk not in self.stuck:
                self.down.discard(e.vk)
        return n

    def foreground(self) -> int:
        return self.fg

    def window_exists(self, hwnd: int) -> bool:
        return self.alive

    def async_down(self, vk: int) -> bool:
        return vk in self.down


def intent(steer=0.0, move_y=0.0, jump=False, boost=False):
    return SimpleNamespace(steer=steer, move_y=move_y, jump=jump, boost=boost, release_all=False)


HOLD_W_SHIFT = intent(move_y=1.0, boost=True)


def make(tmp_path, *, fg=BS, lock_factory=threading.Lock, **session_kw):
    kw = dict(report_dir=tmp_path / "reports", confirm_interval_s=0.0, quiescence_timeout_s=0.1,
              release_lock_timeout_s=0.3, report_wait_s=0.5, lock_factory=lock_factory)
    kw.update(session_kw)
    session = ControlSession(**kw)
    backend = FakeBackend(fg=fg)
    controller = SafeController(session, backend, BS, KEYMAP, live_input=True)
    session.attach_controller(controller)
    return session, backend, controller


def held(session):
    return sorted(k.name for k in session.snapshot().owned)


def report_files(tmp_path):
    d = tmp_path / "reports"
    return sorted(d.glob("abandonment_report_*.json")) if d.exists() else []


@pytest.fixture(autouse=True)
def _no_real_backend(monkeypatch):
    def refuse(self, *a, **k):
        raise AssertionError("the real Win32 backend must never be constructed in tests")

    monkeypatch.setattr(sc.Win32InputBackend, "__init__", refuse)


# ---------------------------------------------------------------------------
# start-up refusals (T9, T10)
# ---------------------------------------------------------------------------
def test_t9_a_mapped_key_already_down_refuses_to_start(tmp_path):
    session = ControlSession(report_dir=tmp_path)
    backend = FakeBackend()
    backend.down.add(SHIFT)
    with pytest.raises(KeyAlreadyDownError):
        SafeController(session, backend, BS, KEYMAP, live_input=True)
    assert backend.send_calls == 0


@pytest.mark.parametrize("bad", ["Alt", "Ctrl", "Win", "Esc", "Enter", "Tab", "F", ""])
def test_t10_a_disallowed_key_in_the_keymap_refuses_to_start(tmp_path, bad):
    keymap = SimpleNamespace(**{**vars(KEYMAP), "boost": bad})
    backend = FakeBackend()
    with pytest.raises(UnsafeKeymapError):
        SafeController(ControlSession(report_dir=tmp_path), backend, BS, keymap, live_input=True)
    assert backend.send_calls == 0


# ---------------------------------------------------------------------------
# Policy B ordering and focus (T2, T3, T17, T26)
# ---------------------------------------------------------------------------
def test_t2_randomized_sequences_never_send_while_another_app_is_in_front(tmp_path):
    for seed in range(200):
        rng = random.Random(seed)
        session, backend, controller = make(tmp_path / str(seed))
        abandoned_at = None
        key_safety_used = False
        for _ in range(30):
            op = rng.random()
            if op < 0.45:
                controller.apply(intent(steer=rng.choice([-1, 0, 1]), move_y=rng.choice([-1, 0, 1]),
                                        jump=rng.random() < 0.3, boost=rng.random() < 0.5))
            elif op < 0.65:
                backend.fg = rng.choice([BS, OTHER])
            elif op < 0.72:
                session.request_stop("random_stop")
            elif op < 0.85:
                session.poll_once()
            elif op < 0.9 and not key_safety_used:
                key_safety_used = True
                session.key_safety(wait_s=0.1)
            elif op < 0.95 and abandoned_at is None:
                session.abandon("random_abandon")
                abandoned_at = len(backend.events)
        assert all(fg == BS for _vk, _down, fg in backend.events), f"seed {seed}"
        if abandoned_at is not None:
            assert len(backend.events) == abandoned_at, f"seed {seed}: input after abandonment"


def test_t3_a_focus_change_inside_the_send_gap_is_logged_and_locks_out(tmp_path):
    session, backend, controller = make(tmp_path)
    backend.flip_on_send = OTHER
    assert controller.apply(intent(move_y=1.0)) == ApplyResult.MISDELIVERY
    backend.flip_on_send = None
    assert backend.events == [(W, True, OTHER)]  # the documented, undetectable-in-advance race
    snap = session.snapshot()
    assert "possible_misdelivery" in snap.warnings
    assert [k.state for k in snap.owned] == [KeyState.UNCERTAIN]
    assert session.locked_out
    backend.fg = BS
    assert controller.apply(intent(steer=1.0)) == ApplyResult.REFUSED_LOCKED
    assert len(backend.events) == 1


def _trigger_pre_send(session, backend, controller):
    backend.fg = OTHER
    assert controller.apply(intent(steer=1.0)) == ApplyResult.REFUSED_NOT_FOREGROUND
    backend.fg = BS


def _trigger_post_send(session, backend, controller):
    backend.flip_on_send = OTHER
    controller.apply(intent(steer=1.0))
    backend.flip_on_send = None
    backend.fg = BS


def _trigger_release_request(session, backend, controller):
    session.poll_once()


def _trigger_stop(session, backend, controller):
    session.request_stop("user_stop")


def _trigger_abandon(session, backend, controller):
    session.abandon("user_close_anyway")


@pytest.mark.parametrize("trigger", [_trigger_pre_send, _trigger_post_send, _trigger_release_request,
                                     _trigger_stop, _trigger_abandon])
def test_t17_no_key_down_is_attempted_after_any_lockout_trigger(tmp_path, trigger):
    session, backend, controller = make(tmp_path)
    assert controller.apply(intent(move_y=1.0)) == ApplyResult.APPLIED
    trigger(session, backend, controller)
    downs_before = sum(1 for _vk, down, _fg in backend.events if down)
    calls_before = backend.send_calls
    for i in range(10):
        result = controller.apply(intent(steer=(-1) ** i, jump=True, boost=True))
        assert result in (ApplyResult.REFUSED_LOCKED, ApplyResult.REFUSED_ABANDONED)
    assert sum(1 for _vk, down, _fg in backend.events if down) == downs_before
    assert backend.send_calls == calls_before


def test_t26_a_controller_attached_after_stop_is_born_locked(tmp_path):
    session = ControlSession(report_dir=tmp_path)
    status = session.status()
    assert status["controller_attached"] is False and status["owned_keys"] == []
    session.request_stop("stop_during_setup")
    backend = FakeBackend()
    controller = SafeController(session, backend, BS, KEYMAP, live_input=True)
    session.attach_controller(controller)
    assert controller.apply(HOLD_W_SHIFT) == ApplyResult.REFUSED_LOCKED
    assert backend.send_calls == 0


def test_dry_run_never_sends(tmp_path):
    session = ControlSession(report_dir=tmp_path)
    backend = FakeBackend()
    controller = SafeController(session, backend, BS, KEYMAP, live_input=False)
    session.attach_controller(controller)
    assert controller.apply(HOLD_W_SHIFT) == ApplyResult.DRY_RUN
    assert backend.send_calls == 0
    assert session.key_safety().outcome == Outcome.NO_KEYS_OWNED


# ---------------------------------------------------------------------------
# release outcomes (T13, T14/T34, T33, T35, T36, T37, T38)
# ---------------------------------------------------------------------------
def test_t13_orphaned_keys_are_reported_and_nothing_is_sent(tmp_path):
    session, backend, controller = make(tmp_path)
    controller.apply(HOLD_W_SHIFT)
    calls = backend.send_calls
    backend.alive = False
    r = session.poll_once()
    assert r.outcome == Outcome.RELEASE_UNCONFIRMED and r.reason == "orphaned"
    assert {k.state for k in session.snapshot().owned} == {KeyState.ORPHANED}
    assert "BlueStacks closed" in session.status()["alert"]
    backend.alive = True  # a re-appearing window never resurrects an orphan
    backend.fg = BS
    for _ in range(3):
        assert session.poll_once().reason == "orphaned"
    assert backend.send_calls == calls
    assert not is_safe_result(r)


def test_t14_t34_verification_failure_gives_one_retry_and_is_never_safe(tmp_path):
    session, backend, controller = make(tmp_path)
    controller.apply(intent(boost=True))
    backend.stuck.add(SHIFT)
    calls = backend.send_calls
    r = session.key_safety(wait_s=1)
    assert r.outcome == Outcome.RELEASE_UNCONFIRMED and r.reason == "verification_failed"
    assert backend.send_calls == calls + 1
    assert [(k.name, k.state) for k in session.snapshot().owned] == [("SHIFT", KeyState.UNVERIFIED)]
    assert session.key_safety_finished.is_set()
    assert session.poll_once().outcome == Outcome.RELEASE_PENDING  # first confirmation
    retry = session.poll_once()  # second confirmation -> the single retry
    assert retry.outcome == Outcome.RELEASE_UNCONFIRMED and retry.reason == "verification_failed"
    assert backend.send_calls == calls + 2
    for _ in range(5):
        again = session.poll_once()
        assert not is_safe_result(again)
    assert backend.send_calls == calls + 2  # no repeated sends


def test_t33_lock_timeout_is_reported_unconfirmed(tmp_path):
    session, backend, controller = make(tmp_path)
    controller.apply(intent(move_y=1.0))
    backend.block_send = threading.Event()
    worker = threading.Thread(target=controller.apply, args=(intent(move_y=1.0, steer=1.0),))
    worker.start()
    assert backend.send_entered.wait(2)
    t0 = time.monotonic()
    r = session.key_safety(wait_s=0.1)
    assert time.monotonic() - t0 < 1.5
    assert r.outcome == Outcome.RELEASE_UNCONFIRMED and r.reason == "lock_timeout"
    assert session.key_safety_finished.is_set() and not r.is_safe
    backend.block_send.set()
    worker.join(5)


def test_t35_partial_release_is_unconfirmed(tmp_path):
    session, backend, controller = make(tmp_path)
    controller.apply(HOLD_W_SHIFT)
    backend.insert_limit = 1
    r = session.key_safety(wait_s=1)
    assert r.outcome == Outcome.RELEASE_UNCONFIRMED and r.reason == "partial_insert"
    assert r.keys_released_verified == ("SHIFT",)
    assert [(k.name, k.state) for k in session.snapshot().owned] == [("W", KeyState.PENDING)]


def test_t36_concurrent_callers_receive_a_truthful_outcome(tmp_path):
    session, backend, controller = make(tmp_path)
    controller.apply(intent(move_y=1.0))
    backend.block_send = threading.Event()
    owner_result = {}
    owner = threading.Thread(target=lambda: owner_result.setdefault("r", session.key_safety(wait_s=2)))
    owner.start()
    assert backend.send_entered.wait(2)
    waiter = session.key_safety(wait_s=0.2, origin="atexit_probe")
    assert waiter.outcome == Outcome.RELEASE_UNCONFIRMED
    assert waiter.reason == "attempt_in_progress" and waiter.is_final is False
    assert not session.key_safety_finished.is_set()
    backend.block_send.set()
    owner.join(5)
    assert owner_result["r"].outcome == Outcome.RELEASE_CONFIRMED
    assert session.key_safety(wait_s=0.1) is owner_result["r"]


def test_t36_finished_does_not_mean_released(tmp_path):
    session, backend, controller = make(tmp_path)
    controller.apply(intent(move_y=1.0))
    backend.stuck.add(W)
    r = session.key_safety(wait_s=1)
    assert session.key_safety_finished.is_set()
    assert r.outcome == Outcome.RELEASE_UNCONFIRMED and not is_safe_result(r)


def test_t37_outcome_boundaries(tmp_path):
    # BlueStacks not in front -> pending, nothing sent
    session, backend, controller = make(tmp_path / "a")
    controller.apply(intent(move_y=1.0))
    backend.fg = OTHER
    calls = backend.send_calls
    r = session.key_safety(wait_s=1)
    assert r.outcome == Outcome.RELEASE_PENDING and backend.send_calls == calls
    # nothing pressed -> no keys owned
    session2, backend2, _c2 = make(tmp_path / "b")
    assert session2.key_safety(wait_s=1).outcome == Outcome.NO_KEYS_OWNED
    assert backend2.send_calls == 0
    # a key-down still in flight -> never NO_KEYS_OWNED
    session3, backend3, controller3 = make(tmp_path / "c")
    backend3.block_send = threading.Event()
    worker = threading.Thread(target=controller3.apply, args=(intent(move_y=1.0),))
    worker.start()
    assert backend3.send_entered.wait(2)
    assert session3.snapshot().inflight is not None
    r3 = session3.key_safety(wait_s=0.1)
    assert r3.outcome == Outcome.RELEASE_UNCONFIRMED
    backend3.block_send.set()
    worker.join(5)


def test_t38_misdelivery_during_release_is_confirmed_with_a_warning(tmp_path):
    session, backend, controller = make(tmp_path)
    controller.apply(intent(move_y=1.0))
    backend.flip_on_send = OTHER
    r = session.key_safety(wait_s=1)
    assert r.outcome == Outcome.RELEASE_CONFIRMED
    assert "possible_misdelivery" in r.warnings
    assert backend.events[-1] == (W, False, OTHER)


def test_policy_b_release_needs_two_confirmations(tmp_path):
    session, backend, controller = make(tmp_path)
    controller.apply(HOLD_W_SHIFT)
    backend.fg = OTHER
    calls = backend.send_calls
    assert session.poll_once().outcome == Outcome.RELEASE_PENDING
    backend.fg = BS
    first = session.poll_once()
    assert first.outcome == Outcome.RELEASE_PENDING and first.reason == "awaiting_foreground_confirmation"
    assert backend.send_calls == calls
    second = session.poll_once()
    assert second.outcome == Outcome.RELEASE_CONFIRMED
    assert backend.send_calls == calls + 1
    assert backend.events[-2:] == [(SHIFT, False, BS), (W, False, BS)]
    assert session.snapshot().owned == ()


# ---------------------------------------------------------------------------
# lockout under a blocked send (T25), snapshots (T27), lock order (T29)
# ---------------------------------------------------------------------------
def test_t25_stop_during_a_blocked_send_is_unconfirmed_then_locks(tmp_path):
    session, backend, controller = make(tmp_path)
    backend.block_send = threading.Event()
    worker = threading.Thread(target=controller.apply, args=(intent(move_y=1.0),))
    worker.start()
    assert backend.send_entered.wait(2)
    t0 = time.monotonic()
    lockout = session.request_stop("user_stop")
    assert time.monotonic() - t0 < 0.5
    assert lockout.confirmed is False
    backend.block_send.set()
    worker.join(5)
    downs = sum(1 for _vk, down, _fg in backend.events if down)
    assert controller.apply(intent(steer=1.0)) == ApplyResult.REFUSED_LOCKED
    assert sum(1 for _vk, down, _fg in backend.events if down) == downs
    assert session.request_stop("again").confirmed is True


def test_t27_snapshots_stay_consistent_under_load(tmp_path):
    session, backend, controller = make(tmp_path)
    stop = threading.Event()
    errors = []

    def writer():
        i = 0
        while not stop.is_set():
            controller.apply(intent(move_y=1.0) if i % 2 else intent(steer=-1.0, boost=True))
            i += 1

    t = threading.Thread(target=writer)
    t.start()
    last = -1
    deadline = time.monotonic() + 0.3
    while time.monotonic() < deadline:
        try:
            snap = session.snapshot()
            assert snap.version >= last
            last = snap.version
            assert all(isinstance(k, sc.KeyRecord) for k in snap.keys)
            session.status()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)
    stop.set()
    t.join(5)
    assert not errors and last > 0


class _RecordingLock:
    registry: list = []
    held = threading.local()
    violations: list = []

    def __init__(self):
        self._lock = threading.Lock()
        self.index = len(_RecordingLock.registry)
        _RecordingLock.registry.append(self)

    def _held(self):
        if not hasattr(_RecordingLock.held, "s"):
            _RecordingLock.held.s = []
        return _RecordingLock.held.s

    def acquire(self, blocking=True, timeout=-1):
        if self.index == 1 and 0 in self._held():  # waiting for L2 while holding L1
            _RecordingLock.violations.append("L2 acquired while holding L1")
        if self.index == 0 and 1 in self._held():  # taking L1 from code holding L2
            _RecordingLock.violations.append("L1 acquired while holding L2")
        got = self._lock.acquire(blocking, timeout) if timeout != -1 else self._lock.acquire(blocking)
        if got:
            self._held().append(self.index)
        return got

    def release(self):
        self._held().remove(self.index)
        self._lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


def test_t29_l1_is_never_held_while_waiting_for_l2(tmp_path):
    _RecordingLock.registry = []
    _RecordingLock.violations = []
    session, backend, controller = make(tmp_path, lock_factory=_RecordingLock)
    assert session._l1.index == 0 and controller._l2.index == 1
    controller.apply(HOLD_W_SHIFT)
    session.request_stop("stop")
    session.key_safety(wait_s=0.5)
    session.poll_once()
    session.status()
    session.abandon("user_close_anyway")
    session.atexit_fallback()
    assert _RecordingLock.violations == []


# ---------------------------------------------------------------------------
# abandonment sends nothing (T30, T32, T40, T41, T43, T44)
# ---------------------------------------------------------------------------
def test_t30_close_anyway_with_bluestacks_in_front_sends_zero_events(tmp_path):
    session, backend, controller = make(tmp_path)
    controller.apply(HOLD_W_SHIFT)
    assert backend.fg == BS
    calls = backend.send_calls
    report = session.abandon("user_close_anyway")
    assert backend.send_calls == calls
    assert session.abandoned and session.locked_out
    assert {(k["name"], k["state"]) for k in report.data["keys"]} == {("W", "ABANDONED"), ("SHIFT", "ABANDONED")}
    assert report.data["input_sent_by_abandon"] is False
    assert session.key_safety(wait_s=0.5).outcome == Outcome.RELEASE_ABANDONED
    assert session.poll_once().outcome == Outcome.RELEASE_ABANDONED
    assert session.atexit_fallback() is report
    assert controller.apply(intent(steer=1.0)) == ApplyResult.REFUSED_ABANDONED
    assert backend.send_calls == calls
    assert {W, SHIFT} <= backend.down  # left held by design (R15)


def test_t32_abandon_during_a_wait_poll_inflight_keyup(tmp_path):
    session, backend, controller = make(tmp_path)
    controller.apply(intent(move_y=1.0))
    session.poll_once()  # first confirmation
    backend.block_send = threading.Event()
    worker = threading.Thread(target=session.poll_once)
    worker.start()
    assert backend.send_entered.wait(2)
    calls = backend.send_calls
    t0 = time.monotonic()
    report = session.abandon("user_close_anyway")
    assert time.monotonic() - t0 < 1.0
    assert report.data["quiescence_confirmed"] is False
    assert report.data["inflight"]["keys_up"] == ["W"] and report.data["inflight"]["uncertain"] is True
    assert [k["state"] for k in report.data["keys"]] == ["UNCERTAIN"]
    backend.block_send.set()
    worker.join(5)
    assert backend.send_calls == calls  # the batch already executing finished; nothing new
    for _ in range(3):
        session.poll_once()
        controller.apply(intent(move_y=1.0))
    assert backend.send_calls == calls


def test_t40_report_is_written_once_under_racing_callers(tmp_path):
    session, backend, controller = make(tmp_path)
    controller.apply(HOLD_W_SHIFT)
    calls = backend.send_calls
    barrier = threading.Barrier(3)
    results = []

    def call(fn):
        barrier.wait()
        results.append(fn())

    threads = [threading.Thread(target=call, args=(f,)) for f in (
        lambda: session.abandon("user_close_anyway"),
        lambda: session.abandon("cli_interrupt"),
        session.atexit_fallback,
    )]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert len(results) == 3
    assert all(r is session.report for r in results)
    assert len(report_files(tmp_path)) == 1
    assert backend.send_calls == calls


def test_t41_atexit_with_an_inflight_keyup_batch_reports_uncertain(tmp_path):
    session, backend, controller = make(tmp_path)
    controller.apply(HOLD_W_SHIFT)
    session.poll_once()
    backend.block_send = threading.Event()
    worker = threading.Thread(target=session.poll_once)
    worker.start()
    assert backend.send_entered.wait(2)
    calls = backend.send_calls
    called = []
    session.key_safety = lambda *a, **k: called.append("key_safety")  # type: ignore[method-assign]
    session.poll_once = lambda *a, **k: called.append("poll_once")  # type: ignore[method-assign]
    t0 = time.monotonic()
    report = session.atexit_fallback()
    assert time.monotonic() - t0 < 1.3
    assert called == []
    assert session.abandoned and session.locked_out
    assert report.data["reason"] == "process_exit"
    assert report.data["quiescence_confirmed"] is False
    assert sorted(report.data["inflight"]["keys_up"]) == ["SHIFT", "W"]
    assert {k["state"] for k in report.data["keys"]} == {"UNCERTAIN"}
    assert backend.send_calls == calls
    backend.block_send.set()
    worker.join(5)
    assert backend.send_calls == calls


def test_t43_repeated_atexit_and_post_abandon_calls(tmp_path):
    session, backend, controller = make(tmp_path)
    controller.apply(HOLD_W_SHIFT)
    calls = backend.send_calls
    first = session.atexit_fallback()
    assert session.atexit_fallback() is first
    assert session.abandon("user_close_anyway") is first
    assert first.data["reason"] == "process_exit"
    assert len(report_files(tmp_path)) == 1
    assert backend.send_calls == calls


ALLOWED_REPORT_KEYS = {
    "schema", "session_id", "created_utc", "session_elapsed_s", "reason", "lockout_confirmed",
    "quiescence_confirmed", "input_sent_by_abandon", "keys", "inflight", "snapshot_version",
    "last_key_safety_result", "runner", "bluestacks_foreground", "recovery_instructions", "software",
}
ALLOWED_KEY_FIELDS = {"name", "vk", "state", "prior_state", "pressed_at_s", "last_event", "possible_misdelivery"}
FORBIDDEN_WORDS = ("title", "process", "image", "frame", "pixel", "screenshot", "video", "base64", "png", "jpg")


def _walk(value, path="$"):
    if isinstance(value, dict):
        for k, v in value.items():
            assert isinstance(k, str)
            assert not any(word in k.lower() for word in FORBIDDEN_WORDS), f"forbidden field {path}.{k}"
            yield from _walk(v, f"{path}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from _walk(v, f"{path}[{i}]")
    else:
        assert value is None or isinstance(value, (str, int, float, bool)), f"{path}: {type(value)}"
        yield path, value


def test_t44_report_contains_diagnostic_metadata_only(tmp_path):
    session, backend, controller = make(tmp_path)
    controller.apply(HOLD_W_SHIFT)
    session.poll_once()
    backend.block_send = threading.Event()
    worker = threading.Thread(target=session.poll_once)
    worker.start()
    assert backend.send_entered.wait(2)
    report = session.abandon("user_close_anyway")
    backend.block_send.set()
    worker.join(5)
    files = report_files(tmp_path)
    assert len(files) == 1 and str(files[0]) == report.path
    raw = files[0].read_bytes()
    assert len(raw) < 64 * 1024
    data = json.loads(raw.decode("utf-8"))
    assert set(data) <= ALLOWED_REPORT_KEYS
    for key in data["keys"]:
        assert set(key) <= ALLOWED_KEY_FIELDS
    assert set(data["runner"]) == {"stage", "alive"}
    for path, value in _walk(data):
        if isinstance(value, str) and not path.endswith("recovery_instructions"):
            assert len(value) < 200, path
    assert data["bluestacks_foreground"] in (True, False, None)


# ---------------------------------------------------------------------------
# entry-point helpers (T18, T19, T39) and parity/static (T15, T16)
# ---------------------------------------------------------------------------
def _status(**kw):
    base = {"runner_alive": False, "owned_keys": [], "orphaned_keys": [], "inflight": None}
    base.update(kw)
    return base


def test_t18_gui_closing_decisions():
    assert closing_decision(_status(runner_alive=True), waited_s=1) == "wait_runner"
    assert closing_decision(_status(), waited_s=0) == "close_now"
    assert closing_decision(_status(owned_keys=["W"]), waited_s=0) == "ask_user"
    assert closing_decision(_status(runner_alive=True, owned_keys=["W"]), waited_s=11) == "ask_user_runner_stuck"
    assert closing_decision(_status(owned_keys=["W"], orphaned_keys=["W"]), waited_s=0) == "orphaned"
    assert closing_decision(_status(inflight={"keys_down": ["W"], "keys_up": []}), waited_s=0) != "close_now"


def test_t18_gui_wait_then_close_and_close_anyway_send_nothing_elsewhere(tmp_path):
    # Wait: the GUI's Tk timer calls poll_once(); it closes only on a confirmed release
    session, backend, controller = make(tmp_path / "wait")
    controller.apply(HOLD_W_SHIFT)
    backend.fg = OTHER
    session.request_stop("window_close")
    assert closing_decision(session.status(), waited_s=0) == "ask_user"
    outcomes = [session.poll_once().outcome for _ in range(3)]
    assert Outcome.RELEASE_CONFIRMED not in outcomes
    assert all(fg == BS for _vk, _d, fg in backend.events)
    backend.fg = BS
    session.poll_once()
    assert session.poll_once().outcome == Outcome.RELEASE_CONFIRMED
    assert closing_decision(session.status(), waited_s=0) == "close_now"
    # Close anyway: abandon, zero sends even with BlueStacks in front
    session2, backend2, controller2 = make(tmp_path / "anyway")
    controller2.apply(HOLD_W_SHIFT)
    calls = backend2.send_calls
    session2.abandon("user_close_anyway")
    assert backend2.send_calls == calls


def test_t19_cli_wait_for_release_paths(tmp_path):
    lines: list[str] = []
    # released
    session, backend, controller = make(tmp_path / "r")
    controller.apply(HOLD_W_SHIFT)
    assert wait_for_release(session, poll_interval_s=0, out=lines.append, sleep=lambda s: None) == "released"
    # Ctrl+C -> abandoned, zero sends
    session, backend, controller = make(tmp_path / "i")
    controller.apply(HOLD_W_SHIFT)
    backend.fg = OTHER
    calls = backend.send_calls

    def interrupt(_s):
        raise KeyboardInterrupt

    assert wait_for_release(session, out=lines.append, sleep=interrupt) == "abandoned_interrupt"
    assert session.abandoned and backend.send_calls == calls and len(report_files(tmp_path / "i")) == 1
    # orphaned
    session, backend, controller = make(tmp_path / "o")
    controller.apply(HOLD_W_SHIFT)
    backend.alive = False
    calls = backend.send_calls
    assert wait_for_release(session, out=lines.append, sleep=lambda s: None) == "orphaned"
    assert backend.send_calls == calls
    # timeout
    session, backend, controller = make(tmp_path / "t")
    controller.apply(HOLD_W_SHIFT)
    backend.fg = OTHER
    calls = backend.send_calls
    ticks = iter(range(100))
    assert wait_for_release(session, timeout_s=5, out=lines.append, sleep=lambda s: None,
                            clock=lambda: float(next(ticks))) == "abandoned_timeout"
    assert backend.send_calls == calls and session.abandoned


def test_t39_only_safe_outcomes_are_reported_as_safe():
    for outcome in (Outcome.NO_KEYS_OWNED, Outcome.RELEASE_CONFIRMED):
        assert is_safe_result(sc.KeySafetyResult(outcome, "x", "FINISHED", True, 0))
    for outcome in (Outcome.RELEASE_PENDING, Outcome.RELEASE_UNCONFIRMED, Outcome.RELEASE_ABANDONED):
        assert not is_safe_result(sc.KeySafetyResult(outcome, "x", "FINISHED", True, 0))
    assert not is_safe_result(None)
    assert sc.EXIT_ABANDONED == 5 and sc.EXIT_ORPHANED == 6


def test_t15_same_key_sets_as_the_bluestacks_controller():
    from bsc.controller import BlueStacksKeymap, KeyboardMappingController

    from actions.v3 import ACTION_MEANINGS
    from live.bridge import ActionBridge

    keymap = BlueStacksKeymap(scheme_name="test", move_up="W", move_down="S", move_left="A",
                              move_right="D", jump="Space", boost="Shift", emote="", reset="",
                              source_path="test")
    reference = KeyboardMappingController(window_hwnd=BS, keymap=keymap, allow_live_input=False)
    roles = sc.resolve_keymap(keymap)
    bridge = ActionBridge()
    checked = 0
    for action in ACTION_MEANINGS:
        for heading in (0.0, 0.5, 1.5707963267948966, 3.141592653589793, -2.0):
            for jump_held in (False, True):
                intent_obj, _diag = bridge.to_intent(action, heading, jump_held, False)
                assert set(sc.desired_vks(intent_obj, roles)) == set(reference._desired_keys(intent_obj))
                checked += 1
    assert checked == 600


S1_RUNTIME_FILES = ("live/safe_control.py", "live/policy_runner.py", "live/launcher.py", "live/run_live_match.py")
BANNED = ("force_foreground", "emergency_release", "SetForegroundWindow", "AttachThreadInput",
          "BringWindowToTop", "keybd_event")


@pytest.mark.parametrize("rel", S1_RUNTIME_FILES)
def test_t16_no_focus_forcing_code_in_the_s1_runtime_files(rel):
    text = (ROOT / rel).read_text(encoding="utf-8")
    for token in BANNED:
        assert token not in text, f"{rel} references {token}"


def test_real_backend_is_guarded():
    with pytest.raises(AssertionError, match="never be constructed"):
        sc.Win32InputBackend()
