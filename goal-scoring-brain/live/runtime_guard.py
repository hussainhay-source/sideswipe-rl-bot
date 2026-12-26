"""Runtime reliability guard for the GSB live runner (S2, W-A only).

What this module does
---------------------
* ``RuntimeLimits`` - every threshold is explicit.  **No value has a default.**
  The proposed values in the S2 plan are *not* approved operational values;
  the runner refuses to enable real input until a complete, approved set of
  limits is supplied (fail closed).
* ``FreshnessGate`` - validates frame timestamps (finite, ordered, not in the
  future), measures frame age when a frame is dequeued and again at the
  decision point, and measures the gap between consecutive processed frames.
* ``TrackingGate`` - distinguishes MEASURED from PREDICTED tracks, limits how
  long a prediction may stand in for a detection (frames and time since the
  last measurement) and can require confirmed ball tracks.
* ``Heartbeats`` + ``evaluate()`` - a pure, deterministic fault classifier.
* ``RuntimeWatchdog`` - a daemon thread that calls ``evaluate()``.

W-A ONLY - what the watchdog may do
-----------------------------------
On a critical fault the watchdog (and the runner, for faults it detects
itself) may only: call ``session.request_stop("watchdog:<kind>")``, record the
first critical fault with its diagnostics, and report it (runner log, stderr,
metrics).  It never calls ``poll_once()``, ``key_safety()`` or ``abandon()``,
never calls a ``SafeController`` method, never sends or releases input, never
changes the foreground window, never restarts/resumes anything and never
clears the S1 lockout.  A tripped latch is permanent.

ACCEPTED LIMITATION (W-A)
-------------------------
If the runner thread hangs permanently, keys it holds stay held until the
user intervenes (GUI Wait / Close anyway, or pressing the keys physically).
If the runner resumes, its existing S1 cleanup (key safety, Policy B) runs.
Python cannot kill a hung thread.  Capture open, backend creation and keymap
loading happen before the watchdog starts and are not monitored.
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
from dataclasses import dataclass, fields
from typing import Any, Callable, Optional

# ---------------------------------------------------------------------------
# limits
# ---------------------------------------------------------------------------
#: limits that must be approved before real input can be enabled
REQUIRED_LIMITS: tuple[str, ...] = (
    "max_decision_frame_age_s",
    "max_frame_gap_s",
    "max_future_timestamp_s",
    "freshness_escalation_s",
    "capture_stall_s",
    "capture_dead_s",
    "loop_stage_limit_s",
    "max_predicted_frames",
    "max_time_since_measured_s",
    "require_confirmed_ball",
    "min_confirmed_hits",
    "sustained_loss_s",
    "metrics_window",
    "watchdog_tick_s",
    "watchdog_heartbeat_limit_s",
)
#: optional monitoring (``None`` keeps it monitor-only / disabled)
OPTIONAL_LIMITS: tuple[str, ...] = ("setup_stage_limit_s",)


@dataclass(frozen=True)
class RuntimeLimits:
    """All runtime thresholds.  Every field defaults to ``None`` = not approved."""

    max_decision_frame_age_s: Optional[float] = None
    max_frame_gap_s: Optional[float] = None
    max_future_timestamp_s: Optional[float] = None
    freshness_escalation_s: Optional[float] = None
    capture_stall_s: Optional[float] = None
    capture_dead_s: Optional[float] = None
    loop_stage_limit_s: Optional[float] = None
    max_predicted_frames: Optional[int] = None
    max_time_since_measured_s: Optional[float] = None
    require_confirmed_ball: Optional[bool] = None
    min_confirmed_hits: Optional[int] = None
    sustained_loss_s: Optional[float] = None
    metrics_window: Optional[int] = None
    watchdog_tick_s: Optional[float] = None
    watchdog_heartbeat_limit_s: Optional[float] = None
    setup_stage_limit_s: Optional[float] = None

    def missing(self) -> list[str]:
        return [name for name in REQUIRED_LIMITS if getattr(self, name) is None]

    def problems(self) -> list[str]:
        """Missing or invalid values.  An empty list means the set is usable."""
        out = [f"{name}:not_approved" for name in self.missing()]
        for f in fields(self):
            value = getattr(self, f.name)
            if value is None:
                continue
            if f.name == "require_confirmed_ball":
                if not isinstance(value, bool):
                    out.append(f"{f.name}:not_bool")
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                out.append(f"{f.name}:not_a_finite_number")
                continue
            if f.name in ("max_predicted_frames",):
                if value < 0 or int(value) != value:
                    out.append(f"{f.name}:must_be_a_non_negative_integer")
            elif f.name in ("min_confirmed_hits", "metrics_window"):
                if value < 1 or int(value) != value:
                    out.append(f"{f.name}:must_be_a_positive_integer")
            elif f.name == "max_future_timestamp_s":
                if value < 0:
                    out.append(f"{f.name}:must_not_be_negative")
            elif value <= 0:
                out.append(f"{f.name}:must_be_positive")
        if not out and self.capture_dead_s is not None and self.capture_stall_s is not None:
            if self.capture_dead_s < self.capture_stall_s:
                out.append("capture_dead_s:must_not_be_below_capture_stall_s")
        if not out and self.watchdog_heartbeat_limit_s <= self.watchdog_tick_s:
            # final: a heartbeat limit at or below the tick period would report a
            # healthy watchdog as failed (internally inconsistent set)
            out.append("watchdog_heartbeat_limit_s:must_exceed_watchdog_tick_s")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


# ---------------------------------------------------------------------------
# faults and the permanent latch
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Fault:
    kind: str
    critical: bool
    detail: str = ""
    at_s: float = 0.0


class FaultRecorder:
    """Records the first critical fault, sets the permanent latch and requests
    the S1 safe stop.  This is the complete W-A action set."""

    def __init__(self, session: Any, *, log: Optional[Callable[[str], None]] = None,
                 report_stream: Any = None) -> None:
        self.session = session
        self.latch = threading.Event()
        self._lock = threading.Lock()
        self.first_fault: Optional[Fault] = None
        self.first_source: Optional[str] = None
        self.critical_counts: dict[str, int] = {}
        self.soft_counts: dict[str, int] = {}
        self.progress: dict[str, Any] = {}
        self._log = log
        self._stream = report_stream if report_stream is not None else sys.stderr

    @property
    def tripped(self) -> bool:
        return self.latch.is_set()

    @property
    def reason(self) -> Optional[str]:
        f = self.first_fault
        return None if f is None else f"{self.first_source}:{f.kind}"

    def note_soft(self, fault: Fault) -> None:
        with self._lock:
            self.soft_counts[fault.kind] = self.soft_counts.get(fault.kind, 0) + 1

    def trip(self, source: str, fault: Fault) -> bool:
        """Latch (permanently), record, report, request the S1 safe stop.
        Returns True for the first critical fault."""
        with self._lock:
            self.critical_counts[fault.kind] = self.critical_counts.get(fault.kind, 0) + 1
            first = self.first_fault is None
            if first:
                self.first_fault = fault
                self.first_source = source
        if not first:
            self.latch.set()
            return False
        try:
            # The only interaction with the S1 control system.  It sets the S1
            # stop + lockout flags before anything else, so the latch below is
            # never observed set while the session is still accepting input.
            self.session.request_stop(f"{source}:{fault.kind}")
        finally:
            self.latch.set()
            self._report(source, fault)
        return True

    def _report(self, source: str, fault: Fault) -> None:
        payload = {"source": source, "kind": fault.kind, "detail": fault.detail,
                   "at_s": round(float(fault.at_s), 6)}
        line = "GSB RUNTIME FAULT " + json.dumps(payload, ensure_ascii=False)
        if self._log is not None:
            try:
                self._log(line)
            except Exception:  # noqa: BLE001
                pass
        try:
            self._stream.write(line + "\n")
            self._stream.flush()
        except Exception:  # noqa: BLE001
            pass

    def summary(self) -> dict[str, Any]:
        f = self.first_fault
        return {
            "tripped": self.tripped,
            "first_fault": None if f is None else {
                "source": self.first_source, "kind": f.kind, "detail": f.detail,
                "at_s": round(float(f.at_s), 6)},
            "critical_counts": dict(self.critical_counts),
            "soft_counts": dict(self.soft_counts),
            "progress": dict(self.progress),
        }


# ---------------------------------------------------------------------------
# freshness
# ---------------------------------------------------------------------------
class Verdict:
    OK = "ok"
    STALE = "stale"
    INVALID_TIMESTAMP = "invalid_timestamp"
    OUT_OF_ORDER = "out_of_order"
    FUTURE = "future_timestamp"
    GAP = "frame_gap"


class FailureStreak:
    """Time since the first failure of an uninterrupted failure streak."""

    def __init__(self) -> None:
        self.since: Optional[float] = None

    def fail(self, now: float, limit: float) -> bool:
        if self.since is None:
            self.since = now
        return (now - self.since) >= limit

    def clear(self) -> None:
        self.since = None


def _timestamp(packet: Any) -> Optional[float]:
    value = getattr(packet, "timestamp_s", None)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


class FreshnessGate:
    """Frame timestamp validation, dequeue age, decision age and frame gaps."""

    def __init__(self, limits: RuntimeLimits) -> None:
        self.limits = limits
        self.last_ts: Optional[float] = None
        self.last_index: Optional[int] = None
        self.dequeue_streak = FailureStreak()
        self.decision_streak = FailureStreak()

    def check_packet(self, packet: Any, now: float) -> tuple[str, Optional[float], Optional[float]]:
        """Returns ``(verdict, age_s, gap_s)`` for a dequeued frame."""
        ts = _timestamp(packet)
        if ts is None:
            return Verdict.INVALID_TIMESTAMP, None, None
        index = getattr(packet, "frame_index", None)
        if ts - now > float(self.limits.max_future_timestamp_s):
            return Verdict.FUTURE, now - ts, None
        if self.last_ts is not None and ts <= self.last_ts:
            return Verdict.OUT_OF_ORDER, now - ts, None
        if index is not None and self.last_index is not None and int(index) <= self.last_index:
            return Verdict.OUT_OF_ORDER, now - ts, None
        gap = None if self.last_ts is None else ts - self.last_ts
        self.last_ts = ts
        if index is not None:
            self.last_index = int(index)
        age = now - ts
        if age > float(self.limits.max_decision_frame_age_s):
            return Verdict.STALE, age, gap
        return Verdict.OK, age, gap

    def check_decision(self, packet_ts: float, gap_s: Optional[float], now: float) -> tuple[str, float]:
        """Freshness at the decision point (immediately before control)."""
        age = now - packet_ts
        if age > float(self.limits.max_decision_frame_age_s):
            return Verdict.STALE, age
        if gap_s is not None and gap_s > float(self.limits.max_frame_gap_s):
            return Verdict.GAP, age
        return Verdict.OK, age


# ---------------------------------------------------------------------------
# tracking
# ---------------------------------------------------------------------------
def _status_name(snapshot: Any) -> str:
    status = getattr(snapshot, "status", None)
    return str(getattr(status, "value", status) or "").lower()


class TrackingGate:
    """Rejects predicted / unconfirmed tracks beyond the approved limits."""

    ROLES = ("ball", "player")

    def __init__(self, limits: RuntimeLimits) -> None:
        self.limits = limits
        self.last_measured: dict[str, tuple[Any, float]] = {}

    def check(self, tracking: Any, frame_ts: float) -> tuple[bool, str]:
        for role in self.ROLES:
            ok, reason = self.check_role(tracking, role, frame_ts)
            if not ok:
                return False, reason
        return True, "ok"

    def check_role(self, tracking: Any, role: str, frame_ts: float) -> tuple[bool, str]:
        """The checks of one role (``check`` runs them in ROLES order)."""
        snap = getattr(tracking, role, None)
        if snap is None or not getattr(snap, "present", False):
            return False, f"{role}_missing"
        status = _status_name(snap)
        track_id = getattr(snap, "track_id", None)
        if status == "measured":
            self.last_measured[role] = (track_id, frame_ts)
        elif status == "predicted":
            age_frames = getattr(snap, "age_frames", None)
            if not isinstance(age_frames, int) or age_frames > int(self.limits.max_predicted_frames):
                return False, f"{role}_predicted_too_many_frames"
            seen = self.last_measured.get(role)
            if seen is None or seen[0] != track_id:
                return False, f"{role}_predicted_without_measurement"
            if frame_ts - seen[1] > float(self.limits.max_time_since_measured_s):
                return False, f"{role}_measurement_too_old"
        else:
            return False, f"{role}_status_unknown"
        if role == "ball" and self.limits.require_confirmed_ball:
            hits = getattr(snap, "hits", None)
            if not isinstance(hits, int) or hits < int(self.limits.min_confirmed_hits):
                return False, "ball_unconfirmed"
        return True, "ok"

    def since_measured(self, role: str, track_id: Any, frame_ts: float) -> Optional[float]:
        """Seconds since this track's last measurement (None if not this track)."""
        seen = self.last_measured.get(role)
        if seen is None or seen[0] != track_id:
            return None
        return frame_ts - seen[1]


# ---------------------------------------------------------------------------
# heartbeats and the pure fault classifier
# ---------------------------------------------------------------------------
#: runner stages watched by ``loop_stage_limit_s`` ("capture" has its own checks)
LOOP_STAGES = frozenset({"loop", "vision", "tracking", "hud", "observation", "policy", "action", "control"})
SETUP_STAGES = frozenset({"setup:detector", "setup:warmup", "setup:tracker"})  # S11: warm-up is setup


class Heartbeats:
    """Single-writer progress markers (plain attribute assignment)."""

    def __init__(self, now: float) -> None:
        self.stage = "setup"
        self.stage_seq = 0
        self.stage_started_t = now
        self.loop_started_t: Optional[float] = None
        self.capture_last_frame_t: Optional[float] = None
        self.capture_read_started_t: Optional[float] = None
        self.capture_thread: Optional[threading.Thread] = None
        self.watchdog_tick_t: Optional[float] = None

    def mark_stage(self, stage: str, now: float) -> None:
        self.stage_started_t = now
        self.stage = stage
        self.stage_seq += 1


@dataclass(frozen=True)
class HeartbeatView:
    """An immutable view of the heartbeats used by ``evaluate()``."""

    stage: str
    stage_started_t: float
    loop_started_t: Optional[float]
    capture_last_frame_t: Optional[float]
    capture_read_started_t: Optional[float]
    capture_async: bool
    capture_alive: Optional[bool]
    stopping: bool
    capture_failed: bool


def evaluate(view: HeartbeatView, now: float, limits: RuntimeLimits) -> list[Fault]:
    """Deterministic fault classification.  No side effects."""
    faults: list[Fault] = []
    stage_elapsed = now - view.stage_started_t
    if view.stage in LOOP_STAGES and stage_elapsed > float(limits.loop_stage_limit_s):
        faults.append(Fault("runner_stall", True, f"stage={view.stage} elapsed_s={stage_elapsed:.3f}", now))
    if view.stage in SETUP_STAGES and limits.setup_stage_limit_s is not None:
        if stage_elapsed > float(limits.setup_stage_limit_s):
            faults.append(Fault("setup_stall", True, f"stage={view.stage} elapsed_s={stage_elapsed:.3f}", now))
    if view.loop_started_t is not None and not view.stopping:
        if view.capture_read_started_t is not None:
            blocked = now - view.capture_read_started_t
            if blocked > float(limits.capture_dead_s):
                faults.append(Fault("capture_read_blocked", True, f"read_s={blocked:.3f}", now))
        reference = view.capture_last_frame_t if view.capture_last_frame_t is not None else view.loop_started_t
        silence = now - reference
        if silence > float(limits.capture_dead_s):
            faults.append(Fault("capture_dead", True, f"no_frame_s={silence:.3f}", now))
        elif silence > float(limits.capture_stall_s):
            faults.append(Fault("capture_stall", False, f"no_frame_s={silence:.3f}", now))
        if view.capture_async and view.capture_alive is False and not view.capture_failed:
            faults.append(Fault("capture_thread_died", True, "capture thread ended without an error", now))
    return faults


def watchdog_healthy(watchdog: Any, heartbeats: Heartbeats, now: float, limits: RuntimeLimits) -> tuple[bool, str]:
    """Runner-side check: the watchdog thread is alive and still ticking."""
    if watchdog is None or not watchdog.alive():
        return False, "watchdog_dead"
    tick = heartbeats.watchdog_tick_t
    if tick is None or (now - tick) > float(limits.watchdog_heartbeat_limit_s):
        return False, "watchdog_heartbeat_stale"
    return True, "ok"


# ---------------------------------------------------------------------------
# the watchdog thread (W-A)
# ---------------------------------------------------------------------------
class RuntimeWatchdog:
    """Monitors heartbeats; on a critical fault it only trips the recorder."""

    def __init__(
        self,
        recorder: FaultRecorder,
        heartbeats: Heartbeats,
        limits: RuntimeLimits,
        clock: Callable[[], float],
        flags: Callable[[], dict[str, Any]],
    ) -> None:
        self.recorder = recorder
        self.heartbeats = heartbeats
        self.limits = limits
        self.clock = clock
        self.flags = flags
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.ticks = 0

    def view(self) -> HeartbeatView:
        hb = self.heartbeats
        flags = self.flags()
        thread = hb.capture_thread
        return HeartbeatView(
            stage=hb.stage,
            stage_started_t=hb.stage_started_t,
            loop_started_t=hb.loop_started_t,
            capture_last_frame_t=hb.capture_last_frame_t,
            capture_read_started_t=hb.capture_read_started_t,
            capture_async=thread is not None,
            # a thread object that has not been started yet is not running, but it
            # has not died either (it has no ident until start()); once started,
            # is_alive() decides.  The runner publishes the thread only after start().
            capture_alive=None if thread is None or thread.ident is None else thread.is_alive(),
            stopping=bool(flags.get("stopping")),
            capture_failed=bool(flags.get("capture_failed")),
        )

    def tick(self) -> list[Fault]:
        now = self.clock()
        self.heartbeats.watchdog_tick_t = now
        self.ticks += 1
        view = self.view()
        if view.stage in SETUP_STAGES:
            self.recorder.progress["setup"] = {
                "stage": view.stage, "elapsed_s": round(now - view.stage_started_t, 3)}
        faults = evaluate(view, now, self.limits)
        for fault in faults:
            if fault.critical:
                self.recorder.trip("watchdog", fault)
            else:
                self.recorder.note_soft(fault)
        return faults

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                self.tick()
                if self._stop.wait(float(self.limits.watchdog_tick_s)):
                    break
        except BaseException as exc:  # noqa: BLE001 - a failing watchdog fails closed
            self.recorder.trip("watchdog", Fault("watchdog_error", True, f"{type(exc).__name__}: {exc}",
                                                 self.clock()))

    def start(self) -> None:
        self.tick()  # first heartbeat before the thread runs
        thread = threading.Thread(target=self._run, name="gsb-watchdog", daemon=True)
        self._thread = thread
        thread.start()

    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def stop(self, timeout: float) -> bool:
        """Stop and join; returns True when the thread has ended."""
        self._stop.set()
        thread = self._thread
        if thread is None:
            return True
        thread.join(timeout=timeout)
        return not thread.is_alive()


class RuntimeGuardState:
    """Everything one guarded run needs, owned by the runner."""

    def __init__(self, session: Any, limits: RuntimeLimits, clock: Callable[[], float],
                 log: Optional[Callable[[str], None]] = None, report_stream: Any = None) -> None:
        self.limits = limits
        self.clock = clock
        self.recorder = FaultRecorder(session, log=log, report_stream=report_stream)
        self.heartbeats = Heartbeats(clock())
        self.freshness = FreshnessGate(limits)
        self.tracking = TrackingGate(limits)
        self.loss_streak = FailureStreak()
        self.capture_stall_active = False
        self.watchdog: Optional[RuntimeWatchdog] = None

    def stage(self, name: str) -> None:
        self.heartbeats.mark_stage(name, self.clock())

    def start_watchdog(self, factory: Optional[Callable[..., Any]], flags: Callable[[], dict[str, Any]]) -> None:
        make = factory or RuntimeWatchdog
        watchdog = make(self.recorder, self.heartbeats, self.limits, self.clock, flags)
        self.watchdog = watchdog
        watchdog.start()

    def critical(self, kind: str, detail: str = "") -> bool:
        return self.recorder.trip("runtime", Fault(kind, True, detail, self.clock()))

    def check_health(self) -> bool:
        ok, why = watchdog_healthy(self.watchdog, self.heartbeats, self.clock(), self.limits)
        if not ok:
            self.critical("watchdog_failed", why)
        return ok

    def shutdown(self, join_timeout: float) -> dict[str, Any]:
        stopped = True
        if self.watchdog is not None:
            stopped = bool(self.watchdog.stop(join_timeout))
        summary = self.recorder.summary()
        summary["watchdog_stopped"] = stopped
        summary["limits"] = self.limits.to_dict()
        return summary


class ManualClock:
    """A deterministic clock for tests: advances only when told to."""

    def __init__(self, start: float = 1000.0) -> None:
        self._now = float(start)
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self._now

    def advance(self, seconds: float) -> float:
        with self._lock:
            self._now += float(seconds)
            return self._now
