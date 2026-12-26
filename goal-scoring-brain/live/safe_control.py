"""Safe keyboard control for the GSB live runner (S1, Policy B).

This module is the **only** code in the live runtime path that injects
keyboard input.  It replaces the runner's use of the BlueStacks connection's
``KeyboardMappingController`` and its focus-forcing emergency-release helper
(the ``bluestacks-connection`` package itself is not modified).

Policy B (approved)
-------------------
* A key-down or key-up is never sent while BlueStacks is not the foreground
  window.  Owned keys are parked in a *pending* ledger and an alert is raised.
* Pending keys are released only after BlueStacks has been confirmed in front
  twice in a row **and** an immediate pre-send check passes.
* Nothing in this module ever sets the foreground window.
* ``abandon()`` (Close anyway, Ctrl+C, timeout, orphan) and
  ``atexit_fallback()`` send **no input at all**, whatever window is in front.

KNOWN, UNAVOIDABLE LIMITATION - THE SENDINPUT FOCUS RACE
--------------------------------------------------------
``SendInput`` does not target a window.  Windows delivers each event to the
application that is in front **when the event is processed**.  There is
therefore a gap of microseconds between "BlueStacks is in front" (the
pre-send check) and the moment Windows processes the batch.  If focus
changes inside that gap, the event reaches the other application: a key-down
can type a character there, a key-up can trigger an application that acts
on key release.  This module detects that case after the fact (post-send
focus check, logged as ``possible_misdelivery``) and locks out further
key-downs, but it **cannot prevent it**.  The real backend therefore does
NOT guarantee that every event reaches BlueStacks.  The fake-backend tests
prove the logic only, not real Windows timing.

Other limits: nothing here runs on a hard kill, a native crash, a hang that
holds the interpreter lock, shutdown/log-off, sleep or power loss.  Keys that
remain owned in those cases stay down system-wide until the user presses and
releases each of them once.

Locks
-----
* ``L1`` - session lock: attaching the controller, claiming run-once gates.
* ``L2`` - controller send lock: held only around one ``SendInput`` batch and
  the ledger update that follows it.
* L1 is never held while waiting for L2; code holding L2 never takes L1.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Protocol, Sequence

# ---------------------------------------------------------------------------
# key whitelist
# ---------------------------------------------------------------------------
#: the only key names this controller will ever press
ALLOWED_KEYS: dict[str, int] = {
    "W": 0x57,
    "A": 0x41,
    "S": 0x53,
    "D": 0x44,
    "SPACE": 0x20,
    "SHIFT": 0x10,
}
VK_NAMES: dict[int, str] = {vk: name for name, vk in ALLOWED_KEYS.items()}
KEYMAP_ROLES: tuple[str, ...] = ("move_up", "move_down", "move_left", "move_right", "jump", "boost")
KEYEVENTF_KEYUP = 0x0002

REPORT_SCHEMA = "gsb.s1.abandonment_report.v1"
REPORT_MAX_BYTES = 64 * 1024


class SafeControlError(RuntimeError):
    """Base class for refusals raised by the safe control layer."""


class UnsafeKeymapError(SafeControlError):
    """The keymap contains a key outside the whitelist."""


class KeyAlreadyDownError(SafeControlError):
    """A mapped key is already down system-wide; ownership would be ambiguous."""


# ---------------------------------------------------------------------------
# states and results
# ---------------------------------------------------------------------------
class KeyState:
    HELD = "HELD"
    PENDING = "PENDING"
    RELEASED_VERIFIED = "RELEASED_VERIFIED"
    UNVERIFIED = "UNVERIFIED"
    UNCERTAIN = "UNCERTAIN"
    ORPHANED = "ORPHANED"
    ABANDONED = "ABANDONED"


OWNED_STATES = frozenset(
    {KeyState.HELD, KeyState.PENDING, KeyState.UNVERIFIED, KeyState.UNCERTAIN,
     KeyState.ORPHANED, KeyState.ABANDONED}
)


class Outcome:
    NO_KEYS_OWNED = "NO_KEYS_OWNED"
    RELEASE_CONFIRMED = "RELEASE_CONFIRMED"
    RELEASE_PENDING = "RELEASE_PENDING"
    RELEASE_UNCONFIRMED = "RELEASE_UNCONFIRMED"
    RELEASE_ABANDONED = "RELEASE_ABANDONED"


SAFE_OUTCOMES = frozenset({Outcome.NO_KEYS_OWNED, Outcome.RELEASE_CONFIRMED})


class AttemptState:
    NOT_STARTED = "NOT_STARTED"
    IN_PROGRESS = "IN_PROGRESS"
    FINISHED = "FINISHED"


class ApplyResult:
    APPLIED = "APPLIED"
    NO_CHANGE = "NO_CHANGE"
    DRY_RUN = "DRY_RUN"
    REFUSED_LOCKED = "REFUSED_LOCKED"
    REFUSED_ABANDONED = "REFUSED_ABANDONED"
    REFUSED_NOT_FOREGROUND = "REFUSED_NOT_FOREGROUND"
    PARTIAL = "PARTIAL"
    MISDELIVERY = "MISDELIVERY"


@dataclass(frozen=True)
class KeyEvent:
    vk: int
    down: bool
    scan: int = 0

    @property
    def flags(self) -> int:
        return 0 if self.down else KEYEVENTF_KEYUP


@dataclass(frozen=True)
class KeyRecord:
    name: str
    vk: int
    state: str
    pressed_at_s: float
    last_event: str
    possible_misdelivery: bool = False
    retry_used: bool = False
    prior_state: Optional[str] = None


@dataclass(frozen=True)
class Inflight:
    keys_down: tuple[str, ...]
    keys_up: tuple[str, ...]
    started_at_s: float

    @property
    def direction(self) -> str:
        if self.keys_down and self.keys_up:
            return "mixed"
        return "down" if self.keys_down else "up"


@dataclass(frozen=True)
class LedgerSnapshot:
    version: int
    published_at_s: float
    controller_attached: bool
    keys: tuple[KeyRecord, ...] = ()
    inflight: Optional[Inflight] = None
    warnings: tuple[str, ...] = ()

    @property
    def owned(self) -> tuple[KeyRecord, ...]:
        return tuple(k for k in self.keys if k.state in OWNED_STATES)


@dataclass(frozen=True)
class KeySafetyResult:
    outcome: str
    reason: str
    attempt_state: str
    is_final: bool
    snapshot_version: int
    keys_released_verified: tuple[str, ...] = ()
    keys_pending: tuple[str, ...] = ()
    keys_uncertain: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def is_safe(self) -> bool:
        return self.outcome in SAFE_OUTCOMES

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("keys_released_verified", "keys_pending", "keys_uncertain", "warnings"):
            d[k] = list(d[k])
        return d


@dataclass(frozen=True)
class LockoutResult:
    confirmed: bool
    reason: str


@dataclass
class AbandonReport:
    data: dict[str, Any]
    path: Optional[str]
    written_to: str  # "file" | "stderr" | "in_progress"


def is_safe_result(result: Optional[KeySafetyResult]) -> bool:
    return result is not None and result.outcome in SAFE_OUTCOMES


# ---------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------
class InputBackend(Protocol):
    """What the safe controller needs from the OS.  There is deliberately no
    way to set the foreground window."""

    def send(self, events: Sequence[KeyEvent]) -> int: ...
    def foreground(self) -> int: ...
    def window_exists(self, hwnd: int) -> bool: ...
    def async_down(self, vk: int) -> bool: ...


class Win32InputBackend:
    """The real Windows backend.  Never constructed by the automated tests.

    The INPUT structure is identical to the one the BlueStacks connection
    sends today (virtual-key code, scan code 0, flags 0 or KEYEVENTF_KEYUP),
    so normal control behaviour is unchanged.  See the module docstring for
    the SendInput focus race this backend cannot prevent.
    """

    def __init__(self) -> None:
        if os.name != "nt":  # pragma: no cover
            raise SafeControlError("Win32InputBackend is Windows-only")
        import ctypes
        from ctypes import wintypes

        class _KEYBDINPUT(ctypes.Structure):
            _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD),
                        ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                        ("dwExtraInfo", ctypes.c_void_p)]

        class _MOUSEINPUT(ctypes.Structure):
            _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                        ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                        ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_void_p)]

        class _HARDWAREINPUT(ctypes.Structure):
            _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD),
                        ("wParamH", wintypes.WORD)]

        class _INPUT_UNION(ctypes.Union):
            _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]

        class _INPUT(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("union", _INPUT_UNION)]

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.GetForegroundWindow.restype = wintypes.HWND
        user32.IsWindow.argtypes = [wintypes.HWND]
        user32.IsWindow.restype = wintypes.BOOL
        user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        user32.GetAsyncKeyState.restype = ctypes.c_short
        user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
        user32.SendInput.restype = wintypes.UINT
        self._ctypes = ctypes
        self._user32 = user32
        self._INPUT = _INPUT
        self._INPUT_UNION = _INPUT_UNION
        self._KEYBDINPUT = _KEYBDINPUT

    def send(self, events: Sequence[KeyEvent]) -> int:
        if not events:
            return 0
        array_type = self._INPUT * len(events)
        array = array_type(*[
            self._INPUT(type=1, union=self._INPUT_UNION(ki=self._KEYBDINPUT(
                wVk=e.vk, wScan=e.scan, dwFlags=e.flags, time=0, dwExtraInfo=None)))
            for e in events
        ])
        return int(self._user32.SendInput(len(events), array, self._ctypes.sizeof(self._INPUT)))

    def foreground(self) -> int:
        return int(self._user32.GetForegroundWindow() or 0)

    def window_exists(self, hwnd: int) -> bool:
        return bool(self._user32.IsWindow(int(hwnd)))

    def async_down(self, vk: int) -> bool:
        return bool(int(self._user32.GetAsyncKeyState(int(vk))) & 0x8000)


# ---------------------------------------------------------------------------
# keymap
# ---------------------------------------------------------------------------
def resolve_keymap(keymap: Any) -> dict[str, int]:
    """Map the six control roles to whitelisted virtual-key codes, or refuse."""
    resolved: dict[str, int] = {}
    for role in KEYMAP_ROLES:
        name = str(getattr(keymap, role, "") or "").strip().upper()
        if name not in ALLOWED_KEYS:
            raise UnsafeKeymapError(
                f"keymap role {role!r} uses key {name!r}; only {sorted(ALLOWED_KEYS)} are allowed"
            )
        resolved[role] = ALLOWED_KEYS[name]
    if len(set(resolved.values())) != len(resolved):
        raise UnsafeKeymapError("keymap maps two roles to the same key")
    return resolved


def desired_vks(intent: Any, roles: dict[str, int]) -> frozenset[int]:
    """The same intent -> key mapping as the BlueStacks connection controller."""
    if getattr(intent, "release_all", False):
        return frozenset()
    keys: set[int] = set()
    steer = float(getattr(intent, "steer", 0.0))
    move_y = float(getattr(intent, "move_y", 0.0))
    if steer < -0.05:
        keys.add(roles["move_left"])
    elif steer > 0.05:
        keys.add(roles["move_right"])
    if move_y > 0.05:
        keys.add(roles["move_up"])
    elif move_y < -0.05:
        keys.add(roles["move_down"])
    if getattr(intent, "jump", False):
        keys.add(roles["jump"])
    if getattr(intent, "boost", False):
        keys.add(roles["boost"])
    return frozenset(keys)


# ---------------------------------------------------------------------------
# session
# ---------------------------------------------------------------------------
class ControlSession:
    """Shared, thread-safe control state, created by the launcher or the CLI
    before the runner starts.  Plain Python; no Win32 access."""

    def __init__(
        self,
        *,
        report_dir: Optional[Path] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        confirm_interval_s: float = 0.1,
        quiescence_timeout_s: float = 0.1,
        release_lock_timeout_s: float = 1.0,
        report_wait_s: float = 1.0,
        lock_factory: Callable[[], Any] = threading.Lock,
        session_id: Optional[str] = None,
    ) -> None:
        self.session_id = session_id or uuid.uuid4().hex[:8]
        self.report_dir = Path(report_dir) if report_dir is not None else None
        self._clock = clock
        self._sleep = sleep
        self.confirm_interval_s = float(confirm_interval_s)
        self.quiescence_timeout_s = float(quiescence_timeout_s)
        self.release_lock_timeout_s = float(release_lock_timeout_s)
        self.report_wait_s = float(report_wait_s)
        self.lock_factory = lock_factory
        self._t0 = clock()

        self.stop_event = threading.Event()
        self.lockout_flag = threading.Event()
        self.abandoned_flag = threading.Event()
        self._l1 = lock_factory()

        self._controller: Optional["SafeController"] = None
        self.stage = "created"
        self.runner_thread: Optional[threading.Thread] = None
        self.stop_reason: Optional[str] = None
        self.last_lockout: Optional[LockoutResult] = None
        self._snapshot = LedgerSnapshot(version=0, published_at_s=0.0, controller_attached=False)
        self._snapshot_version = 0

        # key-safety coordination (separate from the outcome)
        self.attempt_state = AttemptState.NOT_STARTED
        self.attempt_started_by: Optional[str] = None
        self.key_safety_finished = threading.Event()
        self.key_safety_result: Optional[KeySafetyResult] = None
        self.last_poll_result: Optional[KeySafetyResult] = None

        # abandonment report gate
        self._report_claimed = False
        self.report_done = threading.Event()
        self.report: Optional[AbandonReport] = None
        self.abandon_reason: Optional[str] = None
        self.quiescence_confirmed: Optional[bool] = None

    # -- clock -----------------------------------------------------------
    def elapsed(self) -> float:
        return self._clock() - self._t0

    # -- flags -----------------------------------------------------------
    @property
    def locked_out(self) -> bool:
        return self.lockout_flag.is_set()

    @property
    def abandoned(self) -> bool:
        return self.abandoned_flag.is_set()

    def _record_stop_reason(self, reason: str) -> None:
        if self.stop_reason is None:  # first reason wins (benign race)
            self.stop_reason = reason

    def _lockout(self, reason: str) -> None:
        """Lock out key-downs without taking any lock (safe while holding L2)."""
        self._record_stop_reason(reason)
        self.lockout_flag.set()
        self.stop_event.set()

    # -- runner / controller attachment ------------------------------------
    def set_stage(self, stage: str) -> None:
        self.stage = stage

    def runner_started(self, thread: threading.Thread) -> None:
        self.runner_thread = thread
        self._runner_active = True

    def runner_finished(self) -> None:
        self._runner_active = False

    def runner_alive(self) -> bool:
        t = self.runner_thread
        return bool(getattr(self, "_runner_active", False) and t is not None and t.is_alive())

    def attach_controller(self, controller: "SafeController") -> None:
        with self._l1:
            if self._controller is not None:
                raise SafeControlError("a controller is already attached to this session")
            self._controller = controller
        controller._publish()

    @property
    def controller(self) -> Optional["SafeController"]:
        return self._controller

    def _publish(self, snapshot: LedgerSnapshot) -> None:
        self._snapshot = snapshot  # atomic reference replacement

    def _next_version(self) -> int:
        self._snapshot_version += 1
        return self._snapshot_version

    def snapshot(self) -> LedgerSnapshot:
        return self._snapshot

    # -- stop / lockout ----------------------------------------------------
    def request_stop(self, reason: str = "stop_requested") -> LockoutResult:
        """Set stop + lockout immediately (no lock), then confirm quiescence."""
        self._lockout(reason)
        controller = self._controller
        if controller is None:
            result = LockoutResult(confirmed=True, reason=reason)
        else:
            acquired = controller._l2.acquire(timeout=self.quiescence_timeout_s)
            if acquired:
                controller._l2.release()
            result = LockoutResult(confirmed=bool(acquired), reason=reason)
        self.last_lockout = result
        return result

    # -- results -----------------------------------------------------------
    def _result(self, outcome: str, reason: str, *, attempt_state: str = AttemptState.FINISHED,
                is_final: bool = True, released: Iterable[str] = (), pending: Iterable[str] = (),
                uncertain: Iterable[str] = (), warnings: Iterable[str] = ()) -> KeySafetyResult:
        return KeySafetyResult(
            outcome=outcome, reason=reason, attempt_state=attempt_state, is_final=is_final,
            snapshot_version=self._snapshot.version,
            keys_released_verified=tuple(released), keys_pending=tuple(pending),
            keys_uncertain=tuple(uncertain), warnings=tuple(warnings),
        )

    def _no_keys_owned(self) -> bool:
        snap = self._snapshot
        return not snap.owned and snap.inflight is None

    # -- key safety (runner finally only) ---------------------------------
    def key_safety(self, wait_s: float = 2.0, origin: str = "runner_finally") -> KeySafetyResult:
        """Run-once Policy B release attempt.  ``key_safety_finished`` only
        means the attempt ended; it never implies the keys were released."""
        with self._l1:
            owner = self.attempt_state == AttemptState.NOT_STARTED
            if owner:
                self.attempt_state = AttemptState.IN_PROGRESS
                self.attempt_started_by = origin
        if not owner:
            if self.key_safety_finished.wait(timeout=wait_s) and self.key_safety_result is not None:
                return self.key_safety_result
            snap = self._snapshot
            return self._result(
                Outcome.RELEASE_UNCONFIRMED, "attempt_in_progress",
                attempt_state=AttemptState.IN_PROGRESS, is_final=False,
                pending=[k.name for k in snap.owned],
                uncertain=list(snap.inflight.keys_down + snap.inflight.keys_up) if snap.inflight else (),
            )
        result: Optional[KeySafetyResult] = None
        try:
            self._lockout("key_safety")
            if self.abandoned:
                result = self._result(Outcome.RELEASE_ABANDONED, "session_abandoned",
                                      pending=[k.name for k in self._snapshot.owned])
            elif self._controller is None or self._no_keys_owned():
                result = self._result(Outcome.NO_KEYS_OWNED, "no_keys_owned")
            else:
                result = self._controller._release_with_confirmations(
                    lock_timeout=self.release_lock_timeout_s, origin=origin)
        except Exception as exc:  # noqa: BLE001 - reported, never treated as success
            snap = self._snapshot
            result = self._result(Outcome.RELEASE_UNCONFIRMED, f"error:{type(exc).__name__}:{exc}",
                                  pending=[k.name for k in snap.owned])
        finally:
            if result is None:
                result = self._result(Outcome.RELEASE_UNCONFIRMED, "attempt_interrupted",
                                      pending=[k.name for k in self._snapshot.owned])
            self.key_safety_result = result
            with self._l1:
                self.attempt_state = AttemptState.FINISHED
            self.key_safety_finished.set()
        return result

    # -- Wait path -----------------------------------------------------------
    def poll_once(self) -> KeySafetyResult:
        """One Policy B release check (GUI Tk timer / CLI wait loop)."""
        self._lockout("poll_release")
        if self.abandoned:
            result = self._result(Outcome.RELEASE_ABANDONED, "session_abandoned",
                                  pending=[k.name for k in self._snapshot.owned])
        elif self._controller is None or self._no_keys_owned():
            result = self._result(Outcome.NO_KEYS_OWNED, "no_keys_owned")
        else:
            try:
                result = self._controller._poll_release()
            except Exception as exc:  # noqa: BLE001
                result = self._result(Outcome.RELEASE_UNCONFIRMED, f"error:{type(exc).__name__}:{exc}",
                                      pending=[k.name for k in self._snapshot.owned])
        self.last_poll_result = result
        return result

    # -- abandonment (sends NO input) -------------------------------------
    def abandon(self, reason: str) -> AbandonReport:
        """Close anyway / Ctrl+C / timeout / orphan / process exit.

        Sets the permanent abandoned + lockout flags, confirms quiescence with
        a bounded wait, takes the latest snapshot and writes the report once.
        Never calls key_safety(), poll_once() or SendInput.
        """
        self.abandoned_flag.set()
        self._lockout(f"abandoned:{reason}")
        quiescent = True
        controller = self._controller
        if controller is not None:
            acquired = controller._l2.acquire(timeout=self.quiescence_timeout_s)
            if acquired:
                try:
                    controller._mark_abandoned_locked()
                finally:
                    controller._l2.release()
            else:
                quiescent = False
        with self._l1:
            owner = not self._report_claimed
            if owner:
                self._report_claimed = True
                self.abandon_reason = reason
                self.quiescence_confirmed = quiescent
        if not owner:
            if self.report_done.wait(timeout=self.report_wait_s) and self.report is not None:
                return self.report
            path = self.report.path if self.report is not None else None
            return AbandonReport(data={"status": "report_in_progress"}, path=path, written_to="in_progress")
        try:
            data = self._build_report(reason, quiescent)
            report = self._write_report(data)
        except Exception as exc:  # noqa: BLE001 - never block exit on a report failure
            data = {"schema": REPORT_SCHEMA, "session_id": self.session_id, "reason": reason,
                    "report_error": f"{type(exc).__name__}: {exc}"}
            report = AbandonReport(data=data, path=None, written_to="stderr")
            _stderr_line(data)
        self.report = report
        self.report_done.set()
        return report

    def atexit_fallback(self) -> AbandonReport:
        """Abnormal-exit fallback.  Abandon-only: never calls key_safety(),
        poll_once() or SendInput, never joins threads or closes resources."""
        return self.abandon("process_exit")

    # -- reporting -----------------------------------------------------------
    def _bluestacks_in_front(self) -> Optional[bool]:
        controller = self._controller
        if controller is None:
            return None
        try:
            return bool(controller.backend.foreground() == controller.hwnd)
        except Exception:  # noqa: BLE001
            return None

    def _build_report(self, reason: str, quiescent: bool) -> dict[str, Any]:
        snap = self._snapshot
        inflight_names: set[str] = set()
        if snap.inflight is not None:
            inflight_names = set(snap.inflight.keys_down) | set(snap.inflight.keys_up)
        keys = []
        for k in snap.owned:
            state = KeyState.UNCERTAIN if k.name in inflight_names else KeyState.ABANDONED
            keys.append({
                "name": k.name, "vk": int(k.vk), "state": state,
                "prior_state": k.prior_state or k.state,
                "pressed_at_s": round(float(k.pressed_at_s), 3),
                "last_event": k.last_event,
                "possible_misdelivery": bool(k.possible_misdelivery),
            })
        for name in sorted(inflight_names - {k["name"] for k in keys}):
            keys.append({"name": name, "vk": int(ALLOWED_KEYS[name]), "state": KeyState.UNCERTAIN,
                         "prior_state": "INFLIGHT", "pressed_at_s": None, "last_event": "inflight",
                         "possible_misdelivery": False})
        inflight = None
        if snap.inflight is not None:
            inflight = {"direction": snap.inflight.direction,
                        "keys_down": list(snap.inflight.keys_down),
                        "keys_up": list(snap.inflight.keys_up),
                        "uncertain": True}
        ks = self.key_safety_result
        lockout = self.last_lockout
        held = [k["name"] for k in keys]
        data = {
            "schema": REPORT_SCHEMA,
            "session_id": self.session_id,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "session_elapsed_s": round(self.elapsed(), 3),
            "reason": reason,
            "lockout_confirmed": None if lockout is None else bool(lockout.confirmed),
            "quiescence_confirmed": bool(quiescent),
            "input_sent_by_abandon": False,
            "keys": keys,
            "inflight": inflight,
            "snapshot_version": int(snap.version),
            "last_key_safety_result": None if ks is None else {
                "outcome": ks.outcome, "reason": ks.reason, "is_final": ks.is_final},
            "runner": {"stage": str(self.stage), "alive": self.runner_alive()},
            "bluestacks_foreground": self._bluestacks_in_front(),
            "recovery_instructions": (
                "No key was released by this abandonment. If any key is listed, press and "
                "release each listed key once on the physical keyboard to clear it: "
                + (", ".join(held) if held else "none")
            ),
            "software": {"python": platform.python_version(), "module": "live.safe_control"},
        }
        encoded = json.dumps(data, ensure_ascii=False)
        if len(encoded.encode("utf-8")) >= REPORT_MAX_BYTES:  # pragma: no cover - defensive
            data["keys"] = data["keys"][:6]
            data["truncated"] = True
        return data

    def _write_report(self, data: dict[str, Any]) -> AbandonReport:
        if self.report_dir is None:
            _stderr_line(data)
            return AbandonReport(data=data, path=None, written_to="stderr")
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        path = self.report_dir / f"abandonment_report_{stamp}_{self.session_id}.json"
        try:
            self.report_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
            return AbandonReport(data=data, path=str(path), written_to="file")
        except OSError:
            _stderr_line(data)
            return AbandonReport(data=data, path=None, written_to="stderr")

    # -- status ----------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        snap = self._snapshot
        owned = [k.name for k in snap.owned]
        orphaned = [k.name for k in snap.owned if k.state == KeyState.ORPHANED]
        alert = None
        if self.abandoned and owned:
            alert = ("Keys left held after abandonment: " + ", ".join(owned)
                     + ". Press and release each key physically.")
        elif orphaned:
            alert = ("BlueStacks closed while bot keys were held: " + ", ".join(orphaned)
                     + ". They remain pressed system-wide. Press and release each key physically.")
        elif owned:
            alert = ("Bot-owned keys still held: " + ", ".join(owned)
                     + ". Click the BlueStacks window once to release them.")
        return {
            "session_id": self.session_id,
            "stage": self.stage,
            "runner_alive": self.runner_alive(),
            "controller_attached": self._controller is not None,
            "lockout": self.locked_out,
            "abandoned": self.abandoned,
            "stop_reason": self.stop_reason,
            "snapshot_version": snap.version,
            "owned_keys": owned,
            "orphaned_keys": orphaned,
            "keys": [asdict(k) for k in snap.keys],
            "inflight": None if snap.inflight is None else {
                "keys_down": list(snap.inflight.keys_down), "keys_up": list(snap.inflight.keys_up)},
            "alert": alert,
            "key_safety": None if self.key_safety_result is None else self.key_safety_result.to_dict(),
            "last_poll": None if self.last_poll_result is None else self.last_poll_result.to_dict(),
            "report_path": None if self.report is None else self.report.path,
        }


def _stderr_line(data: dict[str, Any]) -> None:
    try:
        sys.stderr.write("GSB ABANDONMENT REPORT " + json.dumps(data, ensure_ascii=False) + "\n")
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# controller
# ---------------------------------------------------------------------------
class SafeController:
    """The sole key sender.  Owns a ledger of exactly the keys it pressed."""

    def __init__(
        self,
        session: ControlSession,
        backend: InputBackend,
        hwnd: int,
        keymap: Any,
        *,
        live_input: bool,
        apply_lock_timeout_s: float = 1.0,
    ) -> None:
        self.session = session
        self.backend = backend
        self.hwnd = int(hwnd)
        self.live_input = bool(live_input)
        self.apply_lock_timeout_s = float(apply_lock_timeout_s)
        self.roles = resolve_keymap(keymap)  # refuses unsafe keymaps
        self.key_names = {role: VK_NAMES[vk] for role, vk in self.roles.items()}
        self._l2 = session.lock_factory()
        self._entries: dict[int, KeyRecord] = {}
        self._inflight: Optional[Inflight] = None
        self._warnings: list[str] = []
        self._fg_streak = 0
        self.send_batches = 0
        already = sorted(VK_NAMES[vk] for vk in set(self.roles.values()) if backend.async_down(vk))
        if already:
            raise KeyAlreadyDownError(
                "mapped key(s) already down system-wide: " + ", ".join(already)
                + "; release them before starting"
            )

    # -- snapshots (call with L2 held, or during construction) -------------
    def _publish(self) -> None:
        s = self.session
        s._publish(LedgerSnapshot(
            version=s._next_version(),
            published_at_s=round(s.elapsed(), 6),
            controller_attached=s.controller is self,
            keys=tuple(self._entries[vk] for vk in sorted(self._entries)),
            inflight=self._inflight,
            warnings=tuple(self._warnings),
        ))

    def _set(self, vk: int, **changes: Any) -> None:
        old = self._entries[vk]
        self._entries[vk] = KeyRecord(**{**asdict(old), **changes})

    # -- reads ---------------------------------------------------------------
    #: GSB-FOCUS-PAUSE.md: a focus loss pauses the run instead of locking out
    pause_on_focus_loss: bool = False

    def focus_ok(self) -> bool:
        return self.backend.foreground() == self.hwnd

    def desired_vks(self, intent: Any) -> frozenset[int]:
        return desired_vks(intent, self.roles)

    #: S9 (I-15): the order key-downs are sent in within one batch
    DOWN_ROLE_ORDER = ("move_up", "move_down", "move_left", "move_right", "boost", "jump")

    def _down_order(self, vk: int) -> tuple[int, int]:
        for rank, role in enumerate(self.DOWN_ROLE_ORDER):
            if self.roles.get(role) == vk:
                return (rank, vk)
        return (len(self.DOWN_ROLE_ORDER), vk)

    # -- normal control -----------------------------------------------------
    def apply(self, intent: Any) -> str:
        desired = self.desired_vks(intent)
        if not self._l2.acquire(timeout=self.apply_lock_timeout_s):
            self.session._lockout("apply_lock_timeout")
            return ApplyResult.REFUSED_LOCKED
        try:
            if self.session.abandoned:
                return ApplyResult.REFUSED_ABANDONED
            if self.session.locked_out:
                return ApplyResult.REFUSED_LOCKED
            held = {vk for vk, e in self._entries.items() if e.state == KeyState.HELD}
            ups = sorted(held - desired)
            # S9 (audit I-15): key-downs in role order - direction first, then
            # boost, then jump - so a dodge's stick direction is already down
            # when Jump is pressed (the game reads the stick at the jump
            # press).  Ties break by key code: the order stays deterministic.
            downs = sorted(desired - held, key=self._down_order)
            if not ups and not downs:
                return ApplyResult.NO_CHANGE
            if not self.live_input:
                return ApplyResult.DRY_RUN
            if self.backend.foreground() != self.hwnd:
                # Nothing is sent either way.  With pause_on_focus_loss the
                # runner pauses and resumes when BlueStacks is back in front
                # (held keys are released then, Policy B); otherwise lock out.
                if not getattr(self, "pause_on_focus_loss", False):
                    self.session._lockout("focus_lost_pre_send")
                return ApplyResult.REFUSED_NOT_FOREGROUND
            events = [KeyEvent(vk, False) for vk in ups] + [KeyEvent(vk, True) for vk in downs]
            now = round(self.session.elapsed(), 6)
            self._inflight = Inflight(tuple(VK_NAMES[v] for v in downs),
                                      tuple(VK_NAMES[v] for v in ups), now)
            self._publish()
            try:
                self.send_batches += 1
                inserted = int(self.backend.send(events))
            except BaseException:
                self.session._lockout("send_error")
                for vk in downs:
                    self._entries[vk] = KeyRecord(VK_NAMES[vk], vk, KeyState.UNCERTAIN, now, "down?")
                self._inflight = None
                self._publish()
                raise
            post_ok = self.backend.foreground() == self.hwnd
            for i, ev in enumerate(events):
                if i >= inserted:
                    break
                if ev.down:
                    self._entries[ev.vk] = KeyRecord(VK_NAMES[ev.vk], ev.vk, KeyState.HELD, now, "down")
                else:
                    self._entries.pop(ev.vk, None)
            if not post_ok:
                self._warnings.append("possible_misdelivery")
                for i, ev in enumerate(events[:inserted]):
                    if ev.down:
                        self._set(ev.vk, state=KeyState.UNCERTAIN, possible_misdelivery=True)
                    elif self.backend.async_down(ev.vk):
                        self._entries[ev.vk] = KeyRecord(VK_NAMES[ev.vk], ev.vk, KeyState.UNVERIFIED,
                                                         now, "up?", possible_misdelivery=True)
                self.session._lockout("possible_misdelivery")
            self._inflight = None
            self._publish()
            if inserted < len(events):
                self._warnings.append("partial_insert")
                self.session._lockout("partial_insert")
                self._publish()
                return ApplyResult.PARTIAL
            return ApplyResult.APPLIED if post_ok else ApplyResult.MISDELIVERY
        finally:
            self._l2.release()

    # -- release (Policy B) ------------------------------------------------
    def _targets(self) -> list[int]:
        out = []
        for vk, e in self._entries.items():
            if e.state in (KeyState.HELD, KeyState.PENDING, KeyState.UNCERTAIN):
                out.append(vk)
            elif e.state == KeyState.UNVERIFIED and not e.retry_used:
                out.append(vk)
        return sorted(out)

    def _owned_names(self) -> list[str]:
        return [e.name for vk, e in sorted(self._entries.items()) if e.state in OWNED_STATES]

    def _mark_pending_locked(self) -> list[str]:
        for vk, e in list(self._entries.items()):
            if e.state in (KeyState.HELD, KeyState.UNCERTAIN):
                self._set(vk, state=KeyState.PENDING, prior_state=e.state)
        self._publish()
        return self._owned_names()

    def _mark_orphaned_locked(self) -> list[str]:
        for vk, e in list(self._entries.items()):
            if e.state in OWNED_STATES and e.state != KeyState.ORPHANED:
                self._set(vk, state=KeyState.ORPHANED, prior_state=e.state)
        self._publish()
        return self._owned_names()

    def _mark_abandoned_locked(self) -> None:
        for vk, e in list(self._entries.items()):
            if e.state in OWNED_STATES and e.state != KeyState.ABANDONED:
                self._set(vk, state=KeyState.ABANDONED, prior_state=e.state)
        self._publish()

    def _release_locked(self, origin: str) -> KeySafetyResult:
        """Release owned keys.  Caller holds L2 and has done the confirmations."""
        s = self.session
        if s.abandoned:
            return s._result(Outcome.RELEASE_ABANDONED, "session_abandoned", pending=self._owned_names())
        if not any(e.state in OWNED_STATES for e in self._entries.values()):
            return s._result(Outcome.NO_KEYS_OWNED, "no_keys_owned")
        if not self.backend.window_exists(self.hwnd):
            orphaned = self._mark_orphaned_locked()
            return s._result(Outcome.RELEASE_UNCONFIRMED, "orphaned", pending=orphaned)
        if any(e.state == KeyState.ORPHANED for e in self._entries.values()):
            return s._result(Outcome.RELEASE_UNCONFIRMED, "orphaned", pending=self._owned_names())
        targets = self._targets()
        if not targets:
            return s._result(Outcome.RELEASE_UNCONFIRMED, "verification_failed",
                             pending=self._owned_names())
        if self.backend.foreground() != self.hwnd:
            pending = self._mark_pending_locked()
            return s._result(Outcome.RELEASE_PENDING, "bluestacks_not_foreground", pending=pending)
        events = [KeyEvent(vk, False) for vk in targets]
        now = round(s.elapsed(), 6)
        for vk in targets:
            if self._entries[vk].state == KeyState.UNVERIFIED:
                self._set(vk, retry_used=True)
        self._inflight = Inflight((), tuple(VK_NAMES[v] for v in targets), now)
        self._publish()
        try:
            self.send_batches += 1
            inserted = int(self.backend.send(events))
        except BaseException:
            self._inflight = None
            for vk in targets:
                self._set(vk, state=KeyState.UNCERTAIN, last_event="up?")
            self._publish()
            raise
        post_ok = self.backend.foreground() == self.hwnd
        released: list[str] = []
        warnings: list[str] = []
        unverified = False
        for i, vk in enumerate(targets):
            if i >= inserted:
                self._set(vk, state=KeyState.PENDING, last_event="up_not_inserted")
                continue
            if self.backend.async_down(vk):
                self._set(vk, state=KeyState.UNVERIFIED, last_event="up", possible_misdelivery=not post_ok
                          or self._entries[vk].possible_misdelivery)
                unverified = True
            else:
                released.append(VK_NAMES[vk])
                self._entries.pop(vk, None)
        if not post_ok:
            warnings.append("possible_misdelivery")
            self._warnings.append("possible_misdelivery")
        self._inflight = None
        self._publish()
        remaining = self._owned_names()
        if inserted < len(events):
            return s._result(Outcome.RELEASE_UNCONFIRMED, "partial_insert", released=released,
                             pending=remaining, warnings=warnings)
        if unverified or remaining:
            return s._result(Outcome.RELEASE_UNCONFIRMED, "verification_failed", released=released,
                             pending=remaining, warnings=warnings)
        return s._result(Outcome.RELEASE_CONFIRMED, f"released_by_{origin}", released=released,
                         warnings=warnings)

    def _release_with_confirmations(self, *, lock_timeout: float, origin: str) -> KeySafetyResult:
        """Two foreground confirmations (outside L2), then L2 + pre-send check."""
        s = self.session
        if not self.backend.window_exists(self.hwnd):
            if self._l2.acquire(timeout=lock_timeout):
                try:
                    orphaned = self._mark_orphaned_locked()
                finally:
                    self._l2.release()
                return s._result(Outcome.RELEASE_UNCONFIRMED, "orphaned", pending=orphaned)
            return s._result(Outcome.RELEASE_UNCONFIRMED, "lock_timeout",
                             pending=[k.name for k in s.snapshot().owned])
        first = self.backend.foreground() == self.hwnd
        if first:
            s._sleep(s.confirm_interval_s)
        second = first and self.backend.foreground() == self.hwnd
        if not self._l2.acquire(timeout=lock_timeout):
            snap = s.snapshot()
            return s._result(Outcome.RELEASE_UNCONFIRMED, "lock_timeout",
                             pending=[k.name for k in snap.owned],
                             uncertain=list(snap.inflight.keys_down + snap.inflight.keys_up)
                             if snap.inflight else ())
        try:
            if s.abandoned:
                return s._result(Outcome.RELEASE_ABANDONED, "session_abandoned",
                                 pending=self._owned_names())
            if not second:
                pending = self._mark_pending_locked()
                if not pending:
                    return s._result(Outcome.NO_KEYS_OWNED, "no_keys_owned")
                return s._result(Outcome.RELEASE_PENDING, "bluestacks_not_foreground", pending=pending)
            return self._release_locked(origin)
        finally:
            self._l2.release()

    def _poll_release(self) -> KeySafetyResult:
        """Wait-path release: consecutive confirmations counted across polls."""
        s = self.session
        if self.backend.foreground() == self.hwnd and self.backend.window_exists(self.hwnd):
            self._fg_streak += 1
        else:
            self._fg_streak = 0
        if not self.backend.window_exists(self.hwnd) or self._fg_streak < 2:
            if not self._l2.acquire(timeout=0.2):
                snap = s.snapshot()
                return s._result(Outcome.RELEASE_UNCONFIRMED, "lock_timeout",
                                 pending=[k.name for k in snap.owned])
            try:
                if s.abandoned:
                    return s._result(Outcome.RELEASE_ABANDONED, "session_abandoned",
                                     pending=self._owned_names())
                if not self.backend.window_exists(self.hwnd):
                    orphaned = self._mark_orphaned_locked()
                    return s._result(Outcome.RELEASE_UNCONFIRMED, "orphaned", pending=orphaned)
                if any(e.state == KeyState.ORPHANED for e in self._entries.values()):
                    return s._result(Outcome.RELEASE_UNCONFIRMED, "orphaned", pending=self._owned_names())
                pending = self._mark_pending_locked()
                if not pending:
                    return s._result(Outcome.NO_KEYS_OWNED, "no_keys_owned")
                reason = ("awaiting_foreground_confirmation" if self._fg_streak == 1
                          else "bluestacks_not_foreground")
                if not self._targets():
                    return s._result(Outcome.RELEASE_UNCONFIRMED, "verification_failed", pending=pending)
                return s._result(Outcome.RELEASE_PENDING, reason, pending=pending)
            finally:
                self._l2.release()
        self._fg_streak = 0
        if not self._l2.acquire(timeout=0.2):
            snap = s.snapshot()
            return s._result(Outcome.RELEASE_UNCONFIRMED, "lock_timeout",
                             pending=[k.name for k in snap.owned])
        try:
            return self._release_locked("poll")
        finally:
            self._l2.release()


# ---------------------------------------------------------------------------
# entry-point helpers (testable without Tk)
# ---------------------------------------------------------------------------
def closing_decision(status: dict[str, Any], *, waited_s: float, runner_wait_limit_s: float = 10.0) -> str:
    """What the launcher's close handler should do next.

    Returns one of ``wait_runner``, ``close_now``, ``orphaned``, ``ask_user``,
    ``ask_user_runner_stuck``.  Only a safe state closes immediately.
    """
    if status.get("runner_alive") and waited_s < runner_wait_limit_s:
        return "wait_runner"
    owned = status.get("owned_keys") or []
    inflight = status.get("inflight")
    if not owned and not inflight:
        return "close_now"
    if status.get("orphaned_keys"):
        return "orphaned"
    if status.get("runner_alive"):
        return "ask_user_runner_stuck"
    return "ask_user"


#: CLI exit codes for the pending-release wait
EXIT_ABANDONED = 5
EXIT_ORPHANED = 6


def wait_for_release(
    session: ControlSession,
    *,
    poll_interval_s: float = 0.1,
    timeout_s: Optional[float] = None,
    reminder_every_s: float = 10.0,
    out: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> str:
    """CLI wait loop (main thread).  Returns ``released``, ``no_keys``,
    ``abandoned_interrupt``, ``abandoned_timeout``, ``abandoned`` or
    ``orphaned``.  Abandonment paths send no input."""
    start = clock()
    last_reminder: Optional[float] = None
    try:
        while True:
            result = session.poll_once()
            if result.outcome == Outcome.RELEASE_CONFIRMED:
                out("All bot-owned keys released and verified.")
                return "released"
            if result.outcome == Outcome.NO_KEYS_OWNED:
                return "no_keys"
            if result.outcome == Outcome.RELEASE_ABANDONED:
                return "abandoned"
            if result.reason == "orphaned":
                report = session.abandon("orphaned")
                out(session.status().get("alert") or "BlueStacks closed while keys were held.")
                out(f"Abandonment report: {report.path or report.written_to}")
                return "orphaned"
            now = clock()
            if timeout_s is not None and now - start >= timeout_s:
                report = session.abandon("cli_timeout")
                out("Timed out waiting for BlueStacks. No key was released.")
                out(f"Abandonment report: {report.path or report.written_to}")
                return "abandoned_timeout"
            if last_reminder is None or now - last_reminder >= reminder_every_s:
                out(session.status().get("alert") or "Waiting to release bot-owned keys...")
                out("Press Ctrl+C to stop waiting (keys will stay held).")
                last_reminder = now
            sleep(poll_interval_s)
    except KeyboardInterrupt:
        report = session.abandon("cli_interrupt")
        out("Stopped waiting. No key was released; release the listed keys physically.")
        out(f"Abandonment report: {report.path or report.written_to}")
        return "abandoned_interrupt"
