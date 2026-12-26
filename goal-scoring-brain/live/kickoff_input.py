"""Operator hotkeys from Windows keyboard events: F9 (kickoff mark) and F10 (stop).

Incident 2026-12-06: F9 never registered in any of 17 runs, while F10 (read the
same way, ``GetAsyncKeyState``) did.  Polling the key state cannot tell *why* a
key never arrives, and it misses a tap shorter than one loop iteration.  This
module adds an event path:

* ``LowLevelKeyboardListener``: a ``WH_KEYBOARD_LL`` observer on its own thread.
  It is passive: every event is passed on with ``CallNextHookEx``; it never
  blocks, swallows or sends a key, so F9 / F10 reach BlueStacks and the
  existing F10 poll exactly as before.
* ``OperatorKeyEvents``: one thread-safe record that the launcher and the runner
  both read (each with its own cursor), so the launcher's acknowledgement and
  the runner's kickoff mark come from the same event.
* ``PressTracker``: key-down while up = a press; key-down while held = an
  auto-repeat; key-up = a release; injected (synthetic) events never count.
* ``KickoffKeyCheck``: before a live start, proves that the operator's F9
  reaches Windows on this keyboard, and explains it when it does not (e.g. a
  laptop action key that sends another key, or nothing, unless Fn is held).

Privacy: only F9 / F10 and non-character special keys (F1-F24, media, volume,
browser and launch keys) are recorded, as key codes and times.  Letters,
digits and text keys are never recorded.  Nothing is written to disk here.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

VK_F9 = 0x78
VK_F10 = 0x79
F9_SCAN_CODE = 0x43  # set-1 scan code of the F9 key position
WATCHED_VKS = (VK_F9, VK_F10)
WH_KEYBOARD_LL = 13
LLKHF_INJECTED = 0x10
LLKHF_UP = 0x80
WM_QUIT = 0x0012
EVENT_LIMIT = 512  # memory bound of the shared record (not a behaviour limit)

_MEDIA_NAMES = {
    0xA6: "BROWSER_BACK", 0xA7: "BROWSER_FORWARD", 0xA8: "BROWSER_REFRESH", 0xA9: "BROWSER_STOP",
    0xAA: "BROWSER_SEARCH", 0xAB: "BROWSER_FAVORITES", 0xAC: "BROWSER_HOME", 0xAD: "VOLUME_MUTE",
    0xAE: "VOLUME_DOWN", 0xAF: "VOLUME_UP", 0xB0: "MEDIA_NEXT_TRACK", 0xB1: "MEDIA_PREV_TRACK",
    0xB2: "MEDIA_STOP", 0xB3: "MEDIA_PLAY_PAUSE", 0xB4: "LAUNCH_MAIL", 0xB5: "LAUNCH_MEDIA_SELECT",
    0xB6: "LAUNCH_APP1", 0xB7: "LAUNCH_APP2",
}


def is_special_vk(vk: int) -> bool:
    """Non-character keys only: F1-F24 and the media / volume / browser / launch keys."""
    return 0x70 <= int(vk) <= 0x87 or 0xA6 <= int(vk) <= 0xB7


def vk_name(vk: int) -> str:
    vk = int(vk)
    if 0x70 <= vk <= 0x87:
        return f"F{vk - 0x6F}"
    return _MEDIA_NAMES.get(vk, f"VK_{vk:#04x}")


def _recordable(vk: int, scan: int) -> bool:
    return int(vk) in WATCHED_VKS or is_special_vk(vk) or int(scan) == F9_SCAN_CODE


@dataclass(frozen=True)
class KeyEvent:
    seq: int
    vk: int
    down: bool
    t: float
    injected: bool = False
    scan: int = 0


class OperatorKeyEvents:
    """The shared, thread-safe record of operator key events (see module doc)."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._events: deque[KeyEvent] = deque(maxlen=EVENT_LIMIT)
        self._seq = 0
        self.listener_state = "not_started"  # not_started / active / unavailable / stopped
        self.listener_problem = ""

    def record(self, vk: int, down: bool, *, injected: bool = False, scan: int = 0,
               t: Optional[float] = None) -> None:
        """Called from the hook thread (or a test).  Ignores every other key."""
        if not _recordable(vk, scan):
            return
        stamp = float(self._clock() if t is None else t)
        with self._lock:
            self._seq += 1
            self._events.append(KeyEvent(self._seq, int(vk), bool(down), stamp, bool(injected), int(scan)))

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq

    def events_after(self, seq: int) -> tuple[list[KeyEvent], int]:
        """Events newer than ``seq`` and the new cursor (each reader keeps its own)."""
        with self._lock:
            return [e for e in self._events if e.seq > seq], self._seq

    def status(self) -> dict[str, Any]:
        return {"listener": self.listener_state, "problem": self.listener_problem or None}


class PressTracker:
    """Presses of one key from its events (auto-repeat and injected events never count)."""

    def __init__(self, vk: int) -> None:
        self.vk = int(vk)
        self.down = False
        self.presses = 0
        self.repeats = 0
        self.releases = 0
        self.releases_without_press = 0
        self.injected = 0

    def feed(self, event: KeyEvent) -> bool:
        """True when ``event`` is a new physical press of this key."""
        if event.vk != self.vk:
            return False
        if event.injected:
            self.injected += 1
            return False
        if event.down:
            if self.down:
                self.repeats += 1
                return False
            self.down = True
            self.presses += 1
            return True
        if self.down:
            self.releases += 1
        else:
            self.releases_without_press += 1
        self.down = False
        return False

    def summary(self) -> dict[str, int]:
        return {"presses": self.presses, "repeats": self.repeats, "releases": self.releases,
                "releases_without_press": self.releases_without_press, "injected": self.injected}


def other_key_hint(other_keys: dict[str, int]) -> str:
    """Plain language for special keys that arrived instead of F9."""
    if not other_keys:
        return ""
    names = ", ".join(sorted(other_keys))
    return (f"Windows received {names} instead of F9: on this laptop F9 is an action key - "
            "hold Fn and press F9")


class KickoffKeyCheck:
    """Launcher pre-start check: does the operator's F9 reach Windows here?"""

    def __init__(self, events: Optional[OperatorKeyEvents], poll: Optional[Callable[[], bool]] = None) -> None:
        self.events = events
        self.cursor = events.seq if events is not None else 0
        self.f9 = PressTracker(VK_F9)
        self.poll = poll
        self._poll_down = bool(poll()) if poll is not None else False
        self.passed_via: Optional[str] = None
        self.other_keys: dict[str, int] = {}

    @property
    def passed(self) -> bool:
        return self.passed_via is not None

    def update(self) -> None:
        if self.events is not None:
            evs, self.cursor = self.events.events_after(self.cursor)
            for e in evs:
                if self.f9.feed(e):
                    self.passed_via = self.passed_via or "keyboard_event"
                elif e.down and not e.injected and e.vk not in WATCHED_VKS:
                    name = vk_name(e.vk)
                    self.other_keys[name] = self.other_keys.get(name, 0) + 1
        if self.poll is not None:
            now = bool(self.poll())
            if now and not self._poll_down:
                self.passed_via = self.passed_via or "key_state"
            self._poll_down = now

    def text(self) -> str:
        if self.passed:
            return "Kickoff key check: F9 detected on this keyboard - OK"
        listener = self.events.status() if self.events is not None else {"listener": "unavailable"}
        parts = ["Kickoff key check: press F9 once now (any window) - not detected yet"]
        hint = other_key_hint(self.other_keys)
        if hint:
            parts.append(hint)
        if listener.get("listener") != "active":
            parts.append(f"keyboard listener {listener.get('listener')}"
                         + (f" ({listener['problem']})" if listener.get("problem") else "")
                         + "; F9 is read from the key state only")
        return "; ".join(parts)

    def blocker(self) -> Optional[str]:
        if self.passed:
            return None
        hint = other_key_hint(self.other_keys)
        return ("Press F9 once in the launcher to check the kickoff key (START BOT needs proof that F9 "
                "reaches Windows on this keyboard)." + (" " + hint + "." if hint else
                                                        " If nothing happens, hold Fn and press F9."))


class LowLevelKeyboardListener:
    """Passive ``WH_KEYBOARD_LL`` observer (see module doc).  Windows only."""

    def __init__(self, events: OperatorKeyEvents) -> None:
        self.events = events
        self._thread: Optional[threading.Thread] = None
        self._thread_id = 0
        self._ready = threading.Event()
        self._proc = None  # keep the ctypes callback alive

    def start(self, timeout_s: float = 2.0) -> bool:
        if self._thread is not None:
            return self.events.listener_state == "active"
        self._thread = threading.Thread(target=self._run, name="gsb-operator-keys", daemon=True)
        self._thread.start()
        self._ready.wait(timeout_s)
        if not self._ready.is_set():
            self.events.listener_state = "unavailable"
            self.events.listener_problem = "listener did not start in time"
        return self.events.listener_state == "active"

    def stop(self, timeout_s: float = 1.0) -> None:
        thread = self._thread
        if thread is None:
            return
        try:
            import ctypes

            if self._thread_id:
                ctypes.WinDLL("user32").PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
        except Exception:  # noqa: BLE001 - daemon thread; it ends with the process
            pass
        thread.join(timeout_s)

    def _run(self) -> None:  # pragma: no cover - needs a Windows desktop session
        events = self.events
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.WinDLL("user32", use_last_error=True)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            lresult = ctypes.c_ssize_t
            hookproc = ctypes.WINFUNCTYPE(lresult, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)

            class KBDLLHOOKSTRUCT(ctypes.Structure):
                _fields_ = [("vkCode", wintypes.DWORD), ("scanCode", wintypes.DWORD), ("flags", wintypes.DWORD),
                            ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

            user32.SetWindowsHookExW.argtypes = [ctypes.c_int, hookproc, wintypes.HINSTANCE, wintypes.DWORD]
            user32.SetWindowsHookExW.restype = wintypes.HHOOK
            user32.CallNextHookEx.argtypes = [wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
            user32.CallNextHookEx.restype = lresult
            user32.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]
            user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
            user32.GetMessageW.restype = wintypes.BOOL
            user32.PeekMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT,
                                            wintypes.UINT, wintypes.UINT]
            kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
            kernel32.GetModuleHandleW.restype = wintypes.HMODULE
            record = events.record

            def proc(n_code: int, w_param: int, l_param: int) -> int:
                try:
                    if n_code == 0:
                        k = ctypes.cast(l_param, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                        if _recordable(k.vkCode, k.scanCode):
                            record(k.vkCode, not (k.flags & LLKHF_UP), injected=bool(k.flags & LLKHF_INJECTED),
                                   scan=k.scanCode)
                except Exception:  # noqa: BLE001 - never disturb the keyboard
                    pass
                return user32.CallNextHookEx(None, n_code, w_param, l_param)  # always pass the key on

            self._proc = hookproc(proc)
            self._thread_id = kernel32.GetCurrentThreadId()
            msg = wintypes.MSG()
            user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)  # create the queue before stop() can post
            hook = user32.SetWindowsHookExW(WH_KEYBOARD_LL, self._proc, kernel32.GetModuleHandleW(None), 0)
            if not hook:
                events.listener_state = "unavailable"
                events.listener_problem = f"SetWindowsHookExW failed (error {ctypes.get_last_error()})"
                self._ready.set()
                return
            events.listener_state = "active"
            self._ready.set()
            try:
                while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                    pass
            finally:
                user32.UnhookWindowsHookEx(hook)
                events.listener_state = "stopped"
        except Exception as exc:  # noqa: BLE001 - reported, never raised into the caller
            events.listener_state = "unavailable"
            events.listener_problem = f"{type(exc).__name__}: {exc}"
            self._ready.set()


def foreground_info() -> dict[str, Any]:
    """Which process owns the foreground window (process file name and window
    class only - never the window title).  Read-only; used when focus is lost."""
    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32")
        kernel32 = ctypes.WinDLL("kernel32")
        user32.GetForegroundWindow.restype = wintypes.HWND
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return {"process": None, "window_class": None}
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        cls = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cls, 256)
        name = None
        kernel32.OpenProcess.restype = wintypes.HANDLE
        handle = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
        if handle:
            try:
                buf = ctypes.create_unicode_buffer(1024)
                size = wintypes.DWORD(1024)
                if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                    name = Path(buf.value).name
            finally:
                kernel32.CloseHandle(handle)
        return {"process": name, "window_class": cls.value or None}
    except Exception as exc:  # noqa: BLE001
        return {"error": type(exc).__name__}
