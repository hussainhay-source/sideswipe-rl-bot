"""Windows focus and emergency-key helpers for the live Chaser.

No game input is sent here.  These helpers only bring the BlueStacks window to
the foreground and read the global F10 key state.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

_user32.GetForegroundWindow.restype = wintypes.HWND
_user32.SetForegroundWindow.argtypes = [wintypes.HWND]
_user32.SetForegroundWindow.restype = wintypes.BOOL
_user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
_user32.ShowWindow.restype = wintypes.BOOL
_user32.BringWindowToTop.argtypes = [wintypes.HWND]
_user32.BringWindowToTop.restype = wintypes.BOOL
_user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
_user32.GetWindowThreadProcessId.restype = wintypes.DWORD
_user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
_user32.AttachThreadInput.restype = wintypes.BOOL
_user32.keybd_event.argtypes = [wintypes.BYTE, wintypes.BYTE, wintypes.DWORD, ctypes.c_void_p]
_user32.keybd_event.restype = None
_user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
_user32.GetAsyncKeyState.restype = ctypes.c_short
_kernel32.GetCurrentThreadId.restype = wintypes.DWORD

VK_F10 = 0x79
VK_MENU = 0x12
SW_RESTORE = 9


def foreground_hwnd() -> int | None:
    hwnd = _user32.GetForegroundWindow()
    return int(hwnd) if hwnd else None


def is_foreground(hwnd: int) -> bool:
    return foreground_hwnd() == int(hwnd)


def _alt_tap(down: bool) -> None:
    _user32.keybd_event(VK_MENU, 0, 0 if down else 0x0002, None)


def force_foreground(hwnd: int) -> bool:
    """Best-effort foreground switch; the Alt tap releases the Windows lock."""

    hwnd = int(hwnd)
    _user32.ShowWindow(hwnd, SW_RESTORE)
    _alt_tap(True)
    try:
        if _user32.SetForegroundWindow(hwnd):
            return True
        current = _kernel32.GetCurrentThreadId()
        target = _user32.GetWindowThreadProcessId(hwnd, None)
        if target and target != current:
            attached = bool(_user32.AttachThreadInput(current, target, True))
            try:
                _user32.BringWindowToTop(hwnd)
                return bool(_user32.SetForegroundWindow(hwnd))
            finally:
                if attached:
                    _user32.AttachThreadInput(current, target, False)
        return False
    finally:
        _alt_tap(False)


def f10_pressed() -> bool:
    """Read the global F10 state without consuming it."""

    return bool(_user32.GetAsyncKeyState(VK_F10) & 0x8000)


def _release(controller) -> list[str]:
    panic = getattr(controller, "panic_release", None)
    if callable(panic):
        result = panic()
        return list(result or [])
    controller.release_all()
    return []


def emergency_release(controller, hwnd: int | None = None) -> None:
    """Release every held key, retrying after a best-effort focus switch."""

    errors: list[str] = []
    try:
        errors.extend(_release(controller))
    except Exception as exc:  # noqa: BLE001
        errors.append(f"{type(exc).__name__}: {exc}")
    if hwnd is not None and not is_foreground(hwnd):
        force_foreground(hwnd)
        try:
            errors.extend(_release(controller))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{type(exc).__name__}: {exc}")
    if errors:
        raise RuntimeError("; ".join(errors))
