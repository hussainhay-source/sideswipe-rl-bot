"""Launcher run buttons that never take the focus from BlueStacks.

Policy B: keys reach BlueStacks only while it is the foreground window, and a
live run ends (keys released) when it is not.  A normal click on a launcher
button activates the launcher, so a KICKOFF click would end the run and a STOP
click would leave the key release waiting for BlueStacks to be in front again.

While a run is active the launcher window gets ``WS_EX_NOACTIVATE``: Windows
does not make a window with this style the foreground window when it is
clicked, so the click reaches the button and BlueStacks stays in front.  The
run buttons are classic Tk buttons with ``takefocus=0`` (no keyboard-focus
request on click).  The style is removed when the run ends.  Nothing here
sends input or moves another window.
"""

from __future__ import annotations

GWL_EXSTYLE = -20
WS_EX_NOACTIVATE = 0x08000000


def _user32():
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    long_ptr = ctypes.c_ssize_t
    user32.GetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetWindowLongPtrW.restype = long_ptr
    user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, long_ptr]
    user32.SetWindowLongPtrW.restype = long_ptr
    return user32


def no_activate(hwnd: int) -> bool:
    """Whether the window currently has ``WS_EX_NOACTIVATE``."""
    try:
        return bool(_user32().GetWindowLongPtrW(int(hwnd), GWL_EXSTYLE) & WS_EX_NOACTIVATE)
    except Exception:  # noqa: BLE001
        return False


def set_no_activate(hwnd: int, on: bool) -> bool:
    """Set or clear ``WS_EX_NOACTIVATE`` on the launcher's own top-level window.
    True when the window ends in the requested state."""
    try:
        user32 = _user32()
        style = int(user32.GetWindowLongPtrW(int(hwnd), GWL_EXSTYLE))
        wanted = (style | WS_EX_NOACTIVATE) if on else (style & ~WS_EX_NOACTIVATE)
        if wanted != style:
            user32.SetWindowLongPtrW(int(hwnd), GWL_EXSTYLE, wanted)
        return no_activate(hwnd) == bool(on)
    except Exception:  # noqa: BLE001 - reported by the caller
        return False
