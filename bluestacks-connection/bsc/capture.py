"""RAM-only capture sources for the BlueStacks game window.

Primary source
    :class:`PrintWindowSource` captures the BlueStacks player window into a
    GDI bitmap and crops the actual 16:9 game viewport.  It never writes an
    image or video file.

Fallback / diagnostic sources
    :class:`ScreencapSource` uses ``HD-Adb exec-out screencap`` in RAM.
    :class:`ScreenrecordSource` decodes the raw H.264 screenrecord stream through
    a Windows named pipe.  It is marked experimental because the stream has no
    trustworthy per-frame device timestamps.

No source in this module starts BlueStacks, changes settings, or sends input.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import os
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .config import (
    BLUESTACKS_ADB,
    BLUESTACKS_CONF,
    DEFAULT_SERIAL,
    WINDOW_TITLE,
    BlueStacksInstance,
    ConfigError,
    read_instance,
)
from .types import FramePacket


class CaptureError(RuntimeError):
    pass


class FrameSource(Protocol):
    name: str

    def open(self) -> None: ...
    def read(self) -> FramePacket | None: ...
    def close(self) -> None: ...


# ---------------------------------------------------------------------------
# Window discovery / geometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    class_name: str
    rect: tuple[int, int, int, int]  # left, top, width, height


@dataclass(frozen=True)
class ViewportInfo:
    window: WindowInfo
    global_rect: tuple[int, int, int, int]  # left, top, width, height
    crop_rect: tuple[int, int, int, int]  # x, y, width, height inside window

    @property
    def width(self) -> int:
        return self.global_rect[2]

    @property
    def height(self) -> int:
        return self.global_rect[3]


if os.name == "nt":
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)

    _EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    _user32.EnumWindows.argtypes = [_EnumWindowsProc, wintypes.LPARAM]
    _user32.EnumWindows.restype = wintypes.BOOL
    _user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _user32.GetWindowTextW.restype = ctypes.c_int
    _user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    _user32.GetClassNameW.restype = ctypes.c_int
    _user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    _user32.GetWindowRect.restype = wintypes.BOOL
    _user32.IsWindowVisible.argtypes = [wintypes.HWND]
    _user32.IsWindowVisible.restype = wintypes.BOOL
    _user32.IsIconic.argtypes = [wintypes.HWND]
    _user32.IsIconic.restype = wintypes.BOOL
    _user32.GetWindowDC.argtypes = [wintypes.HWND]
    _user32.GetWindowDC.restype = wintypes.HDC
    _user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    _user32.ReleaseDC.restype = ctypes.c_int
    _user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    _user32.PrintWindow.restype = wintypes.BOOL
    try:
        _user32.SetProcessDPIAware()
    except Exception:
        pass

    _gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    _gdi32.CreateCompatibleDC.restype = wintypes.HDC
    _gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    _gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    _gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    _gdi32.SelectObject.restype = wintypes.HGDIOBJ
    _gdi32.GetDIBits.argtypes = [
        wintypes.HDC,
        wintypes.HBITMAP,
        wintypes.UINT,
        wintypes.UINT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.UINT,
    ]
    _gdi32.GetDIBits.restype = ctypes.c_int
    _gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    _gdi32.DeleteObject.restype = wintypes.BOOL
    _gdi32.DeleteDC.argtypes = [wintypes.HDC]
    _gdi32.DeleteDC.restype = wintypes.BOOL
else:  # pragma: no cover - this project runs on Windows
    _user32 = None
    _gdi32 = None


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


def _window_text(hwnd: int, limit: int = 512) -> str:
    buffer = ctypes.create_unicode_buffer(limit)
    _user32.GetWindowTextW(hwnd, buffer, limit)
    return buffer.value


def _window_class(hwnd: int, limit: int = 256) -> str:
    buffer = ctypes.create_unicode_buffer(limit)
    _user32.GetClassNameW(hwnd, buffer, limit)
    return buffer.value


def _window_rect(hwnd: int) -> tuple[int, int, int, int]:
    rect = wintypes.RECT()
    if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        raise CaptureError(f"GetWindowRect failed for hwnd={hwnd}")
    return (int(rect.left), int(rect.top), int(rect.right - rect.left), int(rect.bottom - rect.top))


def find_bluestacks_window(title: str = WINDOW_TITLE) -> WindowInfo:
    """Find the main BlueStacks player window, not its keymap overlay."""

    if os.name != "nt":
        raise CaptureError("window capture is Windows-only")
    matches: list[WindowInfo] = []

    @_EnumWindowsProc
    def callback(hwnd: int, _lparam: int) -> bool:
        if not _user32.IsWindowVisible(hwnd):
            return True
        text = _window_text(hwnd)
        if text.strip() != title:
            return True
        class_name = _window_class(hwnd)
        if "Keymap" in class_name or "Overlay" in text:
            return True
        try:
            rect = _window_rect(hwnd)
        except CaptureError:
            return True
        if rect[2] > 100 and rect[3] > 100:
            matches.append(WindowInfo(int(hwnd), text, class_name, rect))
        return True

    if not _user32.EnumWindows(callback, 0):
        raise CaptureError("EnumWindows failed")
    if not matches:
        raise CaptureError(f"BlueStacks window not found (title={title!r})")
    return max(matches, key=lambda item: item.rect[2] * item.rect[3])


def viewport_for_window(
    window: WindowInfo,
    instance: BlueStacksInstance | None = None,
    conf: Path = BLUESTACKS_CONF,
) -> ViewportInfo:
    """Resolve the 16:9 game viewport inside the BlueStacks window.

    The BlueStacks window can be moved or resized independently of the GL
    settings stored in bluestacks.conf (the config is not always refreshed at
    the same time).  Prefer the live window geometry:

    * the observed content box is ``(1, 33, width - 34, height - 34)`` on the
      current BlueStacks 5 Qt player: one-pixel left/bottom border, a 33-pixel
      top title strip, and a 33-pixel right strip;
    * the resulting box must match the 1280x720 guest aspect within 2%.

    If the live geometry does not match, fall back to the config GL rect when it
    is actually inside the window.  No game pixels are modified.
    """

    instance = instance or read_instance(conf=conf)
    left, top, width, height = window.rect
    expected_aspect = float(instance.game_aspect)

    def inside(gx: int, gy: int, gw: int, gh: int) -> bool:
        return (
            gw > 0
            and gh > 0
            and gx >= left
            and gy >= top
            and gx + gw <= left + width
            and gy + gh <= top + height
        )

    candidates: list[tuple[int, int, int, int]] = []
    # Live Qt window chrome seen on this installation.  Keep the candidate only
    # if it is a 16:9 content area.
    live = (left + 1, top + 33, width - 34, height - 34)
    if live[2] > 0 and live[3] > 0:
        candidates.append(live)
    # Common alternate borders if the player theme changes.
    for border in (0, 1, 2):
        for header in (0, 33, 34):
            gx, gy = left + border, top + header
            gw, gh = width - 2 * border, height - header - border
            if gw > 0 and gh > 0:
                candidates.append((gx, gy, gw, gh))
    # Config fallback.
    candidates.append(
        (
            int(instance.gl_win_x),
            int(instance.gl_win_y),
            int(instance.viewport_width),
            int(instance.viewport_height),
        )
    )

    for gx, gy, gw, gh in candidates:
        if not inside(gx, gy, gw, gh):
            continue
        aspect = gw / max(1, gh)
        if abs(aspect - expected_aspect) <= max(0.02, expected_aspect * 0.02):
            return ViewportInfo(
                window=window,
                global_rect=(gx, gy, gw, gh),
                crop_rect=(gx - left, gy - top, gw, gh),
            )
    raise CaptureError(
        "could not find a 16:9 game viewport inside the BlueStacks window; "
        f"window={window.rect}, expected_aspect={expected_aspect:.4f}"
    )


# ---------------------------------------------------------------------------
# PrintWindow source
# ---------------------------------------------------------------------------


class PrintWindowSource:
    """Capture the BlueStacks window through GDI PrintWindow.

    PrintWindow works while the player is partially occluded, but it is not a
    compositor timestamped capture.  The returned timestamp is PC arrival time.
    """

    name = "bluestacks_printwindow"

    def __init__(
        self,
        instance: str = "Pie64",
        conf: Path = BLUESTACKS_CONF,
        title: str = WINDOW_TITLE,
        max_geometry_refresh_s: float = 0.5,
    ):
        if os.name != "nt":
            raise CaptureError("PrintWindowSource is Windows-only")
        self.instance_name = instance
        self.conf = conf
        self.title = title
        self.max_geometry_refresh_s = float(max_geometry_refresh_s)
        self._instance: BlueStacksInstance | None = None
        self._viewport: ViewportInfo | None = None
        self._hwnd: int | None = None
        self._hdc = None
        self._mdc = None
        self._bitmap = None
        self._old_bitmap = None
        self._buffer = None
        self._bitmap_info = None
        self._window_rect: tuple[int, int, int, int] | None = None
        self._next_geometry_check = 0.0
        self._index = 0
        self._open = False

    @property
    def viewport(self) -> ViewportInfo:
        if self._viewport is None:
            raise CaptureError("source is not open")
        return self._viewport

    def _allocate(self) -> None:
        assert self._hwnd is not None and self._viewport is not None
        self._release_gdi()
        self._hdc = _user32.GetWindowDC(self._hwnd)
        if not self._hdc:
            raise CaptureError(f"GetWindowDC failed for hwnd={self._hwnd}")
        width, height = self._viewport.window.rect[2], self._viewport.window.rect[3]
        self._mdc = _gdi32.CreateCompatibleDC(self._hdc)
        self._bitmap = _gdi32.CreateCompatibleBitmap(self._hdc, width, height)
        if not self._mdc or not self._bitmap:
            self._release_gdi()
            raise CaptureError("could not allocate a compatible GDI bitmap")
        self._old_bitmap = _gdi32.SelectObject(self._mdc, self._bitmap)
        self._bitmap_info = _BITMAPINFOHEADER(
            ctypes.sizeof(_BITMAPINFOHEADER),
            width,
            -height,
            1,
            32,
            0,
            width * height * 4,
            0,
            0,
            0,
            0,
        )
        self._buffer = ctypes.create_string_buffer(width * height * 4)

    def _release_gdi(self) -> None:
        if self._mdc and self._old_bitmap:
            try:
                _gdi32.SelectObject(self._mdc, self._old_bitmap)
            except Exception:
                pass
        if self._bitmap:
            try:
                _gdi32.DeleteObject(self._bitmap)
            except Exception:
                pass
        if self._mdc:
            try:
                _gdi32.DeleteDC(self._mdc)
            except Exception:
                pass
        if self._hwnd and self._hdc:
            try:
                _user32.ReleaseDC(self._hwnd, self._hdc)
            except Exception:
                pass
        self._hdc = self._mdc = self._bitmap = self._old_bitmap = self._buffer = None

    def _refresh_geometry(self) -> None:
        if self._hwnd is None:
            raise CaptureError("source is not open")
        now = time.monotonic()
        if now < self._next_geometry_check:
            return
        self._next_geometry_check = now + self.max_geometry_refresh_s
        rect = _window_rect(self._hwnd)
        if rect != self._window_rect:
            window = WindowInfo(
                self._hwnd,
                _window_text(self._hwnd),
                _window_class(self._hwnd),
                rect,
            )
            self._viewport = viewport_for_window(window, self._instance, self.conf)
            self._window_rect = rect
            self._allocate()

    def open(self) -> None:
        if self._open:
            return
        window = find_bluestacks_window(self.title)
        if _user32.IsIconic(window.hwnd):
            raise CaptureError("BlueStacks is minimized; restore the player window first")
        self._instance = read_instance(self.instance_name, self.conf)
        self._hwnd = window.hwnd
        self._window_rect = window.rect
        self._viewport = viewport_for_window(window, self._instance, self.conf)
        self._next_geometry_check = time.monotonic() + self.max_geometry_refresh_s
        self._allocate()
        self._index = 0
        self._open = True

    def read(self) -> FramePacket | None:
        if not self._open or self._hwnd is None or self._viewport is None:
            raise CaptureError("source is not open")
        self._refresh_geometry()
        assert self._mdc is not None and self._bitmap is not None and self._buffer is not None
        t0 = time.perf_counter()
        if not _user32.PrintWindow(self._hwnd, self._mdc, 2):
            raise CaptureError("PrintWindow failed; restore or refresh the BlueStacks window")
        got = _gdi32.GetDIBits(
            self._mdc,
            self._bitmap,
            0,
            self._viewport.window.rect[3],
            self._buffer,
            ctypes.byref(self._bitmap_info),
            0,
        )
        if got == 0:
            raise CaptureError("GetDIBits failed")
        now = time.perf_counter()
        full = np.frombuffer(self._buffer, dtype=np.uint8).reshape(
            self._viewport.window.rect[3], self._viewport.window.rect[2], 4
        )[:, :, :3]
        cx, cy, cw, ch = self._viewport.crop_rect
        frame = full[cy : cy + ch, cx : cx + cw].copy()
        packet = FramePacket(
            frame_index=self._index,
            timestamp_s=now,
            frame_bgr=frame,
            source=f"{self.name}:{round((now - t0) * 1000.0, 2)}ms",
            width=cw,
            height=ch,
        )
        self._index += 1
        return packet

    def close(self) -> None:
        self._release_gdi()
        self._open = False
        self._hwnd = None
        self._viewport = None


# ---------------------------------------------------------------------------
# ADB screencap fallback
# ---------------------------------------------------------------------------


def _adb_command(adb: Path, serial: str, *args: str, timeout: float = 20.0) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [str(adb), "-s", serial, *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=timeout,
    )


def decode_screencap_raw(payload: bytes) -> np.ndarray:
    """Decode Android's raw screencap stream without writing a PNG."""

    if len(payload) < 12:
        raise CaptureError("screencap returned too few bytes")
    width, height, pixel_format = (
        int.from_bytes(payload[0:4], "little"),
        int.from_bytes(payload[4:8], "little"),
        int.from_bytes(payload[8:12], "little"),
    )
    data = payload[12:]
    # Android 9 on this BlueStacks image uses a 16-byte header (extra colorspace).
    if len(data) == width * height * 4 + 4:
        data = data[4:]
    if len(data) != width * height * 4:
        raise CaptureError(
            f"unexpected screencap payload: {len(payload)} bytes, {width}x{height}, format={pixel_format}"
        )
    rgba = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


class ScreencapSource:
    """RAM-only raw screencap; slow but deterministic fallback."""

    name = "bluestacks_adb_screencap_raw"

    def __init__(
        self,
        adb: Path = BLUESTACKS_ADB,
        serial: str = DEFAULT_SERIAL,
        timeout_s: float = 20.0,
    ):
        self.adb = Path(adb)
        self.serial = serial
        self.timeout_s = float(timeout_s)
        self._open = False
        self._index = 0

    def open(self) -> None:
        if not self.adb.is_file():
            raise CaptureError(f"BlueStacks ADB not found: {self.adb}")
        result = _adb_command(self.adb, self.serial, "get-state", timeout=15)
        if result.returncode != 0 or b"device" not in result.stdout:
            message = (result.stderr or result.stdout).decode("utf-8", "replace").strip()
            raise CaptureError(f"BlueStacks ADB device {self.serial!r} is not ready: {message}")
        self._open = True

    def read(self) -> FramePacket | None:
        if not self._open:
            raise CaptureError("source is not open")
        t0 = time.perf_counter()
        result = _adb_command(self.adb, self.serial, "exec-out", "screencap", timeout=self.timeout_s)
        if result.returncode != 0:
            raise CaptureError(result.stderr.decode("utf-8", "replace") or "screencap failed")
        image = decode_screencap_raw(result.stdout)
        now = time.perf_counter()
        height, width = image.shape[:2]
        packet = FramePacket(
            frame_index=self._index,
            timestamp_s=now,
            frame_bgr=image,
            source=f"{self.name}:{round((now - t0) * 1000.0, 2)}ms",
            width=width,
            height=height,
        )
        self._index += 1
        return packet

    def close(self) -> None:
        self._open = False


# ---------------------------------------------------------------------------
# Experimental screenrecord H.264 source through a Windows named pipe
# ---------------------------------------------------------------------------

PIPE_ACCESS_OUTBOUND = 0x00000002
PIPE_TYPE_BYTE = 0x00000000
PIPE_READMODE_BYTE = 0x00000000
PIPE_WAIT = 0x00000000
ERROR_PIPE_CONNECTED = 535
ERROR_BROKEN_PIPE = 109
ERROR_NO_DATA = 232

if os.name == "nt":
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _CreateNamedPipeW = _kernel32.CreateNamedPipeW
    _CreateNamedPipeW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
    ]
    _CreateNamedPipeW.restype = wintypes.HANDLE
    _ConnectNamedPipe = _kernel32.ConnectNamedPipe
    _ConnectNamedPipe.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
    _ConnectNamedPipe.restype = wintypes.BOOL
    _WriteFile = _kernel32.WriteFile
    _WriteFile.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]
    _WriteFile.restype = wintypes.BOOL
    _CloseHandle = _kernel32.CloseHandle
    _CloseHandle.argtypes = [wintypes.HANDLE]
    _CloseHandle.restype = wintypes.BOOL
else:  # pragma: no cover
    _kernel32 = None


class _ScreenrecordPipeServer:
    def __init__(self, adb: Path, serial: str, seconds: int = 180):
        if os.name != "nt":
            raise CaptureError("screenrecord named pipes are Windows-only")
        self.adb = Path(adb)
        self.serial = serial
        self.seconds = int(seconds)
        self.name = rf"\\.\pipe\bsc_screenrecord_{os.getpid()}_{id(self)}.h264"
        self.handle = _CreateNamedPipeW(
            self.name,
            PIPE_ACCESS_OUTBOUND,
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
            1,
            1024 * 1024,
            1024 * 1024,
            0,
            None,
        )
        if self.handle in (None, wintypes.HANDLE(-1).value):
            raise CaptureError(f"CreateNamedPipeW failed: {ctypes.get_last_error()}")
        self.bytes_written = 0
        self.error = ""
        self.connected = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        process: subprocess.Popen[bytes] | None = None
        try:
            if not _ConnectNamedPipe(self.handle, None):
                error = ctypes.get_last_error()
                if error != ERROR_PIPE_CONNECTED:
                    raise OSError(error, "ConnectNamedPipe failed")
            self.connected.set()
            process = subprocess.Popen(
                [
                    str(self.adb),
                    "-s",
                    self.serial,
                    "exec-out",
                    "screenrecord",
                    "--output-format=h264",
                    "--time-limit",
                    str(self.seconds),
                    "-",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            assert process.stdout is not None
            while True:
                data = process.stdout.read(65536)
                if not data:
                    break
                written = wintypes.DWORD(0)
                if not _WriteFile(
                    self.handle,
                    ctypes.c_char_p(data),
                    len(data),
                    ctypes.byref(written),
                    None,
                ):
                    error = ctypes.get_last_error()
                    if error not in (ERROR_BROKEN_PIPE, ERROR_NO_DATA):
                        raise OSError(error, "WriteFile failed")
                    break
                self.bytes_written += int(written.value)
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            self.connected.set()
        finally:
            if process is not None:
                try:
                    process.kill()
                    process.wait(timeout=5)
                except Exception:
                    pass
            try:
                _CloseHandle(self.handle)
            except Exception:
                pass

    def close(self) -> None:
        self._thread.join(timeout=5)


class ScreenrecordSource:
    """Experimental raw-H.264 screenrecord source; frames stay in RAM."""

    name = "bluestacks_adb_screenrecord_h264_pipe"

    def __init__(
        self,
        adb: Path = BLUESTACKS_ADB,
        serial: str = DEFAULT_SERIAL,
        time_limit_s: int = 180,
    ):
        self.adb = Path(adb)
        self.serial = serial
        self.time_limit_s = int(time_limit_s)
        self._server: _ScreenrecordPipeServer | None = None
        self._cap: cv2.VideoCapture | None = None
        self._index = 0
        self._open = False

    def open(self) -> None:
        if not self.adb.is_file():
            raise CaptureError(f"BlueStacks ADB not found: {self.adb}")
        self._server = _ScreenrecordPipeServer(self.adb, self.serial, self.time_limit_s)
        self._server.start()
        time.sleep(0.05)
        self._cap = cv2.VideoCapture(self._server.name, cv2.CAP_FFMPEG)
        if self._cap is None or not self._cap.isOpened():
            self.close()
            raise CaptureError("OpenCV/FFmpeg could not open the screenrecord named pipe")
        self._open = True

    def read(self) -> FramePacket | None:
        if not self._open or self._cap is None:
            raise CaptureError("source is not open")
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        now = time.perf_counter()
        height, width = frame.shape[:2]
        packet = FramePacket(
            frame_index=self._index,
            timestamp_s=now,
            frame_bgr=frame,
            source=f"{self.name}:{self._server.bytes_written if self._server else 0}bytes",
            width=width,
            height=height,
        )
        self._index += 1
        return packet

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._server is not None:
            self._server.close()
            self._server = None
        self._open = False
