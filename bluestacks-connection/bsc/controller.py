"""Controller contracts and disabled-by-default BlueStacks implementations.

Safety policy for this phase:
* DryRunController is the default and sends nothing.
* KeyboardMappingController and AdbRawTouchController require
  ``allow_live_input=True`` and are not enabled by any probe or test here.
* No code path in this audit sends a key, tap, swipe, macro, or sendevent.
* The keyboard mapping was read from BlueStacks' InputMapper config; it was not
  exercised against the game.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .config import BLUESTACKS_ADB, DEFAULT_SERIAL, GAME_PACKAGE, input_mapper_path
from .types import ControlIntent


class ControllerError(RuntimeError):
    pass


@dataclass(frozen=True)
class ControllerCapabilities:
    transport: str
    dry_run: bool
    supports_press: bool
    supports_hold: bool
    supports_multi_touch: bool
    supports_continuous_axis: bool
    supports_simultaneous_buttons: bool
    supports_emergency_release: bool
    touch_layout_available: bool
    raw_mapping_verified: bool
    raw_touch_write_available: bool
    live_input_enabled: bool
    note: str = ""


@dataclass(frozen=True)
class TouchLayout:
    """Screen-pixel touch targets in the guest Android coordinate system."""

    screen_width: int
    screen_height: int
    joystick_center_px: tuple[float, float]
    joystick_radius_px: float
    jump_center_px: tuple[float, float]
    boost_center_px: tuple[float, float]
    raw_max_x: int = 32767
    raw_max_y: int = 32767

    def to_raw(self, x_px: float, y_px: float) -> tuple[int, int]:
        raw_x = round(float(x_px) / max(1, self.screen_width - 1) * self.raw_max_x)
        raw_y = round(float(y_px) / max(1, self.screen_height - 1) * self.raw_max_y)
        return (
            max(0, min(self.raw_max_x, int(raw_x))),
            max(0, min(self.raw_max_y, int(raw_y))),
        )


class Controller(Protocol):
    @property
    def capabilities(self) -> ControllerCapabilities: ...

    def apply(self, intent: ControlIntent) -> None: ...
    def release_all(self) -> None: ...
    def close(self) -> None: ...


class DryRunController:
    """Record what would be sent; never touches the game."""

    def __init__(self) -> None:
        self.last_intent: ControlIntent | None = None
        self.applied_count = 0
        self.release_count = 0
        self.closed = False

    @property
    def capabilities(self) -> ControllerCapabilities:
        return ControllerCapabilities(
            transport="dry_run",
            dry_run=True,
            supports_press=False,
            supports_hold=False,
            supports_multi_touch=False,
            supports_continuous_axis=False,
            supports_simultaneous_buttons=False,
            supports_emergency_release=False,
            touch_layout_available=False,
            raw_mapping_verified=False,
            raw_touch_write_available=False,
            live_input_enabled=False,
            note="No input backend is called.",
        )

    def apply(self, intent: ControlIntent) -> None:
        if self.closed:
            raise ControllerError("controller is closed")
        self.last_intent = intent
        self.applied_count += 1

    def release_all(self) -> None:
        if self.closed:
            raise ControllerError("controller is closed")
        self.release_count += 1
        self.last_intent = ControlIntent(release_all=True, timestamp_s=time.perf_counter())

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# BlueStacks InputMapper keyboard mapping (host -> touch controls)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlueStacksKeymap:
    scheme_name: str
    move_up: str
    move_down: str
    move_left: str
    move_right: str
    jump: str
    boost: str
    emote: str
    reset: str
    source_path: str


def _key(value: Any) -> str:
    return str(value or "").strip()


def parse_keymap(data: dict[str, Any], source_path: str = "") -> BlueStacksKeymap:
    schemes = data.get("ControlSchemes") or []
    if not isinstance(schemes, list) or not schemes:
        raise ControllerError("InputMapper has no ControlSchemes")
    scheme = next((item for item in schemes if item.get("Selected")), schemes[0])
    controls = scheme.get("GameControls") or []
    values: dict[str, str] = {}
    for control in controls:
        kind = str(control.get("Type") or control.get("$type") or "")
        if kind.startswith("Dpad"):
            values["up"] = _key(control.get("KeyUp"))
            values["down"] = _key(control.get("KeyDown"))
            values["left"] = _key(control.get("KeyLeft"))
            values["right"] = _key(control.get("KeyRight"))
        elif kind.startswith("Tap"):
            guidance = control.get("Guidance") or {}
            label = str(guidance.get("Key") or "").lower()
            key = _key(control.get("Key"))
            if "boost" in label:
                values["boost"] = key
            elif "jump" in label:
                values["jump"] = key
            elif "emote" in label:
                values["emote"] = key
            elif "reset" in label:
                values["reset"] = key
    return BlueStacksKeymap(
        scheme_name=str(scheme.get("Name") or ""),
        move_up=values.get("up", ""),
        move_down=values.get("down", ""),
        move_left=values.get("left", ""),
        move_right=values.get("right", ""),
        jump=values.get("jump", ""),
        boost=values.get("boost", ""),
        emote=values.get("emote", ""),
        reset=values.get("reset", ""),
        source_path=source_path,
    )


def load_keymap(package: str = GAME_PACKAGE) -> BlueStacksKeymap:
    path = input_mapper_path(package)
    if not path.is_file():
        raise ControllerError(f"InputMapper config not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    return parse_keymap(data, str(path))


def _vk_for_name(name: str) -> int:
    normalized = name.strip().upper()
    aliases = {
        "SHIFT": 0x10,
        "SPACE": 0x20,
        "CTRL": 0x11,
        "ALT": 0x12,
        "ENTER": 0x0D,
        "TAB": 0x09,
        "ESC": 0x1B,
    }
    if normalized in aliases:
        return aliases[normalized]
    if len(normalized) == 1 and "A" <= normalized <= "Z":
        return ord(normalized)
    raise ControllerError(f"unsupported key name: {name!r}")


if os.name == "nt":
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _user32.GetForegroundWindow.restype = wintypes.HWND

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_void_p),
        ]

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_void_p),
        ]

    class _HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class _INPUT_UNION(ctypes.Union):
        # The union must be as large as MOUSEINPUT (32 bytes on x64), otherwise
        # SendInput rejects the 32-byte INPUT with ERROR_INVALID_PARAMETER (87).
        _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]

    class _INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("union", _INPUT_UNION)]

    _user32.SendInput.argtypes = [
        wintypes.UINT,
        ctypes.POINTER(_INPUT),
        ctypes.c_int,
    ]
    _user32.SendInput.restype = wintypes.UINT
else:  # pragma: no cover
    _user32 = None


class KeyboardMappingController:
    """Host keyboard -> BlueStacks InputMapper -> game touch controls.

    This is the preferred first controller because BlueStacks already has a
    selected mapping for the game: W/S/A/D move, Space jump, Shift boost.  The
    implementation is deliberately inert unless ``allow_live_input=True``.
    """

    def __init__(
        self,
        window_hwnd: int | None = None,
        keymap: BlueStacksKeymap | None = None,
        allow_live_input: bool = False,
        require_foreground: bool = True,
    ):
        self.window_hwnd = window_hwnd
        self.keymap = keymap or load_keymap()
        self.allow_live_input = bool(allow_live_input)
        self.require_foreground = bool(require_foreground)
        self._pressed: set[int] = set()
        self.last_intent: ControlIntent | None = None
        self.applied_count = 0
        self.closed = False

    @property
    def capabilities(self) -> ControllerCapabilities:
        return ControllerCapabilities(
            transport="bluestacks_inputmapper_keyboard",
            dry_run=not self.allow_live_input,
            supports_press=True,
            supports_hold=True,
            supports_multi_touch=False,
            supports_continuous_axis=False,
            supports_simultaneous_buttons=True,
            supports_emergency_release=True,
            touch_layout_available=False,
            raw_mapping_verified=False,
            raw_touch_write_available=False,
            live_input_enabled=self.allow_live_input,
            note="Keyboard mapping exists in InputMapper; game behavior not tested.",
        )

    def _desired_keys(self, intent: ControlIntent) -> set[int]:
        if intent.release_all:
            return set()
        keys: set[int] = set()
        if intent.steer < -0.05:
            keys.add(_vk_for_name(self.keymap.move_left))
        elif intent.steer > 0.05:
            keys.add(_vk_for_name(self.keymap.move_right))
        if intent.move_y > 0.05:
            keys.add(_vk_for_name(self.keymap.move_up))
        elif intent.move_y < -0.05:
            keys.add(_vk_for_name(self.keymap.move_down))
        if intent.jump:
            keys.add(_vk_for_name(self.keymap.jump))
        if intent.boost:
            keys.add(_vk_for_name(self.keymap.boost))
        return keys

    def _send_key(self, vk: int, down: bool) -> None:
        if not self.allow_live_input:
            return
        if self.require_foreground:
            if self.window_hwnd is None:
                raise ControllerError("window_hwnd is required when require_foreground=True")
            if int(_user32.GetForegroundWindow()) != int(self.window_hwnd):
                raise ControllerError("BlueStacks is not the foreground window; refusing input")
        flags = 0 if down else 0x0002
        event = _INPUT(
            type=1,
            union=_INPUT_UNION(ki=_KEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags, time=0, dwExtraInfo=None)),
        )
        sent = _user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(_INPUT))
        if sent != 1:
            raise ControllerError(f"SendInput failed: {ctypes.get_last_error()}")

    def _apply_live(self, desired: set[int]) -> None:
        for vk in sorted(self._pressed - desired):
            self._send_key(vk, down=False)
        for vk in sorted(desired - self._pressed):
            self._send_key(vk, down=True)
        self._pressed = set(desired)

    def apply(self, intent: ControlIntent) -> None:
        if self.closed:
            raise ControllerError("controller is closed")
        self.last_intent = intent
        self.applied_count += 1
        if intent.release_all:
            self.release_all()
            return
        desired = self._desired_keys(intent)
        if self.allow_live_input:
            self._apply_live(desired)

    def release_all(self) -> None:
        if self.allow_live_input:
            for vk in sorted(self._pressed):
                self._send_key(vk, down=False)
        self._pressed.clear()

    def tap_mapped_key(self, name: str, duration_s: float = 0.08) -> None:
        """Tap a key from the InputMapper scheme (recovery/setup helper)."""

        vk = _vk_for_name(name)
        self._send_key(vk, down=True)
        try:
            time.sleep(max(0.01, float(duration_s)))
        finally:
            self._send_key(vk, down=False)

    def panic_release(self) -> list[str]:
        """Send key-up for every mapped key, even if tracking lost a key-down."""

        errors: list[str] = []
        if self.allow_live_input:
            names = {
                self.keymap.move_up,
                self.keymap.move_down,
                self.keymap.move_left,
                self.keymap.move_right,
                self.keymap.jump,
                self.keymap.boost,
            }
            for name in sorted(names):
                if not name:
                    continue
                try:
                    self._send_key(_vk_for_name(name), down=False)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{name}: {type(exc).__name__}: {exc}")
        self._pressed.clear()
        return errors

    def close(self) -> None:
        try:
            self.panic_release()
        finally:
            self.closed = True


# ---------------------------------------------------------------------------
# Raw ADB multitouch fallback for the BlueStacks virtual touchscreen
# ---------------------------------------------------------------------------


EV_SYN = 0
EV_KEY = 1
EV_ABS = 3
SYN_REPORT = 0
BTN_TOUCH = 330
ABS_MT_SLOT = 47
ABS_MT_TOUCH_MAJOR = 48
ABS_MT_POSITION_X = 53
ABS_MT_POSITION_Y = 54
ABS_MT_TRACKING_ID = 57


@dataclass(frozen=True)
class RawTouchEvent:
    event_type: int
    code: int
    value: int

    def command(self, device: str) -> str:
        return f"sendevent {device} {self.event_type} {self.code} {self.value}"


class RawSequenceBuilder:
    """Pure event-sequence builder; this class never sends a command."""

    def __init__(self, device: str = "/dev/input/event4", raw_max: int = 32767):
        self.device = device
        self.raw_max = int(raw_max)
        self._next_tracking_id = 1

    def down(self, slot: int, x_raw: int, y_raw: int) -> list[RawTouchEvent]:
        tracking_id = self._next_tracking_id
        self._next_tracking_id = (self._next_tracking_id + 1) % 65535 or 1
        return [
            RawTouchEvent(EV_ABS, ABS_MT_SLOT, int(slot)),
            RawTouchEvent(EV_ABS, ABS_MT_TRACKING_ID, tracking_id),
            RawTouchEvent(EV_ABS, ABS_MT_TOUCH_MAJOR, 10),
            RawTouchEvent(EV_ABS, ABS_MT_POSITION_X, max(0, min(self.raw_max, int(x_raw)))),
            RawTouchEvent(EV_ABS, ABS_MT_POSITION_Y, max(0, min(self.raw_max, int(y_raw)))),
            RawTouchEvent(EV_KEY, BTN_TOUCH, 1),
            RawTouchEvent(EV_SYN, SYN_REPORT, 0),
        ]

    def move(self, slot: int, x_raw: int, y_raw: int) -> list[RawTouchEvent]:
        return [
            RawTouchEvent(EV_ABS, ABS_MT_SLOT, int(slot)),
            RawTouchEvent(EV_ABS, ABS_MT_POSITION_X, max(0, min(self.raw_max, int(x_raw)))),
            RawTouchEvent(EV_ABS, ABS_MT_POSITION_Y, max(0, min(self.raw_max, int(y_raw)))),
            RawTouchEvent(EV_SYN, SYN_REPORT, 0),
        ]

    def up(self, slot: int) -> list[RawTouchEvent]:
        return [
            RawTouchEvent(EV_ABS, ABS_MT_SLOT, int(slot)),
            RawTouchEvent(EV_ABS, ABS_MT_TRACKING_ID, -1),
            RawTouchEvent(EV_SYN, SYN_REPORT, 0),
        ]


class AdbRawTouchController:
    """Disabled-by-default raw multitouch design for BlueStacks event4.

    The event device has 16 slots and is writable by the shell on this image,
    but its coordinate mapping and game behavior were NOT exercised in this
    audit.  Do not enable it until a separate harmless validation is approved.
    """

    def __init__(
        self,
        adb: Path = BLUESTACKS_ADB,
        serial: str = DEFAULT_SERIAL,
        layout: TouchLayout | None = None,
        event_device: str = "/dev/input/event4",
        allow_live_input: bool = False,
        raw_touch_write_available: bool = False,
    ):
        self.adb = Path(adb)
        self.serial = serial
        self.layout = layout
        self.event_device = event_device
        self.allow_live_input = bool(allow_live_input)
        self.raw_touch_write_available = bool(raw_touch_write_available)
        self.sequence = RawSequenceBuilder(event_device)
        self._shell: subprocess.Popen[str] | None = None
        self._active_slots: set[int] = set()
        self._positions: dict[int, tuple[int, int]] = {}
        self.last_intent: ControlIntent | None = None

    @property
    def capabilities(self) -> ControllerCapabilities:
        live = self.allow_live_input and self.raw_touch_write_available
        return ControllerCapabilities(
            transport="bluestacks_adb_sendevent_multitouch",
            dry_run=not live,
            supports_press=True,
            supports_hold=True,
            supports_multi_touch=live,
            supports_continuous_axis=live,
            supports_simultaneous_buttons=live,
            supports_emergency_release=True,
            touch_layout_available=self.layout is not None,
            raw_mapping_verified=False,
            raw_touch_write_available=self.raw_touch_write_available,
            live_input_enabled=live,
            note="event4 has 16 MT slots; coordinate mapping and game behavior unverified.",
        )

    def _ensure_shell(self) -> None:
        if self.allow_live_input and self.raw_touch_write_available and self._shell is None:
            self._shell = subprocess.Popen(
                [str(self.adb), "-s", self.serial, "shell"],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )

    def _send(self, events: list[RawTouchEvent]) -> None:
        if not events or not self.allow_live_input or not self.raw_touch_write_available:
            return
        self._ensure_shell()
        assert self._shell is not None and self._shell.stdin is not None
        self._shell.stdin.write("\n".join(event.command(self.event_device) for event in events) + "\n")
        self._shell.stdin.flush()

    def apply(self, intent: ControlIntent) -> None:
        self.last_intent = intent
        if not self.allow_live_input:
            return
        if not self.raw_touch_write_available:
            raise ControllerError("raw touch event device is not writable")
        if intent.release_all:
            self.release_all()
            return
        if self.layout is None:
            raise ControllerError("touch layout is not available")
        desired: dict[int, tuple[int, int]] = {}
        steer = float(intent.steer)
        move_y = float(intent.move_y)
        joystick_x = self.layout.joystick_center_px[0] + steer * self.layout.joystick_radius_px
        # move_y is positive forward/up; screen Y grows downward.
        joystick_y = self.layout.joystick_center_px[1] - move_y * self.layout.joystick_radius_px
        desired[0] = self.layout.to_raw(joystick_x, joystick_y)
        if intent.jump:
            desired[1] = self.layout.to_raw(*self.layout.jump_center_px)
        if intent.boost:
            desired[2] = self.layout.to_raw(*self.layout.boost_center_px)
        events: list[RawTouchEvent] = []
        for slot, position in desired.items():
            if slot not in self._active_slots:
                events.extend(self.sequence.down(slot, *position))
                self._active_slots.add(slot)
            elif self._positions.get(slot) != position:
                events.extend(self.sequence.move(slot, *position))
            self._positions[slot] = position
        for slot in sorted(self._active_slots - set(desired)):
            events.extend(self.sequence.up(slot))
            self._active_slots.discard(slot)
            self._positions.pop(slot, None)
        self._send(events)

    def release_all(self) -> None:
        if self.allow_live_input and self.raw_touch_write_available and self._active_slots:
            self._send(
                [
                    event
                    for slot in sorted(self._active_slots)
                    for event in self.sequence.up(slot)
                ]
            )
        self._active_slots.clear()
        self._positions.clear()

    def close(self) -> None:
        try:
            self.release_all()
        finally:
            if self._shell is not None:
                try:
                    self._shell.close()
                except Exception:
                    pass
                self._shell = None
