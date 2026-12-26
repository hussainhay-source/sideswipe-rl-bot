"""Read-only discovery of the installed BlueStacks runtime.

Nothing here launches BlueStacks, changes its settings, or sends input.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


BLUESTACKS_ROOT = Path(r"C:\Program Files\BlueStacks_nxt")
BLUESTACKS_PLAYER = BLUESTACKS_ROOT / "HD-Player.exe"
BLUESTACKS_ADB = BLUESTACKS_ROOT / "HD-Adb.exe"
BLUESTACKS_CONF = Path(r"C:\ProgramData\BlueStacks_nxt\bluestacks.conf")
INPUT_MAPPER_DIR = Path(r"C:\ProgramData\BlueStacks_nxt\Engine\UserData\InputMapper")

GAME_PACKAGE = "com.Psyonix.RL2D"
GAME_ACTIVITY = "com.epicgames.ue4.GameActivity"
WINDOW_TITLE = "BlueStacks App Player"
PLAYER_PROCESS = "HD-Player"
DEFAULT_SERIAL = "emulator-5554"

REPO_ROOT = Path(__file__).resolve().parents[2]
YOLO_WEIGHTS = REPO_ROOT / "vision" / "best.pt"
TRACKER_CORE = REPO_ROOT / "vision" / "tracker_core.py"

DEFAULT_VIEWPORT_WIDTH = 1600
DEFAULT_VIEWPORT_HEIGHT = 900


class ConfigError(RuntimeError):
    pass


def parse_conf(path: Path = BLUESTACKS_CONF) -> dict[str, str]:
    """Parse the flat ``key="value"`` BlueStacks configuration file."""

    if not path.is_file():
        raise ConfigError(f"BlueStacks config not found: {path}")
    values: dict[str, str] = {}
    pattern = re.compile(r'^\s*([^=\s]+)\s*=\s*"(.*)"\s*$')
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.match(line)
        if match:
            values[match.group(1)] = match.group(2)
    return values


def active_instance(values: dict[str, str], fallback: str = "Pie64") -> str:
    if fallback:
        marker = f"bst.instance.{fallback}."
        if any(key.startswith(marker) for key in values):
            return fallback
    candidates = sorted(
        {
            key.split(".", 3)[2]
            for key in values
            if key.startswith("bst.instance.") and key.count(".") >= 3
        }
    )
    if not candidates:
        raise ConfigError("no BlueStacks instance found in bluestacks.conf")
    return candidates[0]


def instance_value(values: dict[str, str], instance: str, name: str) -> str | None:
    return values.get(f"bst.instance.{instance}.{name}")


@dataclass(frozen=True)
class BlueStacksInstance:
    name: str
    display_name: str
    adb_port: int
    fb_width: int
    fb_height: int
    max_fps: int
    game_controls_enabled: bool
    enable_root_access: bool
    gl_win_x: int
    gl_win_y: int
    gl_win_height: int
    graphics_engine: str
    graphics_renderer: str

    @property
    def game_aspect(self) -> float:
        return self.fb_width / max(1, self.fb_height)

    @property
    def viewport_width(self) -> int:
        return round(self.gl_win_height * self.game_aspect)

    @property
    def viewport_height(self) -> int:
        return int(self.gl_win_height)


def read_instance(instance: str = "Pie64", conf: Path = BLUESTACKS_CONF) -> BlueStacksInstance:
    values = parse_conf(conf)
    name = active_instance(values, fallback=instance)
    get = lambda key: instance_value(values, name, key)  # noqa: E731

    def as_int(key: str, default: int) -> int:
        raw = get(key)
        try:
            return int(str(raw))
        except (TypeError, ValueError):
            return default

    def as_bool(key: str, default: bool = False) -> bool:
        raw = get(key)
        if raw is None:
            return default
        return str(raw).strip().lower() in {"1", "true", "yes", "on"}

    return BlueStacksInstance(
        name=name,
        display_name=get("display_name") or WINDOW_TITLE,
        adb_port=as_int("adb_port", 5555),
        fb_width=as_int("fb_width", 1280),
        fb_height=as_int("fb_height", 720),
        max_fps=as_int("max_fps", 60),
        game_controls_enabled=as_bool("game_controls_enabled", False),
        enable_root_access=as_bool("enable_root_access", False),
        gl_win_x=as_int("gl_win_x", 0),
        gl_win_y=as_int("gl_win_y", 0),
        gl_win_height=as_int("gl_win_height", DEFAULT_VIEWPORT_HEIGHT),
        graphics_engine=get("graphics_engine") or "",
        graphics_renderer=get("graphics_renderer") or "",
    )


def input_mapper_path(package: str = GAME_PACKAGE) -> Path:
    return INPUT_MAPPER_DIR / f"{package}.cfg"


def read_input_mapper(package: str = GAME_PACKAGE) -> dict[str, Any]:
    path = input_mapper_path(package)
    if not path.is_file():
        raise ConfigError(f"InputMapper config not found: {path}")
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def blueStacks_adb_version(adb: Path = BLUESTACKS_ADB) -> str:
    if not adb.is_file():
        raise ConfigError(f"BlueStacks ADB not found: {adb}")
    result = subprocess.run(
        [str(adb), "version"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=15,
    )
    text = (result.stdout + result.stderr).decode("utf-8", "replace").strip()
    return text.splitlines()[0] if text else "unknown"


def adb_devices(adb: Path = BLUESTACKS_ADB) -> str:
    if not adb.is_file():
        raise ConfigError(f"BlueStacks ADB not found: {adb}")
    result = subprocess.run(
        [str(adb), "devices", "-l"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=15,
    )
    return (result.stdout + result.stderr).decode("utf-8", "replace").strip()
