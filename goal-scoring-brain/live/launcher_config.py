"""
GSB Launcher Configuration
==========================
Stores user preferences for the GSB Live Launcher:
- Team selection (blue/orange) - recorded only: nothing observes colour
- Screen convention (own goal on the left or right of the screen) - S4: the
  setting that decides the field orientation; own goal, opponent goal and
  attack direction are derived from it (see live/orientation.py)
- Own goal / opponent goal (left/right) - kept for display and checked
  against the screen convention; a contradiction makes the config invalid
- Checkpoint path
- Window geometry
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Literal

TEAM_CHOICES = ["blue", "orange"]
GOAL_CHOICES = ["left", "right"]
#: "scfield" = S.C. Field (verified geometry; the only field live control runs on);
#: "basic_legacy" = the old ref1->ref2 span path (TEST RUN only)
FIELD_CHOICES = ["scfield", "basic_legacy"]

_PROJECT = Path(__file__).resolve().parents[1]
#: the model the launcher plays with (V10g, iteration 576) and its sha256;
#: to play another one from models/, change both values
DEFAULT_CHECKPOINT = str(_PROJECT / "models" / "v10g_iter_000576" / "checkpoints" / "policy.npz")
EXPECTED_SHA256 = "e4a718e497a844c46829fa448dfd9689ca6b433a18fbf00629d3335a63b43f79"
#: an early model (Cycle 4), kept for the regression tests
PREVIOUS_CHECKPOINT = str(_PROJECT / "models" / "cycle4_v2.npz")
PREVIOUS_SHA256 = "8ed01707a35bdef583a9b3f45c37fc5c8af494f9de7ca5c215a9fb13a6bed642"


@dataclass
class LauncherConfig:
    team: str = "blue"          # blue or orange
    own_goal: str = "left"      # left or right
    opponent_goal: str = "right"  # left or right
    checkpoint_path: str = DEFAULT_CHECKPOINT
    window_width: int = 900
    window_height: int = 700
    window_x: int = 100
    window_y: int = 100

    #: S4: "own_goal_right" or "own_goal_left"; None = not configured (no
    #: live control).  Never derived from defaults.
    screen_convention: str | None = None

    #: the field geometry of the run (shown and selectable in the launcher)
    field: str = "scfield"

    @property
    def attack_direction(self) -> float | None:
        """S4 (I-24): derived from the screen convention, not from the team.

        Screen x is field x (the view is never mirrored), so the attack
        direction points away from the own goal: -1.0 (towards -X, left)
        when the own goal is on the right, +1.0 when it is on the left.
        ``None`` when the convention is missing or invalid.
        """
        from live.orientation import FieldOrientation

        orientation = FieldOrientation(screen_convention=self.screen_convention, team_colour=self.team)
        return orientation.attack_dir if orientation.valid else None

    def orientation_problems(self) -> list[str]:
        """Every configuration problem (missing / contradictory settings)."""
        from live.orientation import orientation_from_config

        _orientation, problems = orientation_from_config(self, operator_confirmed=False)
        if self.team not in TEAM_CHOICES:
            problems.append(f"team:unknown:{self.team}")
        if self.own_goal not in GOAL_CHOICES:
            problems.append(f"own_goal:unknown:{self.own_goal}")
        if self.opponent_goal not in GOAL_CHOICES:
            problems.append(f"opponent_goal:unknown:{self.opponent_goal}")
        if self.field not in FIELD_CHOICES:
            problems.append(f"field:unknown:{self.field}")
        return sorted(set(problems))

    @property
    def is_valid(self) -> bool:
        """Validate configuration consistency (S4: includes the convention)."""
        return not self.orientation_problems()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "LauncherConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


CONFIG_PATH = Path(__file__).parent / "launcher_config.json"


def load_config() -> LauncherConfig:
    """Load configuration from disk, or return defaults."""
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            return LauncherConfig.from_dict(data)
        except (json.JSONDecodeError, OSError, TypeError):
            pass
    return LauncherConfig()


def load_config_checked() -> tuple[LauncherConfig, str | None]:
    """S9: like ``load_config`` but says why the saved file could not be used.

    Returns ``(config, error)``.  On an error the defaults are returned (they
    have no screen convention, so live control stays blocked) and the file is
    left untouched; the caller must show the error to the operator.
    """
    if not CONFIG_PATH.exists():
        return LauncherConfig(), (
            f"configuration file not found: {CONFIG_PATH}; defaults are shown and no "
            "screen convention is set - select the own-goal side and confirm it"
        )
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise TypeError("the file does not contain a JSON object")
        return LauncherConfig.from_dict(data), None
    except (json.JSONDecodeError, OSError, TypeError, ValueError) as exc:
        return LauncherConfig(), (
            f"configuration file unreadable ({type(exc).__name__}: {exc}); defaults are "
            "shown, no screen convention is set, and the file was NOT changed"
        )


def save_config(config: LauncherConfig) -> None:
    """Save configuration to disk."""
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config.to_dict(), f, indent=2, ensure_ascii=False)


def verify_checkpoint(checkpoint_path: str) -> tuple[bool, str]:
    """Verify checkpoint file exists and SHA-256 matches expected."""
    import hashlib
    p = Path(checkpoint_path)
    if not p.exists():
        return False, f"Checkpoint not found: {p}"
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        return False, f"SHA-256 mismatch: {digest} (expected {EXPECTED_SHA256})"
    return True, f"Checkpoint verified: {digest[:16]}..."