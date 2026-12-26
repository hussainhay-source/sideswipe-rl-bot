"""Physics adapter: one stable API over the vendored PhysicsGym match.

The adapter does not claim pixel or mechanical identity with the shipped game.
It exposes what the extracted 2D simulator actually provides, plus explicit
limitations.  Raw state is plain numbers (centimetres, cm/s, radians, seconds)
so it can be logged or inspected without reaching into Box2D wrappers.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Optional

from envs.match_env import DT, MatchEnv
from actions.v1 import ACTION_LABELS, ActionV1, UNAVAILABLE_CONTROLS
from observations.v1 import (
    APPROXIMATIONS,
    OBS_DIM,
    UNAVAILABLE_VALUES,
    ObservationV1,
)
from project_paths import PROJECT_ROOT, VENDOR_ROOT, ensure_vendor_on_path

ensure_vendor_on_path()
from sideswipe.__init__ import __version__ as VENDOR_VERSION  # noqa: E402

RAW_STATE_SCHEMA = "gsb.raw_state.v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PhysicsAdapter:
    """Unified reset/step/raw-state access to the match environment."""

    schema = RAW_STATE_SCHEMA

    def __init__(
        self,
        arena: str = "longfield",
        team: str = "blue",
        opponent: str = "scripted",
        episode_seconds: float = 60.0,
        max_goals: int = 1,
        kickoff_jitter: float = 120.0,
        frame_skip: int = 1,
        opponent_policy: Any = None,
    ):
        self.env = MatchEnv(
            arena=arena,
            team=team,
            opponent=opponent,
            episode_seconds=episode_seconds,
            max_goals=max_goals,
            kickoff_jitter=kickoff_jitter,
            frame_skip=frame_skip,
            opponent_policy=opponent_policy,
        )
        self._physics_hash = _sha256(VENDOR_ROOT / "physics.json")

    # -- standard environment surface -----------------------------------
    @property
    def action_space(self):
        return self.env.action_space

    @property
    def observation_space(self):
        return self.env.observation_space

    @property
    def arena_key(self) -> str:
        return self.env.arena_key

    @property
    def agent_team(self) -> str:
        return self.env.agent_team

    @property
    def opponent_team(self) -> str:
        return self.env.opponent_team

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = self.env.reset(seed=seed, options=options)
        info = dict(info)
        info["raw_state"] = self.raw_state()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        info["raw_state"] = self.raw_state()
        return obs, float(reward), bool(terminated), bool(truncated), info

    def close(self) -> None:
        self.env.close()

    # -- state access ----------------------------------------------------
    def raw_state(self) -> dict[str, Any]:
        """Return the current raw simulation state as JSON-safe plain values."""
        snapshot = self.env.snapshot()
        return {
            "schema": self.schema,
            "units": {
                "length": "cm",
                "linear_velocity": "cm/s",
                "angular_velocity": "rad/s",
                "angle": "rad (logical team heading; physics_body_angle_rad is the Box2D body)",
                "time": "s",
                "boost": "game_fuel_units_0_to_100",
            },
            "engine": {
                "vendor": "RLS2D-PhysicsGym",
                "vendor_version": VENDOR_VERSION,
                "fixed_timestep_s": DT,
                "fixed_timestep_hz": round(1.0 / DT, 6),
                "world_gravity_cm_s2": -980.0,
                "physics_json_sha256": self._physics_hash,
            },
            "arena": {
                "key": snapshot.arena_key,
                "label": snapshot.arena_label,
                "half_width_cm": snapshot.half_width_cm,
                "ceiling_cm": snapshot.ceiling_cm,
                "goal_height_cm": snapshot.goal_height_cm,
                "goal_depth_cm": snapshot.goal_depth_cm,
                "goal_front_cm": snapshot.goal_front_cm,
                "goal_back_cm": snapshot.goal_back_cm,
                "goal_zones": {
                    team: list(zone) for team, zone in snapshot.goal_zones.items()
                },
                "goal_centres": {
                    team: list(centre) for team, centre in snapshot.goal_centres.items()
                },
            },
            "ball": snapshot.ball.as_dict(),
            "cars": {
                team: {
                    **car.as_dict(),
                    # ``angle_rad`` is the logical team heading.  Keep the real
                    # Box2D body angle separately because the vendor body stays
                    # upright for its suspension probes.
                    "physics_body_angle_rad": float(self.env.cars[team].body.angle),
                }
                for team, car in snapshot.cars.items()
            },
            "match": {
                "agent_team": snapshot.agent_team,
                "opponent_team": snapshot.opponent_team,
                "attack_direction": snapshot.attack_direction,
                "score": dict(snapshot.score),
                "max_goals": snapshot.max_goals,
                "step": snapshot.step,
                "max_steps": snapshot.max_steps,
                "elapsed_s": snapshot.elapsed_s,
                "remaining_s": snapshot.remaining_s,
                "last_touch_team": snapshot.last_touch_team,
                "possession_team": snapshot.possession_team,
                "outcome": snapshot.outcome,
                "own_goal": snapshot.own_goal,
                "terminated": snapshot.terminated,
                "truncated": snapshot.truncated,
            },
            "contact": {
                "last_touch_team": snapshot.last_touch_team,
                "possession_team": snapshot.possession_team,
                "source": "Box2D BeginContact callback",
            },
            "available_fields": {
                "ball": ["position", "linear_velocity", "angular_velocity", "radius"],
                "car": [
                    "position",
                    "linear_velocity",
                    "angle",
                    "physics_body_angle_rad",
                    "angular_velocity",
                    "grounded",
                    "boost",
                    "jumps_used",
                    "air_time",
                    "jump_thrust",
                    "air_lock",
                    "surface_normal",
                    "goal_timer",
                ],
                "match": [
                    "score",
                    "step",
                    "time",
                    "last_touch",
                    "possession",
                    "outcome",
                ],
            },
            "unavailable_fields": dict(UNAVAILABLE_VALUES),
            "approximations": dict(APPROXIMATIONS),
            "action_controls": {
                "space": "MultiDiscrete([3,2,2])",
                "labels": list(ACTION_LABELS),
                "unavailable": dict(UNAVAILABLE_CONTROLS),
            },
        }

    def snapshot(self):
        return self.env.snapshot()

    # -- declarations used in reports/tests ------------------------------
    @staticmethod
    def capabilities() -> dict[str, Any]:
        return {
            "arenas": ["basic", "longfield"],
            "teams": ["blue", "orange"],
            "opponent_modes": ["scripted", "none"],
            "observation": ObservationV1.schema,
            "observation_dimension": OBS_DIM,
            "action_space": "MultiDiscrete([3,2,2])",
            "action_count": 12,
            "fixed_timestep_hz": round(1.0 / DT, 6),
            "match_outcomes": ["win", "loss", "draw", "ongoing"],
            "scoring": "ball centre inside the defending team's goal zone",
        }

    @staticmethod
    def limitations() -> dict[str, Any]:
        return {
            "not_100_percent_game_replica": True,
            "unavailable": dict(UNAVAILABLE_VALUES),
            "approximations": dict(APPROXIMATIONS),
            "control_unavailable": dict(UNAVAILABLE_CONTROLS),
            "note": (
                "The 2D extracted simulator is authoritative for this project, "
                "but it is not proof of pixel-level or mechanical identity with "
                "the shipped game."
            ),
        }

    def provenance(self) -> dict[str, Any]:
        return {
            "project_root": str(PROJECT_ROOT),
            "vendor_root": str(VENDOR_ROOT),
            "source_manifest_present": (PROJECT_ROOT / "integration_artifacts" / "source_sha256_before.json").is_file(),
            "vendor_manifest_present": (PROJECT_ROOT / "integration_artifacts" / "vendor_sha256_after.json").is_file(),
            "physics_json_sha256": self._physics_hash,
        }

    def action_info(self) -> dict[str, Any]:
        return {
            "meanings": list(ActionV1.meanings),
            "labels": list(ACTION_LABELS),
            "unavailable": dict(UNAVAILABLE_CONTROLS),
        }

    def __repr__(self) -> str:
        return (
            f"PhysicsAdapter(arena={self.arena_key!r}, team={self.agent_team!r}, "
            f"opponent={self.env.opponent_kind!r})"
        )
