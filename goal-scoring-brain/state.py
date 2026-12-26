"""Typed, plain-number snapshots of the simulated match.

A snapshot is intentionally separate from the Box2D bodies so that observation,
reward and evaluation code cannot accidentally mutate physics state.  All
positions are centimetres, velocities are centimetres/second and angles are
radians, matching PhysicsGym.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class BallSnapshot:
    x_cm: float
    y_cm: float
    vx_cm_s: float
    vy_cm_s: float
    angular_velocity_rad_s: float
    radius_cm: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class CarSnapshot:
    team: str
    x_cm: float
    y_cm: float
    vx_cm_s: float
    vy_cm_s: float
    angle_rad: float
    angular_velocity_rad_s: float
    grounded: bool
    boost: float
    jumps_used: int
    air_time_s: float
    jump_thrust_s: float
    air_lock_s: float
    normal_x: float
    normal_y: float
    goal_timer_s: float
    #: 0 -> 1 through a turnaround (the game's yaw turn; 0 when not turning)
    turn_progress: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MatchSnapshot:
    arena_key: str
    arena_label: str
    half_width_cm: float
    ceiling_cm: float
    goal_height_cm: float
    goal_depth_cm: float
    goal_front_cm: float
    goal_back_cm: float
    goal_zones: dict[str, tuple[float, float, float, float]]
    goal_centres: dict[str, tuple[float, float]]
    ball: BallSnapshot
    cars: dict[str, CarSnapshot]
    score: dict[str, int]
    max_goals: int
    dt_s: float
    step: int
    max_steps: int
    elapsed_s: float
    remaining_s: float
    agent_team: str
    opponent_team: str
    attack_direction: float
    last_touch_team: str | None
    possession_team: str | None
    outcome: str
    own_goal: bool
    terminated: bool
    truncated: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# ----------------------------------------------------------------------
# Observation V2 additions.  The V1 dataclasses above are untouched.
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class MechanicsSnapshot:
    """The Action V2 mechanic state of one car.

    Every field is a *past* quantity: the value at the end of the step that
    was just simulated.  Nothing here depends on a future action or a future
    simulation state.
    """

    jumps_used: int
    flip_available: bool
    dodge_timer_s: float
    air_roll_time_s: float
    air_control_time_s: float
    stall_count: int
    flip_reset_count: int
    recovery_landings: int
    rejected_jump_count: int
    rejected_boost_count: int
    air_time_s: float
    jump_thrust_s: float
    boost_fuel: float
    grounded: bool

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ShotSnapshot:
    """What the shot layer did, and what it did not manage to do."""

    last_shot_type: str          # "none" | "red" | "gold" | "purple"
    last_shot_executed: bool
    last_shot_success: bool
    last_shot_aimed_at_goal: bool
    last_shot_step: int
    last_shot_failure_reason: str
    shots_executed: int
    shots_by_type: dict[str, int]
    last_contact_zone: str       # "none"|"nose"|"rear"|"wheels"|"roof"|"side"
    last_contact_team: str | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MatchSnapshotV2:
    """A V1 snapshot plus the mechanic and shot state needed by Observation V2."""

    base: MatchSnapshot
    mechanics: dict[str, MechanicsSnapshot]
    shot: ShotSnapshot

    @property
    def ball(self) -> BallSnapshot:
        return self.base.ball

    @property
    def cars(self) -> dict[str, CarSnapshot]:
        return self.base.cars

    def as_dict(self) -> dict[str, Any]:
        return {
            "base": self.base.as_dict(),
            "mechanics": {k: v.as_dict() for k, v in self.mechanics.items()},
            "shot": self.shot.as_dict(),
        }
