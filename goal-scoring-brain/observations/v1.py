"""Observation V1: a fixed, documented vector built from real simulator state.

Every numeric field below is computed from a :class:`state.MatchSnapshot` or
from the selected arena spec.  No sensor that PhysicsGym does not expose is
invented, and no unavailable value is padded with zero.  Unavailable features
are listed explicitly in :data:`UNAVAILABLE_VALUES`.

Normalisation
-------------
* positions: centimetres / arena half-width (x) or ceiling (y)
* linear velocities: cm/s / the matching hard speed cap
* angular velocities: rad/s / the cap used by the existing 19-value observation
* distances: cm / arena diagonal
* angles: sine/cosine of the actual world-frame angle, except the velocity
  angle of a zero ball velocity, which is encoded as ``(0, 0)`` because a zero
  vector has no direction (documented, not a fabricated measurement).
* scores: goals / ``max_goals``
* time: fraction of the episode elapsed/remaining

The output is clipped to the environment's ``Box(-10, 10)`` observation space.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from gymnasium import spaces

from actions.v1 import MOVE_VALUES  # noqa: F401  (kept for schema discoverability)
from project_paths import ensure_vendor_on_path
from state import MatchSnapshot

ensure_vendor_on_path()
from sideswipe.data import CFG  # noqa: E402  (path bootstrap must happen first)

CAR_HARD = float(CFG["vehicle"]["drive"]["hard_velocity_cap_cm_s"])
BALL_HARD = float(CFG["ball"]["hard_velocity_cap_cm_s"])
CAR_ANGVEL_NORM = 62.8
BALL_ANGVEL_NORM = 8.0

FEATURE_NAMES: tuple[str, ...] = (
    "agent_is_orange",
    "opponent_is_orange",
    "arena_is_basic",
    "arena_is_longfield",
    "attack_direction",
    "agent_x",
    "agent_y",
    "agent_vx",
    "agent_vy",
    "agent_heading_sin",
    "agent_heading_cos",
    "agent_angvel",
    "agent_grounded",
    "agent_boost",
    "agent_jumps_used",
    "agent_air_time",
    "agent_air_lock",
    "agent_jump_thrust",
    "agent_normal_x",
    "agent_normal_y",
    "opponent_x",
    "opponent_y",
    "opponent_vx",
    "opponent_vy",
    "opponent_heading_sin",
    "opponent_heading_cos",
    "opponent_angvel",
    "opponent_grounded",
    "opponent_boost",
    "opponent_jumps_used",
    "opponent_air_time",
    "opponent_air_lock",
    "opponent_jump_thrust",
    "opponent_normal_x",
    "opponent_normal_y",
    "ball_x",
    "ball_y",
    "ball_vx",
    "ball_vy",
    "ball_angvel",
    "ball_agent_dx",
    "ball_agent_dy",
    "ball_agent_dvx",
    "ball_agent_dvy",
    "ball_agent_distance",
    "ball_agent_bearing_sin",
    "ball_agent_bearing_cos",
    "ball_attack_goal_dx",
    "ball_attack_goal_dy",
    "ball_attack_goal_distance",
    "ball_attack_goal_bearing_sin",
    "ball_attack_goal_bearing_cos",
    "ball_own_goal_dx",
    "ball_own_goal_dy",
    "ball_own_goal_distance",
    "agent_attack_goal_distance",
    "attack_goal_center_x",
    "attack_goal_center_y",
    "own_goal_center_x",
    "own_goal_center_y",
    "attack_goal_inward_x",
    "own_goal_inward_x",
    "score_agent",
    "score_opponent",
    "score_diff",
    "time_elapsed",
    "time_remaining",
    "last_touch_agent",
    "last_touch_opponent",
    "possession_agent",
    "possession_opponent",
    "agent_speed",
    "opponent_speed",
    "ball_speed",
    "ball_radius",
    "goal_height",
    "goal_depth",
    "ceiling_height",
    "half_width",
    "outcome_win",
    "outcome_loss",
    "outcome_draw",
    "agent_attack_goal_forward_speed",
    "ball_attack_goal_forward_speed",
    "agent_to_ball_forward_speed",
    "opponent_to_ball_forward_speed",
    "ball_attack_goal_angle_sin",
    "ball_attack_goal_angle_cos",
)

OBS_DIM = len(FEATURE_NAMES)
OBSERVATION_SCHEMA = "gsb.observation.v1"

# These are intentionally absent from Observation V1.  They are not zero-filled
# because doing so would make the agent believe it observed something real.
UNAVAILABLE_VALUES: dict[str, str] = {
    "boost_pad_locations_and_state": "PhysicsGym has no boost pads or pickup events.",
    "game_input_history": "The physics package does not expose a replay/input buffer.",
    "exact_dodge_cooldown": (
        "Vehicle exposes jumps_used, air_lock and air_time, but not a separate "
        "exact dodge-cooldown timer."
    ),
    "future_ball_trajectory": "No trajectory predictor is implemented or assumed.",
    "camera_screen_coordinates": "Observation V1 is world-space; camera calibration is absent.",
    "opponent_intent_or_hidden_controls": "Only the visible car state and physics are available.",
}

APPROXIMATIONS: dict[str, str] = {
    "arena_outline": (
        "Rectangle-with-goal-notch reconstruction from cooked static-mesh bounds; "
        "the exact cooked spline chains are not available."
    ),
    "car_ground_contact": (
        "PhysicsGym uses four raycast suspension probes and a kinematic car, not "
        "the game's full suspension/rigid-body stack."
    ),
    "goal_line": "Goal detection uses the ball centre inside the arena goal zone.",
    "roll": "Action V1 does not expose roll; the control adapter sends zero.",
    "team_heading": (
        "CarSnapshot.angle_rad is the logical team heading (0 for blue, pi for "
        "orange). The vendored Box2D body stays at 0 because its suspension "
        "probes assume an upright body; the real body angle is exposed in the "
        "PhysicsAdapter raw state."
    ),
}


def _clip(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"non-finite observation value: {value!r}")
    return float(np.clip(value, -10.0, 10.0))


def _unit(dx: float, dy: float) -> tuple[float, float]:
    n = math.hypot(dx, dy)
    if n < 1e-9:
        return 0.0, 0.0
    return dx / n, dy / n


def _relative_angle_sin_cos(dx: float, dy: float, reference: float) -> tuple[float, float]:
    """Angle of a world vector relative to a heading, as sin/cos."""
    if math.hypot(dx, dy) < 1e-9:
        # A zero relative vector has no angle.  Encode that explicitly.
        return 0.0, 0.0
    angle = math.atan2(dy, dx) - reference
    return math.sin(angle), math.cos(angle)


class ObservationV1:
    """Build the 88-value world-space observation vector."""

    schema = OBSERVATION_SCHEMA
    feature_names = FEATURE_NAMES
    dimension = OBS_DIM

    @staticmethod
    def space() -> spaces.Box:
        return spaces.Box(-10.0, 10.0, shape=(OBS_DIM,), dtype=np.float32)

    @classmethod
    def build(cls, snapshot: MatchSnapshot) -> np.ndarray:
        agent = snapshot.cars[snapshot.agent_team]
        opponent = snapshot.cars[snapshot.opponent_team]
        ball = snapshot.ball
        half = snapshot.half_width_cm
        ceiling = snapshot.ceiling_cm
        diag = math.hypot(2.0 * half, ceiling) or 1.0
        attack_dir = float(snapshot.attack_direction)

        attack_goal = snapshot.goal_centres[snapshot.opponent_team]
        own_goal = snapshot.goal_centres[snapshot.agent_team]
        ball_to_attack = (attack_goal[0] - ball.x_cm, attack_goal[1] - ball.y_cm)
        ball_to_own = (own_goal[0] - ball.x_cm, own_goal[1] - ball.y_cm)
        ball_to_agent = (ball.x_cm - agent.x_cm, ball.y_cm - agent.y_cm)
        agent_to_ball = (agent.x_cm - ball.x_cm, agent.y_cm - ball.y_cm)
        agent_to_attack = (attack_goal[0] - agent.x_cm, attack_goal[1] - agent.y_cm)

        attack_ux, attack_uy = _unit(*ball_to_attack)
        ball_agent_ux, ball_agent_uy = _unit(*agent_to_ball)
        opp_to_ball = (ball.x_cm - opponent.x_cm, ball.y_cm - opponent.y_cm)
        opp_ball_ux, opp_ball_uy = _unit(*opp_to_ball)

        agent_speed = math.hypot(agent.vx_cm_s, agent.vy_cm_s)
        opp_speed = math.hypot(opponent.vx_cm_s, opponent.vy_cm_s)
        ball_speed = math.hypot(ball.vx_cm_s, ball.vy_cm_s)
        if ball_speed < 1e-9:
            ball_goal_angle_sin, ball_goal_angle_cos = 0.0, 0.0
        else:
            ball_goal_angle_sin, ball_goal_angle_cos = _relative_angle_sin_cos(
                ball.vx_cm_s, ball.vy_cm_s, math.atan2(attack_uy, attack_ux)
            )

        # Forward speed toward the attack goal, in hard-cap units.  This is a
        # real dot product of the simulated velocity with the real goal vector.
        agent_attack_forward = (
            (agent.vx_cm_s * (attack_ux or attack_dir)
             + agent.vy_cm_s * attack_uy)
            / CAR_HARD
        )
        ball_attack_forward = (
            (ball.vx_cm_s * (attack_ux or attack_dir)
             + ball.vy_cm_s * attack_uy)
            / BALL_HARD
        )
        agent_ball_forward = (
            agent.vx_cm_s * ball_agent_ux + agent.vy_cm_s * ball_agent_uy
        ) / CAR_HARD
        opponent_ball_forward = (
            opponent.vx_cm_s * opp_ball_ux + opponent.vy_cm_s * opp_ball_uy
        ) / CAR_HARD

        max_goals = max(1, int(snapshot.max_goals))
        outcome_win = 1.0 if snapshot.outcome == "win" else 0.0
        outcome_loss = 1.0 if snapshot.outcome == "loss" else 0.0
        outcome_draw = 1.0 if snapshot.outcome == "draw" else 0.0

        values = [
            # context: 5
            1.0 if snapshot.agent_team == "orange" else 0.0,
            1.0 if snapshot.opponent_team == "orange" else 0.0,
            1.0 if snapshot.arena_key == "basic" else 0.0,
            1.0 if snapshot.arena_key == "longfield" else 0.0,
            attack_dir,
            # agent: 15
            agent.x_cm / half,
            agent.y_cm / ceiling,
            agent.vx_cm_s / CAR_HARD,
            agent.vy_cm_s / CAR_HARD,
            math.sin(agent.angle_rad),
            math.cos(agent.angle_rad),
            agent.angular_velocity_rad_s / CAR_ANGVEL_NORM,
            1.0 if agent.grounded else 0.0,
            agent.boost / 100.0,
            agent.jumps_used / 2.0,
            agent.air_time_s / 2.0,
            agent.air_lock_s / 0.5,
            agent.jump_thrust_s / 0.5,
            agent.normal_x,
            agent.normal_y,
            # opponent: 15
            opponent.x_cm / half,
            opponent.y_cm / ceiling,
            opponent.vx_cm_s / CAR_HARD,
            opponent.vy_cm_s / CAR_HARD,
            math.sin(opponent.angle_rad),
            math.cos(opponent.angle_rad),
            opponent.angular_velocity_rad_s / CAR_ANGVEL_NORM,
            1.0 if opponent.grounded else 0.0,
            opponent.boost / 100.0,
            opponent.jumps_used / 2.0,
            opponent.air_time_s / 2.0,
            opponent.air_lock_s / 0.5,
            opponent.jump_thrust_s / 0.5,
            opponent.normal_x,
            opponent.normal_y,
            # ball: 5
            ball.x_cm / half,
            ball.y_cm / ceiling,
            ball.vx_cm_s / BALL_HARD,
            ball.vy_cm_s / BALL_HARD,
            ball.angular_velocity_rad_s / BALL_ANGVEL_NORM,
            # ball relative to agent: 7
            ball_to_agent[0] / half,
            ball_to_agent[1] / ceiling,
            (ball.vx_cm_s - agent.vx_cm_s) / BALL_HARD,
            (ball.vy_cm_s - agent.vy_cm_s) / BALL_HARD,
            math.hypot(*ball_to_agent) / diag,
            _relative_angle_sin_cos(ball_to_agent[0], ball_to_agent[1], agent.angle_rad)[0],
            _relative_angle_sin_cos(ball_to_agent[0], ball_to_agent[1], agent.angle_rad)[1],
            # ball relative to attack goal: 8
            ball_to_attack[0] / half,
            ball_to_attack[1] / ceiling,
            math.hypot(*ball_to_attack) / diag,
            _relative_angle_sin_cos(*ball_to_attack, 0.0)[0],
            _relative_angle_sin_cos(*ball_to_attack, 0.0)[1],
            # ball relative to own goal: 3
            ball_to_own[0] / half,
            ball_to_own[1] / ceiling,
            math.hypot(*ball_to_own) / diag,
            # goal geometry: 4
            math.hypot(*agent_to_attack) / diag,
            attack_goal[0] / half,
            attack_goal[1] / ceiling,
            own_goal[0] / half,
            own_goal[1] / ceiling,
            # goal mouth directions (inward toward the field): 2
            -attack_dir,
            attack_dir,
            # score: 3
            snapshot.score[snapshot.agent_team] / max_goals,
            snapshot.score[snapshot.opponent_team] / max_goals,
            (snapshot.score[snapshot.agent_team] - snapshot.score[snapshot.opponent_team])
            / max_goals,
            # time: 2
            snapshot.step / max(1, snapshot.max_steps),
            snapshot.remaining_s / max(snapshot.dt_s * snapshot.max_steps, 1e-9),
            # touch / possession: 4
            1.0 if snapshot.last_touch_team == snapshot.agent_team else 0.0,
            1.0 if snapshot.last_touch_team == snapshot.opponent_team else 0.0,
            1.0 if snapshot.possession_team == snapshot.agent_team else 0.0,
            1.0 if snapshot.possession_team == snapshot.opponent_team else 0.0,
            # speeds: 3
            agent_speed / CAR_HARD,
            opp_speed / CAR_HARD,
            ball_speed / BALL_HARD,
            # arena / ball geometry: 5
            ball.radius_cm / 100.0,
            snapshot.goal_height_cm / ceiling,
            snapshot.goal_depth_cm / half,
            ceiling / 10000.0,
            half / 10000.0,
            # match outcome one-hot: 3
            outcome_win,
            outcome_loss,
            outcome_draw,
            # attack/ball directional speed: 4
            agent_attack_forward,
            ball_attack_forward,
            agent_ball_forward,
            opponent_ball_forward,
            # ball velocity angle relative to attack vector: 2
            ball_goal_angle_sin,
            ball_goal_angle_cos,
        ]

        if len(values) != OBS_DIM:
            raise AssertionError(f"Observation V1 built {len(values)} values, expected {OBS_DIM}")
        return np.asarray([_clip(v) for v in values], dtype=np.float32)

    @classmethod
    def as_dict(cls, snapshot: MatchSnapshot) -> dict[str, float]:
        return dict(zip(FEATURE_NAMES, cls.build(snapshot).tolist(), strict=True))

    @classmethod
    def availability(cls) -> dict[str, Any]:
        return {
            "schema": cls.schema,
            "dimension": cls.dimension,
            "available_features": list(FEATURE_NAMES),
            "unavailable_values": dict(UNAVAILABLE_VALUES),
            "approximations": dict(APPROXIMATIONS),
        }
