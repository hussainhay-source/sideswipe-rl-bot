"""Observation V2: the information a real Sideswipe player actually has.

Design rules
------------
* Every field is derived from the state that exists **at the end of the step
  that was just simulated**.  No field depends on a future action or on a
  future simulation state, so the observation cannot leak the future.
* Every field is measurable by the player: car pose and velocity, ball pose and
  velocity, opponent pose, geometry of both goals, the state of the car's own
  mechanics, and the match state.
* The mechanic block exposes the exact quantities the Action V2 mechanics need:
  ``jumps_used``, ``flip_available``, ``dodge_timer``, ``air_roll_time``,
  ``stall_count`` and the rejected-move counters.
* The shot block exposes what the shot layer actually did: the last shot type
  (Red / Gold / Purple), whether it was *executed*, whether it was aimed at the
  opponent goal, the failure reason when it failed, and the last car/ball
  contact zone.

Observation V1 (``observations/v1.py``) is untouched and keeps its 88 features.
"""

from __future__ import annotations

import math
import numpy as np

from state import MatchSnapshotV2

SHOT_TYPES = ("none", "red", "gold", "purple")
CONTACT_ZONES = ("none", "nose", "rear", "wheels", "other")

# --- normalisation constants (all come from the extracted physics) ----------
CAR_SPEED_CAP = 2300.0
BALL_SPEED_CAP = 2800.0
MAX_ANGVEL = math.radians(3600.0)
DODGE_TIMER_CAP = 0.40
AIR_TIME_CAP = 2.0
JUMP_THRUST_CAP = 0.25
COUNT_CAP = 10.0


class ObservationV2:
    """Build the Action V2 observation vector."""

    def __init__(self) -> None:
        self.layout = _LAYOUT

    # ------------------------------------------------------------------
    def build(self, snapshot: MatchSnapshotV2, team: str | None = None) -> np.ndarray:
        """Build the observation.

        ``team`` selects whose point of view is used.  It defaults to the
        snapshot's agent team; the self-play opponent uses it to observe the
        match from the other car's seat.
        """
        base = snapshot.base
        agent_team = team or base.agent_team
        opponent_team = (
            base.opponent_team if agent_team == base.agent_team else base.agent_team
        )
        attack = (
            base.attack_direction
            if agent_team == base.agent_team
            else -base.attack_direction
        )
        ball = base.ball
        cars = base.cars
        agent = cars[agent_team]
        opponent = cars[opponent_team]
        mech = snapshot.mechanics[agent_team]
        shot = snapshot.shot

        a = self.half_width_cm = base.half_width_cm
        ceiling = base.ceiling_cm
        diagonal = math.hypot(a, ceiling)

        out: list[float] = []

        # -- 1. the agent's own car (14) --------------------------------
        angle = agent.angle_rad
        speed = math.hypot(agent.vx_cm_s, agent.vy_cm_s)
        out += [
            agent.x_cm / a,
            agent.y_cm / ceiling,
            agent.vx_cm_s / CAR_SPEED_CAP,
            agent.vy_cm_s / CAR_SPEED_CAP,
            math.cos(angle),
            math.sin(angle),
            agent.angular_velocity_rad_s / MAX_ANGVEL,
            1.0 if agent.grounded else 0.0,
            0.0 if agent.grounded else 1.0,
            min(1.0, mech.air_time_s / AIR_TIME_CAP),
            mech.boost_fuel / 100.0,
            1.0 if mech.boost_fuel > 0.0 else 0.0,
            speed / CAR_SPEED_CAP,
            min(1.0, mech.jump_thrust_s / JUMP_THRUST_CAP),
        ]

        # -- 2. the ball (10) -------------------------------------------
        ball_speed = math.hypot(ball.vx_cm_s, ball.vy_cm_s)
        if ball_speed > 1e-6:
            ball_cos = ball.vx_cm_s / ball_speed
            ball_sin = ball.vy_cm_s / ball_speed
        else:
            ball_cos = 0.0
            ball_sin = 0.0
        dx_ball = ball.x_cm - agent.x_cm
        dy_ball = ball.y_cm - agent.y_cm
        out += [
            ball.x_cm / a,
            ball.y_cm / ceiling,
            ball.vx_cm_s / BALL_SPEED_CAP,
            ball.vy_cm_s / BALL_SPEED_CAP,
            ball_speed / BALL_SPEED_CAP,
            ball_cos,
            ball_sin,
            dx_ball / a,
            dy_ball / ceiling,
            math.hypot(dx_ball, dy_ball) / diagonal,
        ]

        # -- 3. the opponent (10) ---------------------------------------
        opp_angle = opponent.angle_rad
        opp_speed = math.hypot(opponent.vx_cm_s, opponent.vy_cm_s)
        dx_opp_ball = ball.x_cm - opponent.x_cm
        dy_opp_ball = ball.y_cm - opponent.y_cm
        out += [
            opponent.x_cm / a,
            opponent.y_cm / ceiling,
            opponent.vx_cm_s / CAR_SPEED_CAP,
            opponent.vy_cm_s / CAR_SPEED_CAP,
            math.cos(opp_angle),
            math.sin(opp_angle),
            1.0 if opponent.grounded else 0.0,
            opp_speed / CAR_SPEED_CAP,
            dx_opp_ball / a,
            dy_opp_ball / ceiling,
        ]

        # -- 4. goal geometry and field position (12) --------------------
        goal_x, goal_y = base.goal_centres[opponent_team]
        own_goal_x, own_goal_y = base.goal_centres[agent_team]
        to_goal = _unit_vector(goal_x - agent.x_cm, goal_y - agent.y_cm)
        to_own = _unit_vector(own_goal_x - agent.x_cm, own_goal_y - agent.y_cm)
        ball_to_goal = _unit_vector(goal_x - ball.x_cm, goal_y - ball.y_cm)
        third = a / 3.0
        out += [
            math.hypot(goal_x - agent.x_cm, goal_y - agent.y_cm) / diagonal,
            to_goal[0],
            to_goal[1],
            math.hypot(own_goal_x - agent.x_cm, own_goal_y - agent.y_cm) / diagonal,
            to_own[0],
            to_own[1],
            attack,
            attack * ball.x_cm / a,
            1.0 if attack * ball.x_cm > third else 0.0,
            1.0 if attack * ball.x_cm < -third else 0.0,
            math.hypot(goal_x - ball.x_cm, goal_y - ball.y_cm) / diagonal,
        ]

        # -- 5. the agent's mechanic state (11) -------------------------
        out += [
            mech.jumps_used / 2.0,
            1.0 if mech.flip_available else 0.0,
            min(1.0, mech.dodge_timer_s / DODGE_TIMER_CAP),
            min(1.0, mech.air_roll_time_s / AIR_TIME_CAP),
            min(1.0, mech.air_control_time_s / AIR_TIME_CAP),
            min(1.0, mech.stall_count / COUNT_CAP),
            min(1.0, mech.flip_reset_count / COUNT_CAP),
            min(1.0, mech.recovery_landings / COUNT_CAP),
            min(1.0, mech.rejected_jump_count / COUNT_CAP),
            min(1.0, mech.rejected_boost_count / COUNT_CAP),
            1.0 if mech.flip_available and not agent.grounded else 0.0,
        ]

        # -- 6. shot state (4 + 5) --------------------------------------
        out += [1.0 if shot.last_shot_type == t else 0.0 for t in SHOT_TYPES]
        out += [1.0 if shot.last_contact_zone == z else 0.0 for z in CONTACT_ZONES]

        # -- 7. match state (8) -----------------------------------------
        score_for = base.score[agent_team]
        score_against = base.score[opponent_team]
        out += [
            score_for / max(1, base.max_goals),
            score_against / max(1, base.max_goals),
            (score_for - score_against) / max(1, base.max_goals),
            base.elapsed_s / max(1e-6, base.elapsed_s + base.remaining_s),
            base.remaining_s / max(1e-6, base.elapsed_s + base.remaining_s),
            1.0 if base.last_touch_team == agent_team else 0.0,
            1.0 if base.possession_team == agent_team else 0.0,
            1.0 if base.own_goal else 0.0,
        ]

        vector = np.asarray(out, dtype=np.float32)
        if vector.shape != (OBS_V2_DIM,):  # pragma: no cover - defensive
            raise RuntimeError(
                f"Observation V2 built {vector.shape} values, expected {(OBS_V2_DIM,)}"
            )
        return np.clip(vector, -10.0, 10.0)


def _unit_vector(x: float, y: float) -> tuple[float, float]:
    n = math.hypot(x, y)
    if n < 1e-9:
        return (0.0, 0.0)
    return (x / n, y / n)


_LAYOUT: tuple[str, ...] = (
    # agent car
    "car_x", "car_y", "car_vx", "car_vy", "car_cos", "car_sin", "car_angvel",
    "car_grounded", "car_airborne", "car_air_time", "car_fuel",
    "car_boost_ready", "car_speed", "car_jump_thrust",
    # ball
    "ball_x", "ball_y", "ball_vx", "ball_vy", "ball_speed", "ball_cos",
    "ball_sin", "ball_dx", "ball_dy", "ball_dist",
    # opponent
    "opp_x", "opp_y", "opp_vx", "opp_vy", "opp_cos", "opp_sin",
    "opp_grounded", "opp_speed", "opp_ball_dx", "opp_ball_dy",
    # goal geometry
    "goal_dist", "goal_cos", "goal_sin", "own_goal_dist", "own_goal_cos",
    "own_goal_sin", "attack_dir", "ball_progress", "ball_attacking_third",
    "ball_defending_third", "ball_goal_dist",
    # mechanics
    "jumps_used", "flip_available", "dodge_timer", "air_roll_time",
    "air_control_time", "stall_count", "flip_reset_count", "recovery_landings",
    "rejected_jumps", "rejected_boosts", "flip_ready_in_air",
    # shot
    "shot_none", "shot_red", "shot_gold", "shot_purple",
    "zone_none", "zone_nose", "zone_rear", "zone_wheels", "zone_other",
    # match
    "score_for", "score_against", "score_diff", "elapsed_frac",
    "remaining_frac", "last_touch_agent", "possession_agent", "own_goal_flag",
)

OBS_V2_DIM = len(_LAYOUT)
