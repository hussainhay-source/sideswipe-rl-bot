"""Reward V1: outcome reward plus explicitly attributed touch-based shaping.

Why this shape?
---------------
PhysicsGym's bundled shaping rewards the ball's distance to the goal and the
car's distance to the ball every step.  Those terms can be farmed without
touching the ball, and a ball already rolling toward goal earns reward without
any useful player action.  Reward V1 removes both unchecked terms.

Rules
-----
* Agent goal: exactly ``+10`` in the ``goal`` component.
* Conceded goal (including an own goal): exactly ``-10`` in ``conceded``.
* Shot bonus: one per *possession*, awarded only on an agent ball touch when
  the touch changes the ball's forward velocity toward the attack goal.
* Progress bonus: only while the agent owns possession, only for forward
  progress from the position at the start of that possession, and capped.
  Re-touching the ball while the agent already owns it does not reset the
  start or re-arm the shot.
* No distance-to-ball / proximity / survival reward exists.
* A ball moving toward goal without an agent touch or possession receives no
  positive shaping.
* Small boost/jump action costs and a grounded spin penalty remove obvious
  "mash actions" reward paths; they are costs, never rewards.
* Possession changes only when the opponent touches the ball (or a goal/reset
  occurs), so repeated taps cannot farm the same progress.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable

GOAL_REWARD = 10.0
CONCEDED_REWARD = -10.0


@dataclass(frozen=True)
class RewardBreakdown:
    goal: float = 0.0
    conceded: float = 0.0
    shot: float = 0.0
    progress: float = 0.0
    boost_cost: float = 0.0
    jump_cost: float = 0.0
    spin_cost: float = 0.0
    own_goal: bool = False
    total: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class RewardV1:
    """Stateful reward calculator, advanced once per physics step."""

    def __init__(
        self,
        shot_scale: float = 0.40,
        progress_scale: float = 0.60,
        boost_cost: float = 0.002,
        jump_cost: float = 0.001,
        spin_cost: float = 0.0002,
    ):
        self.shot_scale = float(shot_scale)
        self.progress_scale = float(progress_scale)
        self.boost_cost = float(boost_cost)
        self.jump_cost = float(jump_cost)
        self.spin_cost = float(spin_cost)
        self.reset(agent_team="blue", opponent_team="orange", attack_dir=1.0, half_width_cm=2000.0)

    def reset(
        self,
        agent_team: str,
        opponent_team: str,
        attack_dir: float,
        half_width_cm: float,
    ) -> None:
        self.agent_team = agent_team
        self.opponent_team = opponent_team
        self.attack_dir = float(attack_dir)
        self.half_width_cm = float(half_width_cm)
        self.last_touch_team: str | None = None
        self.possession_team: str | None = None
        self._possession_start_x_cm = 0.0
        self._progress_awarded_cm = 0.0
        self._progress_cap_cm = max(1.0, 2.0 * self.half_width_cm)
        self._shot_awarded = False

    def _shot_bonus(
        self,
        env: Any,
        ball_velocity_before: tuple[float, float],
        ball_velocity_after: tuple[float, float],
    ) -> float:
        ball_x, ball_y = env.ball_cm()
        goal_x, goal_y = env.arena.goal_centres[self.opponent_team]
        gx, gy = goal_x - ball_x, goal_y - ball_y
        gn = math.hypot(gx, gy)
        vx, vy = ball_velocity_after
        speed = math.hypot(vx, vy)
        if gn < 1e-9 or speed < 1e-9:
            return 0.0

        alignment = (vx * gx + vy * gy) / (speed * gn)
        forward_delta = self.attack_dir * (vx - ball_velocity_before[0])
        # A touch must add meaningful goal-ward velocity.  A ball that was
        # already rolling toward goal does not earn a shot bonus just because
        # the agent happened to touch it.
        if speed < 250.0 or forward_delta < 50.0 or alignment < 0.20:
            return 0.0
        quality = min(1.0, forward_delta / 1200.0) * max(0.0, min(1.0, alignment))
        return self.shot_scale * quality

    def _action_costs(self, env: Any, control: dict[str, Any], jump_pressed: bool) -> tuple[float, float, float]:
        car = env.agent_car
        boost_cost = self.boost_cost if bool(control.get("boost")) and car.boost > 0.0 else 0.0
        jump_cost = self.jump_cost if jump_pressed else 0.0
        spin_cost = 0.0
        if car.grounded and abs(car.angvel) > 1.0:
            spin_cost = self.spin_cost * min(abs(car.angvel), 10.0)
        return -boost_cost, -jump_cost, -spin_cost

    def compute(
        self,
        env: Any,
        *,
        touches: Iterable[str],
        goal_team: str | None,
        ball_velocity_before: tuple[float, float],
        control: dict[str, Any],
        jump_pressed: bool,
    ) -> RewardBreakdown:
        """Advance reward state and return this step's breakdown.

        ``goal_team`` is the team *defending* the goal that the ball entered,
        exactly as returned by ``Arena.ball_in_goal``.
        """
        touch_set = {str(t) for t in touches}
        agent_touch = self.agent_team in touch_set
        opponent_touch = self.opponent_team in touch_set

        if agent_touch and opponent_touch:
            # Contested contact: do not attribute the ball to either side.
            self.last_touch_team = None
            self.possession_team = None
            self._shot_awarded = True
        elif agent_touch:
            self.last_touch_team = self.agent_team
            if self.possession_team != self.agent_team:
                self.possession_team = self.agent_team
                self._possession_start_x_cm = env.ball_cm()[0]
                self._progress_awarded_cm = 0.0
                self._shot_awarded = False
        elif opponent_touch:
            self.last_touch_team = self.opponent_team
            self.possession_team = self.opponent_team
            self._shot_awarded = True

        shot = 0.0
        progress = 0.0
        if goal_team is None:
            if agent_touch and self.possession_team == self.agent_team and not self._shot_awarded:
                shot = self._shot_bonus(
                    env, ball_velocity_before, env.ball_velocity_cm()
                )
                self._shot_awarded = True

            if self.possession_team == self.agent_team:
                current_x = env.ball_cm()[0]
                progress_cm = max(0.0, self.attack_dir * (current_x - self._possession_start_x_cm))
                awarded = min(progress_cm, self._progress_cap_cm)
                delta_cm = max(0.0, awarded - self._progress_awarded_cm)
                if delta_cm > 0.0:
                    self._progress_awarded_cm = awarded
                    progress = self.progress_scale * (delta_cm / self._progress_cap_cm)

        goal = 0.0
        conceded = 0.0
        own_goal = False
        if goal_team is not None:
            if goal_team == self.opponent_team:
                goal = GOAL_REWARD
            else:
                conceded = CONCEDED_REWARD
                own_goal = self.last_touch_team == self.agent_team
            self.possession_team = None

        boost_cost, jump_cost, spin_cost = self._action_costs(env, control, jump_pressed)
        total = goal + conceded + shot + progress + boost_cost + jump_cost + spin_cost
        return RewardBreakdown(
            goal=goal,
            conceded=conceded,
            shot=shot,
            progress=progress,
            boost_cost=boost_cost,
            jump_cost=jump_cost,
            spin_cost=spin_cost,
            own_goal=own_goal,
            total=float(total),
        )
