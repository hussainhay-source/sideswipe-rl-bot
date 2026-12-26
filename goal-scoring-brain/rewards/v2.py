"""Reward V2: shaped rewards that only pay for *real* football progress.

Design goals
------------
* Winning is the objective: a goal is worth far more than any shaping term.
* Shaping never pays for *proximity*.  There is no distance-to-ball term at
  all, so standing near the ball is worthless.
* Every shaping term is tied to a **verified event**:
  - a shot only pays when the shot layer reports ``executed`` (a real Box2D
    contact with the right geometry), never when the agent merely tried;
  - progress only pays for the *ball's* displacement while the agent holds
    possession, and it is capped per possession;
  - a manoeuvre only pays when it produces a real consequence (a shot or a
    goal-ward ball impulse) inside a short window.
* Costs remove the obvious exploits: mashing rejected jumps, spinning in the
  air, and standing still.

Every number below is a plain float; the breakdown is logged per step so the
training curves can be decomposed.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable

GOAL_REWARD = 12.0
CONCEDED_REWARD = -12.0
OWN_GOAL_PENALTY = -6.0


@dataclass(frozen=True)
class RewardBreakdownV2:
    goal: float = 0.0
    conceded: float = 0.0
    own_goal_penalty: float = 0.0
    shot: float = 0.0
    shot_aim: float = 0.0
    shot_chance: float = 0.0
    progress: float = 0.0
    possession: float = 0.0
    touch: float = 0.0
    hold: float = 0.0
    defence: float = 0.0
    manoeuvre: float = 0.0
    idle_cost: float = 0.0
    rejected_cost: float = 0.0
    spin_cost: float = 0.0
    own_goal: bool = False
    total: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class RewardV2:
    """Stateful reward calculator, advanced once per physics step."""

    def __init__(
        self,
        goal_reward: float = GOAL_REWARD,
        conceded_reward: float = CONCEDED_REWARD,
        own_goal_penalty: float = OWN_GOAL_PENALTY,
        shot_scale: float = 2.0,
        shot_aim_bonus: float = 1.0,
        shot_chance_bonus: float = 1.0,
        progress_scale: float = 0.60,
        possession_scale: float = 0.50,
        touch_scale: float = 0.80,
        hold_scale: float = 0.010,
        defence_scale: float = 1.50,
        manoeuvre_scale: float = 0.50,
        manoeuvre_window_s: float = 0.70,
        manoeuvre_cap: float = 4.0,
        idle_cost: float = 0.002,
        rejected_cost: float = 0.05,
        spin_cost: float = 0.010,
        shot_min_speed_cm_s: float = 700.0,
    ):
        self.goal_reward = float(goal_reward)
        self.conceded_reward = float(conceded_reward)
        self.own_goal_penalty = float(own_goal_penalty)
        self.shot_scale = float(shot_scale)
        self.shot_aim_bonus = float(shot_aim_bonus)
        self.shot_chance_bonus = float(shot_chance_bonus)
        self.progress_scale = float(progress_scale)
        self.possession_scale = float(possession_scale)
        self.touch_scale = float(touch_scale)
        self.hold_scale = float(hold_scale)
        self.defence_scale = float(defence_scale)
        self.manoeuvre_scale = float(manoeuvre_scale)
        self.manoeuvre_window_s = float(manoeuvre_window_s)
        self.manoeuvre_cap = float(manoeuvre_cap)
        self.idle_cost = float(idle_cost)
        self.rejected_cost = float(rejected_cost)
        self.spin_cost = float(spin_cost)
        self.shot_min_speed_cm_s = float(shot_min_speed_cm_s)
        self.reset(
            agent_team="blue",
            opponent_team="orange",
            attack_dir=1.0,
            half_width_cm=2000.0,
        )

    # ------------------------------------------------------------------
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
        self._manoeuvre_timer = 0.0
        self._manoeuvre_armed = False
        self._manoeuvre_awarded = 0.0
        self._spin_time = 0.0
        self._last_rejected_jumps = 0
        self._last_rejected_boosts = 0

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _goal_direction(self, env: Any) -> tuple[float, float]:
        goal_x, goal_y = env.arena.goal_centres[self.opponent_team]
        bx, by = env.ball_cm()
        gx, gy = goal_x - bx, goal_y - by
        n = math.hypot(gx, gy)
        if n < 1e-9:
            return (0.0, 0.0)
        return (gx / n, gy / n)

    def _own_goal_direction(self, env: Any) -> tuple[float, float]:
        goal_x, goal_y = env.arena.goal_centres[self.agent_team]
        bx, by = env.ball_cm()
        gx, gy = goal_x - bx, goal_y - by
        n = math.hypot(gx, gy)
        if n < 1e-9:
            return (0.0, 0.0)
        return (gx / n, gy / n)

    def _shot_terms(
        self, env: Any, shot_events: Iterable[Any]
    ) -> tuple[float, float, float]:
        """Reward only shots the shot layer actually *executed*.

        The shot layer reports the shots of **both** cars, so the events are
        filtered by team: the agent is only paid for its own shots.
        """
        shot = 0.0
        aim = 0.0
        chance = 0.0
        goal_dir = self._goal_direction(env)
        for event in shot_events:
            data = event.as_dict() if hasattr(event, "as_dict") else dict(event)
            if str(data.get("team", self.agent_team)) != self.agent_team:
                # The opponent's shot is not the agent's reward.
                continue
            if not data.get("executed"):
                # A failed attempt earns nothing.  It is not even a cost: the
                # agent is allowed to try.
                continue
            speed = float(data.get("ball_speed_after_cm_s", 0.0))
            vx = float(data.get("ball_after_cm_s", (0.0, 0.0))[0])
            vy = float(data.get("ball_after_cm_s", (0.0, 0.0))[1])
            alignment = vx * goal_dir[0] + vy * goal_dir[1]
            quality = min(1.0, speed / 1500.0) * max(0.0, min(1.0, alignment))
            shot += self.shot_scale * max(0.15, quality)
            if alignment > 0.35 and speed > self.shot_min_speed_cm_s:
                # The shot went towards the opponent goal with real pace.
                aim += self.shot_aim_bonus
                if speed > 900.0:
                    chance += self.shot_chance_bonus
        return shot, aim, chance

    def _touch_term(
        self,
        env: Any,
        agent_touch: bool,
        ball_velocity_before: tuple[float, float],
    ) -> float:
        """Reward a *useful* contact: the ball must gain goal-ward speed.

        This is the dense version of the shot bonus.  It only fires on a real
        car/ball contact and only when the contact makes the ball travel
        towards the opponent goal, so it cannot be farmed by touching the ball
        without effect.
        """
        if not agent_touch:
            return 0.0
        goal_dir = self._goal_direction(env)
        after = env.ball_velocity_cm()
        before_alignment = (
            ball_velocity_before[0] * goal_dir[0] + ball_velocity_before[1] * goal_dir[1]
        )
        after_alignment = after[0] * goal_dir[0] + after[1] * goal_dir[1]
        gain = after_alignment - before_alignment
        if gain < 120.0:
            return 0.0
        speed = math.hypot(*after)
        if speed < 200.0:
            return 0.0
        quality = min(1.0, gain / 900.0) * min(1.0, after_alignment / 900.0)
        return self.touch_scale * quality

    def _defence_term(
        self,
        env: Any,
        agent_touch: bool,
        ball_velocity_before: tuple[float, float],
    ) -> float:
        """A block: the agent stops a ball that was heading at its own goal."""
        if not agent_touch:
            return 0.0
        bx = env.ball_cm()[0]
        third = self.half_width_cm / 3.0
        # The ball must be in the agent's defensive third.
        if self.attack_dir * bx > -third:
            return 0.0
        own_dir = self._own_goal_direction(env)
        before = (
            ball_velocity_before[0] * own_dir[0] + ball_velocity_before[1] * own_dir[1]
        )
        after_v = env.ball_velocity_cm()
        after = after_v[0] * own_dir[0] + after_v[1] * own_dir[1]
        if before <= 100.0:
            return 0.0
        if after >= before - 50.0:
            return 0.0
        quality = min(1.0, (before - after) / 800.0)
        return self.defence_scale * quality

    # ------------------------------------------------------------------
    def compute(
        self,
        env: Any,
        *,
        touches: Iterable[str],
        goal_team: str | None,
        ball_velocity_before: tuple[float, float],
        control: dict[str, Any],
        jump_pressed: bool,
        shot_events: Iterable[Any] = (),
    ) -> RewardBreakdownV2:
        """Advance reward state and return this step's breakdown.

        ``goal_team`` is the team *defending* the goal the ball entered, exactly
        as returned by ``Arena.ball_in_goal``.
        """
        touch_set = {str(t) for t in touches}
        agent_touch = self.agent_team in touch_set
        opponent_touch = self.opponent_team in touch_set
        car = env.agent_car

        # -- possession -------------------------------------------------
        possession = 0.0
        if agent_touch and opponent_touch:
            self.last_touch_team = None
            self.possession_team = None
            self._shot_awarded = True
        elif agent_touch:
            previous = self.possession_team
            self.last_touch_team = self.agent_team
            if previous != self.agent_team:
                self.possession_team = self.agent_team
                self._possession_start_x_cm = env.ball_cm()[0]
                self._progress_awarded_cm = 0.0
                self._shot_awarded = False
                if previous == self.opponent_team:
                    # Taking the ball away from the opponent is useful, and it
                    # is worth more when the ball is already in the attacking
                    # half.
                    attacking_half = self.attack_dir * env.ball_cm()[0] > 0.0
                    possession += self.possession_scale * (
                        1.0 if attacking_half else 0.2
                    )
        elif opponent_touch:
            self.last_touch_team = self.opponent_team
            self.possession_team = self.opponent_team
            self._shot_awarded = True

        # -- shots (only executed ones) --------------------------------
        shot, aim, chance = self._shot_terms(env, shot_events)

        # -- progress of the ball while the agent holds it ---------------
        progress = 0.0
        if goal_team is None and self.possession_team == self.agent_team:
            current_x = env.ball_cm()[0]
            progress_cm = max(
                0.0, self.attack_dir * (current_x - self._possession_start_x_cm)
            )
            awarded = min(progress_cm, self._progress_cap_cm)
            delta_cm = max(0.0, awarded - self._progress_awarded_cm)
            if delta_cm > 0.0:
                self._progress_awarded_cm = awarded
                progress = self.progress_scale * (delta_cm / self._progress_cap_cm)

        # -- defence -----------------------------------------------------
        defence = self._defence_term(env, agent_touch, ball_velocity_before)

        # -- a useful contact (the dense version of the shot bonus) -------
        touch = self._touch_term(env, agent_touch, ball_velocity_before)

        # -- keeping the ball ---------------------------------------------
        hold = 0.0
        if goal_team is None and self.possession_team == self.agent_team:
            hold = self.hold_scale

        # -- manoeuvre window --------------------------------------------
        manoeuvre = 0.0
        events = getattr(car, "last_action_events", {}) or {}
        if "dodge" in events or "double_jump" in events or "air_jump" in events:
            self._manoeuvre_timer = self.manoeuvre_window_s
            self._manoeuvre_armed = True
        if self._manoeuvre_armed:
            if shot > 0.0 or (agent_touch and defence > 0.0):
                manoeuvre = self.manoeuvre_scale
                self._manoeuvre_awarded += manoeuvre
                self._manoeuvre_armed = False
                self._manoeuvre_timer = 0.0
            else:
                self._manoeuvre_timer -= getattr(env, "dt_s", 1.0 / 30.0)
                if self._manoeuvre_timer <= 0.0:
                    self._manoeuvre_armed = False

        # -- goals --------------------------------------------------------
        goal = 0.0
        conceded = 0.0
        own_goal = False
        own_goal_penalty = 0.0
        if goal_team is not None:
            if goal_team == self.opponent_team:
                goal = self.goal_reward
            else:
                conceded = self.conceded_reward
                own_goal = self.last_touch_team == self.agent_team
                if own_goal:
                    own_goal_penalty = self.own_goal_penalty
            self.possession_team = None
            self._progress_awarded_cm = 0.0

        # -- costs ---------------------------------------------------------
        rejected = 0.0
        rejected_jumps = int(getattr(car, "rejected_jump_count", 0))
        rejected_boosts = int(getattr(car, "rejected_boost_count", 0))
        d_jump = max(0, rejected_jumps - self._last_rejected_jumps)
        d_boost = max(0, rejected_boosts - self._last_rejected_boosts)
        self._last_rejected_jumps = rejected_jumps
        self._last_rejected_boosts = rejected_boosts
        rejected = -self.rejected_cost * (d_jump + d_boost)

        idle = 0.0
        move = abs(float(control.get("move", 0.0)))
        if (
            move < 0.05
            and not bool(control.get("jump"))
            and not bool(control.get("boost"))
            and abs(float(control.get("air_roll", 0.0))) < 0.05
        ):
            idle = -self.idle_cost

        spin = 0.0
        if abs(float(control.get("air_roll", 0.0))) > 0.05:
            self._spin_time += getattr(env, "dt_s", 1.0 / 30.0)
        else:
            self._spin_time = 0.0
        if self._spin_time > 0.6:
            # Spinning for its own sake is not a manoeuvre.
            spin = -self.spin_cost

        total = (
            goal
            + conceded
            + own_goal_penalty
            + shot
            + aim
            + chance
            + progress
            + possession
            + touch
            + hold
            + defence
            + manoeuvre
            + idle
            + rejected
            + spin
        )
        return RewardBreakdownV2(
            goal=goal,
            conceded=conceded,
            own_goal_penalty=own_goal_penalty,
            shot=shot,
            shot_aim=aim,
            shot_chance=chance,
            progress=progress,
            possession=possession,
            touch=touch,
            hold=hold,
            defence=defence,
            manoeuvre=manoeuvre,
            idle_cost=idle,
            rejected_cost=rejected,
            spin_cost=spin,
            own_goal=own_goal,
            total=float(total),
        )
