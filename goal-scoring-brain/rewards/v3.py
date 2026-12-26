"""Reward V3: only the rewards that the live game can actually measure.

What changed compared with Reward V2
-------------------------------------
``shot``, ``shot_aim`` and ``shot_chance`` are **removed**.  They were paid
from the shot events, and a shot event carries the shot *type* (Red / Gold /
Purple) and the *contact zone* - none of which exist on the screen.  A reward
the live game can never verify is a reward the policy learns to chase in the
simulator and can never reproduce in the real match.

They are replaced by ``shot_proxy``: a bonus for a contact that sends the ball
towards the opponent goal with real pace (speed > 900 cm/s and a positive
alignment).  That information is **measurable live** - it is the ball's
velocity after the contact - so it is the live equivalent of the old shot
bonus.

The manoeuvre bonus no longer needs a shot event either: it is paid when the
manoeuvre produced a *useful* contact (the dense ``touch`` term) or a
defensive block.

Everything else is unchanged and stays measurable:

=================  ========  ==========================================
term               value     measurable live?
=================  ========  ==========================================
goal               +12       yes (the scoreboard)
conceded           -12       yes
own_goal_penalty   -6        yes (the scoreboard)
shot_proxy         0 .. +1   yes (the ball's velocity after a contact;
                             gate: > 900 cm/s and cosine to goal > 0.35)
progress           0 .. +0.6 yes (the ball's position)
possession         +0.1/0.5  yes (the ball's last touch)
touch              0 .. +0.8  yes (the ball's velocity change)
hold               +0.01     yes (hold_mode="legacy"; "off" / "potential")
defence            0 .. +1.5  yes (the ball's velocity change)
manoeuvre          +0.5      yes (the actions that were sent)
idle_cost          -0.002    yes
rejected_cost      -0.05     yes
spin_cost          -0.01     n/a (no air roll any more)
=================  ========  ==========================================
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

from rewards.v2 import RewardBreakdownV2, RewardV2

SHOT_PROXY_MIN_SPEED_CM_S = 900.0
#: Minimum COSINE between the post-contact ball velocity and the direction to
#: the opponent goal centre (0.35 ~ within 69.5 degrees).  Until 2026-12-08 this
#: was compared with the velocity COMPONENT in cm/s, so the gate was effectively
#: "any positive component" (GSB-RESEARCH-RECOMMENDATIONS C8).
SHOT_PROXY_MIN_ALIGNMENT = 0.35
#: The pace that earns the full pace factor: speed - 900 cm/s over 900 cm/s.
SHOT_PROXY_PACE_RANGE_CM_S = 900.0

HOLD_MODES = ("legacy", "off", "potential")
#: V9c touch-height term (Necto-style aerial shaping): a contact the agent makes
#: while airborne with the ball centre above this height pays
#: touch_height_scale * cbrt((h - 300) / (1500 - 300)), at most
#: touch_height_cap times per episode.  Off (scale 0) by default.
TOUCH_HEIGHT_MIN_CM = 300.0
TOUCH_HEIGHT_FULL_CM = 1500.0
#: V9l touch_height_attack gates: the ball's speed toward the opponent goal and
#: the car's own speed at the contact (cm/s)
TOUCH_ATTACK_MIN_BALL_CM_S = 400.0
TOUCH_ATTACK_MIN_CAR_CM_S = 500.0


#: 2026-12-15 ballistic shot aim: full credit when the ball's flight crosses
#: the goal line inside the mouth, falling to 0 this far outside it (cm)
BALLISTIC_MARGIN_CM = 400.0
BALLISTIC_HORIZON_S = 3.0
BALLISTIC_DT = 1.0 / 30.0


def _ballistic_aim(env: Any, opponent_team: str, vel: tuple[float, float]) -> float | None:
    """Where the ball's flight (gravity + the soft-cap drag, no bounces)
    crosses the opponent goal line: 1.0 inside the goal mouth, linearly 0 at
    BALLISTIC_MARGIN_CM above or below it, 0 when it lands first / flies away.
    None when the arena has no goal mouth (the caller keeps the old aim)."""
    spec = getattr(env, "spec", None)
    zone = getattr(spec, "goal_zone", None)
    if zone is None:
        return None
    try:
        x0, x1, low, top = zone(opponent_team)
    except Exception:
        return None
    from envs.match_env import BALL, BALL_R, BALL_SOFT, CAL
    line = x0 if abs(x0) < abs(x1) else x1          # the goal line (the mouth's inner edge)
    d = 1.0 if line > 0 else -1.0
    g = 980.0 * float(BALL["gravity_scale"])
    rate = float(CAL["ball_soft_cap_drag_rate_per_s"])
    bx, by = env.ball_cm()
    x, y = float(bx), float(by)
    vx, vy = float(vel[0]), float(vel[1])
    if d * vx <= 0.0:
        return 0.0
    t = 0.0
    while t < BALLISTIC_HORIZON_S:
        vy -= g * BALLISTIC_DT
        sp = math.hypot(vx, vy)
        if sp > BALL_SOFT:
            k = (BALL_SOFT + (sp - BALL_SOFT) * math.exp(-rate * BALLISTIC_DT)) / sp
            vx *= k
            vy *= k
        nx, ny = x + vx * BALLISTIC_DT, y + vy * BALLISTIC_DT
        if d * (nx - line) >= 0.0:
            f = (line - x) / (nx - x) if nx != x else 0.0
            h = y + (ny - y) * f
            if low <= h <= top:
                return 1.0
            miss = (low - h) if h < low else (h - top)
            return max(0.0, 1.0 - miss / BALLISTIC_MARGIN_CM)
        if ny < BALL_R:                                # lands before the goal line
            return 0.0
        x, y = nx, ny
        t += BALLISTIC_DT
    return 0.0


@dataclass
class RewardBreakdownV3:
    """The Reward V2 breakdown plus the live-measurable shot proxy."""

    goal: float = 0.0
    conceded: float = 0.0
    own_goal_penalty: float = 0.0
    shot_proxy: float = 0.0
    progress: float = 0.0
    possession: float = 0.0
    touch: float = 0.0
    hold: float = 0.0
    defence: float = 0.0
    manoeuvre: float = 0.0
    idle_cost: float = 0.0
    rejected_cost: float = 0.0
    spin_cost: float = 0.0
    total: float = 0.0
    #: V9c touch-height term (0 unless touch_height_scale > 0)
    touch_height: float = 0.0
    #: V9l goal-side defence potential (0 unless goalside_potential > 0)
    goalside: float = 0.0
    #: V9m ball-position potential (0 unless ball_goal_potential > 0)
    ball_goal: float = 0.0
    #: V10 zero-sum shot term: minus the shot proxy of an OPPONENT contact that
    #: sends the ball at the agent's own goal (0 unless opponent_shot_scale > 0)
    opp_shot: float = 0.0
    #: whether the goal that was just conceded was scored by the agent itself
    own_goal: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "conceded": self.conceded,
            "own_goal_penalty": self.own_goal_penalty,
            "shot_proxy": self.shot_proxy,
            "progress": self.progress,
            "possession": self.possession,
            "touch": self.touch,
            "hold": self.hold,
            "defence": self.defence,
            "manoeuvre": self.manoeuvre,
            "idle_cost": self.idle_cost,
            "rejected_cost": self.rejected_cost,
            "spin_cost": self.spin_cost,
            "total": self.total,
            "own_goal": self.own_goal,
            **({"touch_height": self.touch_height} if self.touch_height else {}),
            **({"goalside": self.goalside} if self.goalside else {}),
            **({"ball_goal": self.ball_goal} if self.ball_goal else {}),
            **({"opp_shot": self.opp_shot} if self.opp_shot else {}),
        }

    def as_v2(self) -> RewardBreakdownV2:
        """A Reward V2 compatible view (the shot terms are always zero)."""
        return RewardBreakdownV2(
            goal=self.goal,
            conceded=self.conceded,
            own_goal_penalty=self.own_goal_penalty,
            shot=0.0,
            shot_aim=0.0,
            shot_chance=0.0,
            progress=self.progress,
            possession=self.possession,
            touch=self.touch,
            hold=self.hold,
            defence=self.defence,
            manoeuvre=self.manoeuvre,
            idle_cost=self.idle_cost,
            rejected_cost=self.rejected_cost,
            spin_cost=self.spin_cost,
            total=self.total,
        )


class RewardV3(RewardV2):
    """Reward V2 without the terms that need information the screen lacks."""

    def __init__(
        self,
        *args: Any,
        shot_proxy_scale: float = 1.0,
        shot_proxy_legacy_units: bool = False,
        hold_mode: str = "legacy",
        hold_potential: float = 0.3,
        hold_gamma: float = 0.995,
        touch_height_scale: float = 0.0,
        touch_height_cap: int = 5,
        touch_height_attack: bool = False,
        goalside_potential: float = 0.0,
        ball_goal_potential: float = 0.0,
        shot_proxy_ballistic: bool = False,
        opponent_shot_scale: float = 0.0,
        **kwargs: Any,
    ) -> None:
        """
        shot_proxy_legacy_units:
            ``True`` reproduces the pre-2026-12-08 behaviour exactly (the
            alignment gate compared a cm/s component with 0.35 and the quality
            used component/900).  Only for reproducing old runs.
        hold_mode:
            ``"legacy"`` pays ``hold_scale`` (+0.01) on every step the agent
            holds possession (0.3/s; farmable: one touch, then idle, keeps
            paying until the opponent touches the ball).  ``"off"`` pays
            nothing.  ``"potential"`` replaces it with potential-based shaping
            (Ng et al. 1999): Phi(s) = hold_potential * [agent has possession],
            F = hold_gamma * Phi(s') - Phi(s).  Gaining possession pays about
            +hold_potential, losing it (or a goal, which clears possession)
            costs hold_potential, and holding costs (1 - gamma) * hold_potential
            per step, so the optimal policy is unchanged and nothing is farmable.
            The default stays ``"legacy"`` so Reward V3 remains reproducible;
            the league trainer selects the mode from its config.
        """
        super().__init__(*args, **kwargs)
        if hold_mode not in HOLD_MODES:
            raise ValueError(f"hold_mode must be one of {HOLD_MODES}")
        self.shot_proxy_scale = float(shot_proxy_scale)
        self.shot_proxy_legacy_units = bool(shot_proxy_legacy_units)
        self.hold_mode = hold_mode
        self.hold_potential = float(hold_potential)
        self.hold_gamma = float(hold_gamma)
        self._hold_phi = 0.0
        if touch_height_scale < 0.0 or int(touch_height_cap) < 0:
            raise ValueError("touch_height_scale and touch_height_cap must be >= 0")
        self.touch_height_scale = float(touch_height_scale)
        self.touch_height_cap = int(touch_height_cap)
        self._touch_height_count = 0
        self._goalside_phi = 0.0
        # V9l (2026-12-14): the touch-height bonus only for an ATTACKING aerial
        # hit (the car flies at the ball, the ball leaves toward the opponent
        # goal), never for a ball that drops on a waiting car
        self.touch_height_attack = bool(touch_height_attack)
        # V9l: potential-based (Ng et al. 1999) goal-side shaping: while the ball
        # is in the agent's half, Phi = goalside_potential if the car is between
        # the ball and its own goal; F = gamma * Phi(s') - Phi(s)
        if goalside_potential < 0.0:
            raise ValueError("goalside_potential must be >= 0")
        self.goalside_potential = float(goalside_potential)
        self._goalside_phi = 0.0
        # V10 (2026-12-16): zero-sum shot shaping. 51 live matches: in 68 % of
        # the 155 goals against, the car was NOT goal-side in the 2 s before; the
        # training reward paid ~27x more for attacking contacts than for any
        # defensive term. An opponent contact that sends the ball at the agent's
        # goal now costs what the same shot would pay the agent (live measurable:
        # the ball's velocity after the opponent's contact).
        if opponent_shot_scale < 0.0:
            raise ValueError("opponent_shot_scale must be >= 0")
        self.opponent_shot_scale = float(opponent_shot_scale)
        # V9m: potential-based ball-position shaping, Phi = w * u_ball / a
        # (u toward the opponent goal): moving the ball upfield / clearing it
        # from the own goal pays, letting it come back costs the same
        if ball_goal_potential < 0.0:
            raise ValueError("ball_goal_potential must be >= 0")
        self.ball_goal_potential = float(ball_goal_potential)
        self.shot_proxy_ballistic = bool(shot_proxy_ballistic)
        self._ball_goal_phi = None

    def reset(self, *args: Any, **kwargs: Any) -> None:
        super().reset(*args, **kwargs)
        self._hold_phi = 0.0
        self._touch_height_count = 0
        self._goalside_phi = 0.0
        self._ball_goal_phi = None

    # ------------------------------------------------------------------
    def _touch_height(self, env: Any, agent_touch: bool) -> float:
        """V9c: pay an airborne contact with a high ball (capped per episode)."""
        if (self.touch_height_scale <= 0.0 or not agent_touch
                or self._touch_height_count >= self.touch_height_cap):
            return 0.0
        if getattr(env.agent_car, "grounded", True):
            return 0.0
        h = env.ball_cm()[1]
        if h <= TOUCH_HEIGHT_MIN_CM:
            return 0.0
        if self.touch_height_attack:
            goal_dir = self._goal_direction(env)
            after = env.ball_velocity_cm()
            cv = env.agent_car.vel
            if (after[0] * goal_dir[0] + after[1] * goal_dir[1] < TOUCH_ATTACK_MIN_BALL_CM_S
                    or math.hypot(float(cv[0]), float(cv[1])) < TOUCH_ATTACK_MIN_CAR_CM_S):
                return 0.0
        frac = min(1.0, (h - TOUCH_HEIGHT_MIN_CM) / (TOUCH_HEIGHT_FULL_CM - TOUCH_HEIGHT_MIN_CM))
        self._touch_height_count += 1
        return self.touch_height_scale * frac ** (1.0 / 3.0)

    # ------------------------------------------------------------------
    def _shot_terms(self, env: Any, shot_events: Iterable[Any]) -> tuple[float, float, float]:
        """The V2 shot terms are not payable live, so they are always zero."""
        return (0.0, 0.0, 0.0)

    # ------------------------------------------------------------------
    def _opponent_shot(self, env: Any) -> float:
        """The shot proxy of an opponent contact, aimed at the AGENT's goal
        (same gate, pace and ballistic aim as _shot_proxy), times
        opponent_shot_scale."""
        after = env.ball_velocity_cm()
        speed = math.hypot(*after)
        if speed <= SHOT_PROXY_MIN_SPEED_CM_S:
            return 0.0
        pace = min(1.0, (speed - SHOT_PROXY_MIN_SPEED_CM_S) / SHOT_PROXY_PACE_RANGE_CM_S)
        aim = _ballistic_aim(env, self.agent_team, after)
        if aim is None:
            gd = self._goal_direction(env)                      # towards the opponent goal
            cosine = -(after[0] * gd[0] + after[1] * gd[1]) / speed   # towards our own goal
            if cosine <= SHOT_PROXY_MIN_ALIGNMENT:
                return 0.0
            aim = min(1.0, cosine)
        return self.opponent_shot_scale * pace * aim

    def _shot_proxy(
        self,
        env: Any,
        agent_touch: bool,
    ) -> float:
        """A live measurable replacement for the shot bonus.

        The ball's velocity after the agent's contact is visible on the
        screen, so "the ball now flies towards the opponent goal with pace"
        can be verified in the real game.

        Gate: speed > 900 cm/s AND cos(velocity, direction to the opponent
        goal centre) > 0.35.  Quality (0..1) = pace factor x aim factor:

        * pace = min(1, (speed - 900) / 900): 0 at 900 cm/s, 1 from 1800 cm/s;
        * aim  = the cosine itself (0.35..1): a ball flying straight at the
          goal centre earns the full value, a ball at the gate earns 35 %.

        The direction is to the goal CENTRE (on S.C. Field the opening centre
        at 1272 cm); gravity is ignored, so this is a proxy, not an on-target
        prediction.
        """
        if not agent_touch:
            return 0.0
        goal_dir = self._goal_direction(env)
        after = env.ball_velocity_cm()
        component = after[0] * goal_dir[0] + after[1] * goal_dir[1]   # cm/s
        speed = math.hypot(*after)
        if self.shot_proxy_legacy_units:
            if component <= SHOT_PROXY_MIN_ALIGNMENT or speed <= SHOT_PROXY_MIN_SPEED_CM_S:
                return 0.0
            quality = min(1.0, (speed - SHOT_PROXY_MIN_SPEED_CM_S) / 900.0) * min(1.0, component / 900.0)
            return self.shot_proxy_scale * quality
        if speed <= SHOT_PROXY_MIN_SPEED_CM_S:
            return 0.0
        if self.shot_proxy_ballistic:
            aim = _ballistic_aim(env, self.opponent_team, after)
            if aim is not None:
                pace = min(1.0, (speed - SHOT_PROXY_MIN_SPEED_CM_S) / SHOT_PROXY_PACE_RANGE_CM_S)
                return self.shot_proxy_scale * pace * aim
        cosine = component / speed
        if cosine <= SHOT_PROXY_MIN_ALIGNMENT:
            return 0.0
        pace = min(1.0, (speed - SHOT_PROXY_MIN_SPEED_CM_S) / SHOT_PROXY_PACE_RANGE_CM_S)
        return self.shot_proxy_scale * pace * min(1.0, cosine)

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
    ) -> RewardBreakdownV3:
        """The Reward V2 computation with the shot terms replaced."""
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
                    attacking_half = self.attack_dir * env.ball_cm()[0] > 0.0
                    possession += self.possession_scale * (
                        1.0 if attacking_half else 0.2
                    )
        elif opponent_touch:
            self.last_touch_team = self.opponent_team
            self.possession_team = self.opponent_team
            self._shot_awarded = True

        # -- the live measurable shot proxy ------------------------------
        shot_proxy = self._shot_proxy(env, agent_touch)
        opp_shot = 0.0
        if self.opponent_shot_scale > 0.0 and opponent_touch and not agent_touch:
            opp_shot = -self._opponent_shot(env)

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

        defence = self._defence_term(env, agent_touch, ball_velocity_before)
        touch = self._touch_term(env, agent_touch, ball_velocity_before)
        touch_height = self._touch_height(env, agent_touch)

        hold = 0.0
        if (self.hold_mode == "legacy" and goal_team is None
                and self.possession_team == self.agent_team):
            hold = self.hold_scale

        # -- manoeuvre window --------------------------------------------
        manoeuvre = 0.0
        events = getattr(car, "last_action_events", {}) or {}
        if "dodge" in events or "double_jump" in events or "air_jump" in events:
            self._manoeuvre_timer = self.manoeuvre_window_s
            self._manoeuvre_armed = True
        if self._manoeuvre_armed:
            if touch > 0.0 or (agent_touch and defence > 0.0):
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

        # -- potential-based possession shaping (hold_mode="potential") ------
        if self.hold_mode == "potential":
            phi = self.hold_potential if self.possession_team == self.agent_team else 0.0
            hold = self.hold_gamma * phi - self._hold_phi
            self._hold_phi = phi

        # -- V9l goal-side potential --------------------------------------
        goalside = 0.0
        if self.goalside_potential > 0.0:
            phi = 0.0
            if goal_team is None:
                bu = self.attack_dir * float(env.ball_cm()[0])
                cu = self.attack_dir * float(car.to_cm()[0])
                if bu < 0.0 and cu < bu:
                    phi = self.goalside_potential
            goalside = self.hold_gamma * phi - self._goalside_phi
            self._goalside_phi = phi

        # -- V9m ball-position potential -----------------------------------
        ball_goal = 0.0
        if self.ball_goal_potential > 0.0:
            phi = 0.0
            if goal_team is None:
                u = self.attack_dir * float(env.ball_cm()[0])
                phi = self.ball_goal_potential * max(-1.0, min(1.0, u / max(1.0, self.half_width_cm)))
            if self._ball_goal_phi is not None:
                ball_goal = self.hold_gamma * phi - self._ball_goal_phi
            self._ball_goal_phi = phi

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
        ):
            idle = -self.idle_cost

        spin = 0.0
        if abs(float(control.get("air_roll", 0.0))) > 0.05:
            self._spin_time += getattr(env, "dt_s", 1.0 / 30.0)
        else:
            self._spin_time = 0.0
        if self._spin_time > 0.6:
            spin = -self.spin_cost

        total = (
            goal
            + conceded
            + own_goal_penalty
            + shot_proxy
            + progress
            + possession
            + touch
            + hold
            + defence
            + manoeuvre
            + idle
            + rejected
            + spin
            + touch_height
            + goalside
            + ball_goal
            + opp_shot
        )
        return RewardBreakdownV3(
            goal=goal,
            conceded=conceded,
            own_goal_penalty=own_goal_penalty,
            shot_proxy=shot_proxy,
            progress=progress,
            possession=possession,
            touch=touch,
            hold=hold,
            defence=defence,
            manoeuvre=manoeuvre,
            idle_cost=idle,
            rejected_cost=rejected,
            spin_cost=spin,
            total=total,
            own_goal=own_goal,
            touch_height=touch_height,
            opp_shot=opp_shot,
            goalside=goalside,
            ball_goal=ball_goal,
        )
