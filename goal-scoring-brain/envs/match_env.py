"""Team-correct 1v1 match environment built on the vendored PhysicsGym.

The vendored ``SideswipeEnv`` is a one-agent environment whose constructor
ignores ``team`` and always places the agent's car on the blue side.  MatchEnv
does not patch the vendor.  It composes the same Box2D arena, Vehicle, ball and
fixed 30 Hz step, but creates both cars explicitly for the requested teams.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional

import numpy as np
from Box2D import b2Vec2, b2World, b2_dynamicBody
from gymnasium import spaces

try:  # gymnasium is the supported runtime; this keeps imports explicit.
    import gymnasium as gym
except ImportError:  # pragma: no cover
    import gym  # type: ignore

from project_paths import ensure_vendor_on_path

ensure_vendor_on_path()

from sideswipe.arena import Arena  # noqa: E402
from sideswipe.arena_spec import ArenaSpec  # noqa: E402
from sideswipe.baseline import ScriptedBot  # noqa: E402
from sideswipe.data import CFG, arena_spec  # noqa: E402
from sideswipe.vehicle import Vehicle  # noqa: E402
from sideswipe.world import GameContactListener, make_circle, vec_to_m  # noqa: E402

from actions.v1 import ActionV1  # noqa: E402
from envs.scfield_arena import is_scfield, resolve_arena  # noqa: E402
from envs.team_vehicle import TeamVehicle  # noqa: E402
from observations.v1 import OBS_DIM, ObservationV1  # noqa: E402
from rewards.v1 import RewardBreakdown, RewardV1  # noqa: E402
from state import BallSnapshot, CarSnapshot, MatchSnapshot  # noqa: E402

DT = float(CFG["engine"]["fixed_timestep"])
BALL = CFG["ball"]
CAL = CFG["calibration"]
BALL_R = float(BALL["radius_cm"])
BALL_SOFT = float(BALL["soft_velocity_cap_cm_s"])
BALL_HARD = float(BALL["hard_velocity_cap_cm_s"])
CAR_HARD = float(CFG["vehicle"]["drive"]["hard_velocity_cap_cm_s"])

TEAMS = ("blue", "orange")
_OTHER = {"blue": "orange", "orange": "blue"}
_KICKOFF_Y = 40.0


class MatchContactListener(GameContactListener):
    """Preserve PhysicsGym's material overrides and record ball/car contacts."""

    def __init__(self) -> None:
        super().__init__()
        self.ball_body = None
        self.car_bodies: dict[str, Any] = {}
        self.touches: list[str] = []

    def bind(self, ball_body: Any, cars: dict[str, Vehicle]) -> None:
        self.ball_body = ball_body
        self.car_bodies = {team: car.body for team, car in cars.items()}
        # Box2D wraps the same native body in different Python objects, so
        # identity comparison is not reliable inside callbacks.  User data is.
        ball_body.userData = "ball"
        for team, car in cars.items():
            car.body.userData = team

    def clear(self) -> None:
        self.touches.clear()

    def BeginContact(self, contact) -> None:  # noqa: N802 (Box2D casing)
        if self.ball_body is None:
            return
        body_a = contact.fixtureA.body
        body_b = contact.fixtureB.body
        user_a = getattr(body_a, "userData", None)
        user_b = getattr(body_b, "userData", None)
        if user_a == "ball" and user_b in self.car_bodies:
            team = str(user_b)
        elif user_b == "ball" and user_a in self.car_bodies:
            team = str(user_a)
        else:
            return
        if team not in self.touches:
            self.touches.append(team)


class MatchEnv(gym.Env):
    """A 1v1 Sideswipe match with explicit team orientation.

    Parameters
    ----------
    arena:
        ``"basic"`` or ``"longfield"``.
    team / agent_team:
        Team controlled by the Action V1 agent.  ``team`` is accepted as an
        alias so the previously ignored ``team="orange"`` call is meaningful.
    opponent_team:
        Defaults to the other team and may not equal the agent team.
    opponent:
        ``"scripted"`` for the vendored ScriptedBot, or ``"none"``/``"idle"``
        for an unpowered second car.
    opponent_policy:
        Optional object exposing ``act_dict(env, vehicle)``.  The evaluation
        harness uses this to drive both sides through the same Action V1
        quantizer while keeping the policy scripted.
    episode_seconds, max_goals, kickoff_jitter, frame_skip:
        Match controls.  The default is a one-goal sudden-death match; at
        timeout a score comparison produces win/loss/draw.
    """

    metadata = {"render_modes": [], "render_fps": 30}

    def __init__(
        self,
        arena: str | ArenaSpec | None = "longfield",
        team: str | None = None,
        agent_team: str | None = None,
        opponent_team: str | None = None,
        opponent: str = "scripted",
        episode_seconds: float = 60.0,
        max_goals: int = 1,
        kickoff_jitter: float = 120.0,
        frame_skip: int = 1,
        arena_chains: Iterable[Iterable[tuple[float, float]]] | None = None,
        observation_builder: ObservationV1 | None = None,
        reward_fn: RewardV1 | None = None,
        opponent_policy: Any = None,
    ):
        super().__init__()
        if team is not None and agent_team is not None and team != agent_team:
            raise ValueError("team and agent_team disagree")
        chosen_agent = str(agent_team or team or "blue").lower()
        if chosen_agent not in TEAMS:
            raise ValueError(f"unknown agent team {chosen_agent!r}")
        chosen_opponent = str(opponent_team or _OTHER[chosen_agent]).lower()
        if chosen_opponent not in TEAMS:
            raise ValueError(f"unknown opponent team {chosen_opponent!r}")
        if chosen_opponent == chosen_agent:
            raise ValueError("agent and opponent must be on different teams")

        # "scfield" resolves to the S.C. Field spec; every other value is unchanged.
        self.spec: ArenaSpec = arena_spec(resolve_arena(arena))
        self.arena_key = self.spec.key
        self.half_width = self.spec.half_width_cm
        self.ceiling = self.spec.ceiling_cm
        self.goal_height = self.spec.goal_height_cm
        self.goal_depth = self.spec.goal_depth_cm
        self.goal_front = self.spec.goal_front_cm
        self.goal_back = self.spec.goal_back_cm

        self.agent_team = chosen_agent
        self.opponent_team = chosen_opponent
        self.team = chosen_agent
        self.attack_dir = 1.0 if self.agent_team == "blue" else -1.0
        self.opponent_kind = str(opponent).lower()
        if self.opponent_kind not in {"scripted", "none", "idle"}:
            raise ValueError("opponent must be 'scripted', 'none' or 'idle'")
        self._opponent_policy = opponent_policy
        if opponent_policy is not None and not hasattr(opponent_policy, "act_dict"):
            raise TypeError("opponent_policy must expose act_dict(env, vehicle)")
        if self.opponent_kind == "scripted" and opponent_policy is None:
            self._opponent_bot: ScriptedBot | None = ScriptedBot(self.opponent_team)
        else:
            self._opponent_bot = None

        self.episode_seconds = float(episode_seconds)
        if self.episode_seconds <= 0:
            raise ValueError("episode_seconds must be positive")
        self.max_steps = max(1, int(round(self.episode_seconds / DT)))
        self.max_goals = int(max_goals)
        if self.max_goals < 1:
            raise ValueError("max_goals must be at least 1")
        self.kickoff_jitter = float(kickoff_jitter)
        self.frame_skip = int(frame_skip)
        if self.frame_skip < 1:
            raise ValueError("frame_skip must be at least 1")
        self.arena_chains = None if arena_chains is None else [list(map(tuple, c)) for c in arena_chains]
        self.observation_builder = observation_builder or ObservationV1()
        self.reward_fn = reward_fn or RewardV1()

        # The action space is intentionally the required discrete V1 shape.
        self.action_space = spaces.MultiDiscrete([3, 2, 2])
        self.observation_space = spaces.Box(
            -10.0, 10.0, shape=(OBS_DIM,), dtype=np.float32
        )

        self.world: Optional[b2World] = None
        self.arena: Optional[Arena] = None
        self.ball = None
        self.cars: dict[str, Vehicle] = {}
        self.listener: Optional[MatchContactListener] = None
        self._rng = np.random.default_rng()
        self._prev_jump: dict[str, bool] = {team: False for team in TEAMS}
        self.steps = 0
        self.score = {"blue": 0, "orange": 0}
        self._terminated = False
        self._truncated = False
        self._outcome = "ongoing"
        self._own_goal = False
        self._last_goal: dict[str, Any] | None = None
        self._last_reward = RewardBreakdown()

    # ------------------------------------------------------------------
    # gymnasium API
    # ------------------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if is_scfield(self.spec):
            # The V1 TeamVehicle uses the vendor clamp, which only knows a
            # ground-level goal notch; S.C. Field needs ActionV2Env/ScreenEnv.
            raise NotImplementedError(
                "S.C. Field is supported by ActionV2Env / ScreenEnv only (MechanicsVehicle clamp)"
            )
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self.world = b2World(gravity=(0.0, -9.8), doSleep=True)
        self.listener = MatchContactListener()
        self.world.contactListener = self.listener
        self.arena = Arena(self.world, self.spec, self.arena_chains)

        jitter = float(self._rng.uniform(-self.kickoff_jitter, self.kickoff_jitter))
        self.ball = make_circle(
            self.world,
            radius_cm=BALL_R,
            x_cm=jitter * 0.25,
            y_cm=BALL_R + 3.0,
            density=float(BALL["density"]),
            friction=float(BALL["friction"]),
            restitution=float(BALL["restitution"]),
            category="Ball",
            body_type=b2_dynamicBody,
            bullet=bool(BALL["bullet"]),
            gravity_scale=float(BALL["gravity_scale"]),
        )

        blue_x = -self.half_width * 0.55
        orange_x = self.half_width * 0.55
        self.cars = {
            "blue": TeamVehicle(
                self.world, blue_x, _KICKOFF_Y, 0.0, team="blue", arena=self.spec
            ),
            "orange": TeamVehicle(
                self.world, orange_x, _KICKOFF_Y, math.pi, team="orange", arena=self.spec
            ),
        }
        self.listener.bind(self.ball, self.cars)

        self.steps = 0
        self.score = {"blue": 0, "orange": 0}
        self._terminated = False
        self._truncated = False
        self._outcome = "ongoing"
        self._own_goal = False
        self._last_goal = None
        self._last_reward = RewardBreakdown()
        self._prev_jump = {team: False for team in TEAMS}
        self.reward_fn.reset(
            agent_team=self.agent_team,
            opponent_team=self.opponent_team,
            attack_dir=self.attack_dir,
            half_width_cm=self.half_width,
        )
        return self._obs(), {
            "arena": self.arena_key,
            "agent_team": self.agent_team,
            "opponent_team": self.opponent_team,
            "raw_state_schema": "gsb.raw_state.v1",
        }

    def step(self, action):
        total_reward = 0.0
        info: dict[str, Any] = {}
        for _ in range(self.frame_skip):
            if self._terminated or self._truncated:
                break
            reward, terminated, truncated, info = self._physics_step(action)
            total_reward += reward
            if terminated or truncated:
                break
        if info:
            info["total_reward"] = float(total_reward)
            info["frame_skip"] = self.frame_skip
        return (
            self._obs(),
            float(total_reward),
            bool(self._terminated),
            bool(self._truncated),
            info,
        )

    def _physics_step(self, action) -> tuple[float, bool, bool, dict[str, Any]]:
        if self.world is None or self.ball is None or self.arena is None:
            raise RuntimeError("MatchEnv.reset() must be called before step()")
        if self.listener is None:
            raise RuntimeError("contact listener is not attached")

        self.steps += 1
        agent_control = ActionV1.to_control(action)
        opponent_control = self._opponent_control()
        ball_velocity_before = self.ball_velocity_cm()
        self.listener.clear()

        controls = {
            self.agent_team: agent_control,
            self.opponent_team: opponent_control,
        }
        agent_jump_pressed = False
        for team in TEAMS:
            car = self.cars[team]
            requested = controls[team]
            raw_jump = bool(requested.get("jump", False))
            jump_pressed = raw_jump and not self._prev_jump[team]
            self._prev_jump[team] = raw_jump
            if team == self.agent_team:
                agent_jump_pressed = jump_pressed
            car.pre_step(
                DT,
                {
                    "move": float(np.clip(requested.get("move", 0.0), -1.0, 1.0)),
                    "roll": float(np.clip(requested.get("roll", 0.0), -1.0, 1.0)),
                    "jump": jump_pressed,
                    "boost": bool(requested.get("boost", False)),
                },
            )

        self.world.Step(DT, 8, 3)
        for team in TEAMS:
            self.cars[team].post_step(DT)
        self._apply_ball_limits()

        goal_team = self.arena.ball_in_goal(*self.ball_cm())
        touches = tuple(self.listener.touches)
        reward_parts = self.reward_fn.compute(
            self,
            touches=touches,
            goal_team=goal_team,
            ball_velocity_before=ball_velocity_before,
            control=agent_control,
            jump_pressed=agent_jump_pressed,
        )
        self._last_reward = reward_parts
        self._own_goal = bool(reward_parts.own_goal)

        goal_scored = goal_team is not None
        scorer = None
        if goal_scored:
            # Arena.ball_in_goal returns the team defending the goal.
            scorer = _OTHER[goal_team]
            self.score[scorer] += 1
            self._last_goal = {
                "goal_team": goal_team,
                "scorer": scorer,
                "agent_scored": scorer == self.agent_team,
                "own_goal": self._own_goal,
                "step": self.steps,
            }

        self._terminated = False
        self._truncated = False
        if goal_scored and max(self.score.values()) >= self.max_goals:
            self._terminated = True
        elif self.steps >= self.max_steps:
            self._truncated = True
        elif goal_scored:
            # A non-terminal goal in a multi-goal match restarts at kickoff.
            self._reset_positions()

        self._outcome = self._calculate_outcome()

        info = {
            "score": dict(self.score),
            "steps": self.steps,
            "arena": self.arena_key,
            "agent_team": self.agent_team,
            "opponent_team": self.opponent_team,
            "goal": goal_scored,
            "goal_team": goal_team,
            "scorer": scorer,
            "own_goal": self._own_goal,
            "last_goal": dict(self._last_goal) if self._last_goal else None,
            "outcome": self._outcome,
            "terminated_reason": (
                "goal" if self._terminated else "timeout" if self._truncated else None
            ),
            "time_elapsed_s": self.steps * DT,
            "time_remaining_s": max(0.0, (self.max_steps - self.steps) * DT),
            "last_touch": self.reward_fn.last_touch_team,
            "possession": self.reward_fn.possession_team,
            "reward_breakdown": reward_parts.as_dict(),
            "ball_speed": float(self._ball_speed()),
            "agent_grounded": bool(self.agent_car.grounded),
            "opponent_grounded": bool(self.opponent_car.grounded),
        }
        return float(reward_parts.total), bool(self._terminated), bool(self._truncated), info

    # ------------------------------------------------------------------
    # controls / kickoff / limits
    # ------------------------------------------------------------------
    def _opponent_control(self) -> dict[str, Any]:
        if self._opponent_policy is not None:
            action = self._opponent_policy.act_dict(self, self.opponent_car)
        elif self._opponent_bot is not None:
            action = self._opponent_bot.act_dict(self, self.opponent_car)
        else:
            return {"move": 0.0, "roll": 0.0, "jump": False, "boost": False}
        return {
            "move": float(np.clip(action.get("move", 0.0), -1.0, 1.0)),
            "roll": float(np.clip(action.get("roll", 0.0), -1.0, 1.0)),
            "jump": bool(action.get("jump", False)),
            "boost": bool(action.get("boost", False)),
        }

    def _reset_positions(self) -> None:
        if self.world is None or self.ball is None or self.arena is None:
            return
        jitter = float(self._rng.uniform(-self.kickoff_jitter, self.kickoff_jitter))
        self.ball.transform = (vec_to_m(jitter * 0.25, BALL_R + 3.0), 0.0)
        self.ball.linearVelocity = b2Vec2(0.0, 0.0)
        self.ball.angularVelocity = 0.0
        self.ball.awake = True
        self.cars["blue"].reset(-self.half_width * 0.55, _KICKOFF_Y, 0.0)
        self.cars["orange"].reset(self.half_width * 0.55, _KICKOFF_Y, math.pi)
        self._prev_jump = {team: False for team in TEAMS}
        self.reward_fn.reset(
            agent_team=self.agent_team,
            opponent_team=self.opponent_team,
            attack_dir=self.attack_dir,
            half_width_cm=self.half_width,
        )
        if self.listener is not None:
            self.listener.clear()

    def _apply_ball_limits(self) -> None:
        body = self.ball
        v = body.linearVelocity
        vx, vy = v.x * 100.0, v.y * 100.0
        speed = math.hypot(vx, vy)

        if speed > BALL_SOFT:
            excess = speed - BALL_SOFT
            rate = float(CAL["ball_soft_cap_drag_rate_per_s"])
            excess *= math.exp(-rate * DT)
            new_speed = BALL_SOFT + excess
            if new_speed < speed:
                k = new_speed / speed
                vx *= k
                vy *= k
                speed = new_speed

        if speed > BALL_HARD:
            k = BALL_HARD / speed
            vx *= k
            vy *= k

        body.linearVelocity = b2Vec2(vx / 100.0, vy / 100.0)

        w = body.angularVelocity
        soft_w = 4.0
        if abs(w) > soft_w:
            drag = float(CAL["ball_angular_drag_rate_per_s"])
            w *= math.exp(-drag * DT)
        hard_w = float(BALL["hard_angular_velocity_cap_rad_s"])
        if abs(w) > hard_w:
            w = math.copysign(hard_w, w)
        body.angularVelocity = w

    def _calculate_outcome(self) -> str:
        if not (self._terminated or self._truncated):
            return "ongoing"
        agent_score = self.score[self.agent_team]
        opponent_score = self.score[self.opponent_team]
        if agent_score > opponent_score:
            return "win"
        if agent_score < opponent_score:
            return "loss"
        return "draw"

    # ------------------------------------------------------------------
    # state
    # ------------------------------------------------------------------
    @property
    def agent_car(self) -> Vehicle:
        return self.cars[self.agent_team]

    @property
    def opponent_car(self) -> Vehicle:
        return self.cars[self.opponent_team]

    @property
    def car(self) -> Vehicle:
        """Compatibility alias: the agent's car."""
        return self.agent_car

    @property
    def opponent(self) -> Vehicle:
        """Compatibility alias: the opponent's car."""
        return self.opponent_car

    @property
    def outcome(self) -> str:
        return self._outcome

    @property
    def terminated(self) -> bool:
        return self._terminated

    @property
    def truncated(self) -> bool:
        return self._truncated

    def ball_cm(self) -> tuple[float, float]:
        p = self.ball.position
        return p.x * 100.0, p.y * 100.0

    def ball_velocity_cm(self) -> tuple[float, float]:
        v = self.ball.linearVelocity
        return v.x * 100.0, v.y * 100.0

    def _ball_speed(self) -> float:
        return math.hypot(*self.ball_velocity_cm())

    def _car_snapshot(self, team: str) -> CarSnapshot:
        car = self.cars[team]
        x, y, angle = car.to_cm()
        vx, vy = car.velocity_cm()
        return CarSnapshot(
            team=team,
            x_cm=float(x),
            y_cm=float(y),
            vx_cm_s=float(vx),
            vy_cm_s=float(vy),
            angle_rad=float(angle),
            angular_velocity_rad_s=float(car.angvel),
            grounded=bool(car.grounded),
            boost=float(car.boost),
            jumps_used=int(car.jumps_used),
            air_time_s=float(car.air_time),
            jump_thrust_s=float(car.jump_thrust),
            air_lock_s=float(car.air_lock),
            normal_x=float(car.normal[0]),
            normal_y=float(car.normal[1]),
            goal_timer_s=float(car.goal_timer),
            turn_progress=float(getattr(car, "turn_progress", 0.0)),
        )

    def snapshot(self) -> MatchSnapshot:
        """Return an immutable, plain-number snapshot of the current match."""
        if self.world is None or self.ball is None or self.arena is None:
            raise RuntimeError("MatchEnv.reset() must be called before snapshot()")
        bx, by = self.ball_cm()
        bvx, bvy = self.ball_velocity_cm()
        ball = BallSnapshot(
            x_cm=float(bx),
            y_cm=float(by),
            vx_cm_s=float(bvx),
            vy_cm_s=float(bvy),
            angular_velocity_rad_s=float(self.ball.angularVelocity),
            radius_cm=float(BALL_R),
        )
        elapsed = self.steps * DT
        remaining = max(0.0, (self.max_steps - self.steps) * DT)
        return MatchSnapshot(
            arena_key=self.arena_key,
            arena_label=self.spec.label,
            half_width_cm=float(self.half_width),
            ceiling_cm=float(self.ceiling),
            goal_height_cm=float(self.goal_height),
            goal_depth_cm=float(self.goal_depth),
            goal_front_cm=float(self.goal_front),
            goal_back_cm=float(self.goal_back),
            goal_zones=dict(self.arena.goal_zones),
            goal_centres=dict(self.arena.goal_centres),
            ball=ball,
            cars={
                "blue": self._car_snapshot("blue"),
                "orange": self._car_snapshot("orange"),
            },
            score=dict(self.score),
            max_goals=self.max_goals,
            dt_s=DT,
            step=self.steps,
            max_steps=self.max_steps,
            elapsed_s=float(elapsed),
            remaining_s=float(remaining),
            agent_team=self.agent_team,
            opponent_team=self.opponent_team,
            attack_direction=float(self.attack_dir),
            last_touch_team=self.reward_fn.last_touch_team,
            possession_team=self.reward_fn.possession_team,
            outcome=self._outcome,
            own_goal=self._own_goal,
            terminated=self._terminated,
            truncated=self._truncated,
        )

    def _obs(self) -> np.ndarray:
        return self.observation_builder.build(self.snapshot())

    def close(self) -> None:
        self.world = None
        self.arena = None
        self.ball = None
        self.cars = {}
        self.listener = None
