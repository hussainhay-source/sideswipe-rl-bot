"""Gymnasium environment for Rocket League Sideswipe (2D).

The environment simulates one field, one ball and one car (optionally a simple
scripted opponent).  All physics constants come from :mod:`sideswipe.data`,
which is loaded from ``physics.json`` extracted out of the game package.

Coordinate system (centimetres, matching the game):
    +X -> towards the orange goal
    +Y -> up
    the agent's blue car defends the left goal (x = -half_width).
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

try:  # gymnasium >= 1.0
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover
    import gym
    from gym import spaces  # type: ignore

from Box2D import b2Vec2, b2World, b2_dynamicBody

from .arena import Arena, attach_contact_listener
from .arena_spec import ArenaSpec
from .data import CFG, arena_spec
from .vehicle import Vehicle
from .world import make_circle

DT = float(CFG["engine"]["fixed_timestep"])
BALL = CFG["ball"]
CAL = CFG["calibration"]

BALL_R = float(BALL["radius_cm"])
BALL_SOFT = float(BALL["soft_velocity_cap_cm_s"])
BALL_HARD = float(BALL["hard_velocity_cap_cm_s"])
CAR_HARD = float(CFG["vehicle"]["drive"]["hard_velocity_cap_cm_s"])

OBS_DIM = 19


class SideswipeEnv(gym.Env):
    """1v1 / free-play Sideswipe environment."""

    metadata = {"render_modes": ["ansi", "human"], "render_fps": 30}

    def __init__(
        self,
        render_mode: Optional[str] = None,
        team: str = "blue",
        opponent: str = "none",       # "none" | "scripted"
        episode_seconds: float = 60.0,
        arena_chains=None,
        kickoff_jitter: float = 120.0,
        action_mode: str = "dict",    # "dict" | "box"
        shaping_scale: float = 3.0,
        approach_scale: float = 0.5,
        frame_skip: int = 1,
        arena: str | ArenaSpec | None = None,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.team = team
        self.opponent_kind = opponent
        self.max_steps = int(round(episode_seconds / DT))
        self.arena_chains = arena_chains
        self.kickoff_jitter = float(kickoff_jitter)
        self.action_mode = action_mode
        self.shaping_scale = float(shaping_scale)
        self.approach_scale = float(approach_scale)
        self.frame_skip = int(frame_skip)
        self.ball_radius = BALL_R

        # Arena geometry: one spec drives *everything* (collisions, car clamp,
        # goal zones, aiming, observations, rendering).  Never read a global.
        self.spec: ArenaSpec = arena_spec(arena)
        self.arena_key = self.spec.key
        self.half_width = self.spec.half_width_cm
        self.ceiling = self.spec.ceiling_cm
        self.goal_height = self.spec.goal_height_cm
        self.goal_depth = self.spec.goal_depth_cm
        self.goal_front = self.spec.goal_front_cm
        self.goal_back = self.spec.goal_back_cm

        if action_mode == "box":
            # [move, roll, jump, boost] in [-1, 1]
            self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        else:
            self.action_space = spaces.Dict(
                {
                    "move": spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32),
                    "jump": spaces.Discrete(2),
                    "boost": spaces.Discrete(2),
                    "roll": spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32),
                }
            )
        self.observation_space = spaces.Box(
            -10.0, 10.0, shape=(OBS_DIM,), dtype=np.float32
        )

        self.world: Optional[b2World] = None
        self.arena: Optional[Arena] = None
        self.car: Optional[Vehicle] = None
        self.opponent: Optional[Vehicle] = None
        self.ball = None
        self._prev_jump = 0
        self._prev_jump_opp = 0
        self.steps = 0
        self.score = {"blue": 0, "orange": 0}

    # ------------------------------------------------------------------
    # core API
    # ------------------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if not hasattr(self, "_rng"):
            self._rng = np.random.default_rng()

        self.world = b2World(gravity=(0.0, -9.8), doSleep=True)
        attach_contact_listener(self.world)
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

        self.car = Vehicle(
            self.world, -self.half_width * 0.55, 40.0, 0.0, team="blue", arena=self.spec
        )
        if self.opponent_kind != "none":
            self.opponent = Vehicle(
                self.world,
                self.half_width * 0.55,
                40.0,
                math.pi,
                team="orange",
                arena=self.spec,
            )
        else:
            self.opponent = None

        self._prev_jump = 0
        self._prev_jump_opp = 0
        self._opp_jump_prev = False
        self.steps = 0
        self.episode_return = 0.0
        self.score = {"blue": 0, "orange": 0}
        self._prev_phi = None
        self._prev_car_dist = None

        return self._obs(), {}

    def step(self, action):
        assert self.world is not None and self.car is not None
        total_reward = 0.0
        terminated = False
        info = {}
        for _ in range(max(1, self.frame_skip)):
            reward, terminated, info = self._physics_step(action)
            total_reward += reward
            if terminated or self.steps >= self.max_steps:
                break
        truncated = self.steps >= self.max_steps
        return self._obs(), float(total_reward), bool(terminated), bool(truncated), info

    def _physics_step(self, action):
        self.steps += 1

        car_action = self._decode_action(action, "agent")
        self.car.pre_step(DT, car_action)

        if self.opponent is not None:
            self.opponent.pre_step(DT, self._scripted_action())

        self.world.Step(DT, 8, 3)

        self.car.post_step(DT)
        if self.opponent is not None:
            self.opponent.post_step(DT)

        self._apply_ball_limits()

        reward, terminated = self._reward_and_goal()
        self.episode_return += reward

        info = {
            "score": dict(self.score),
            "steps": self.steps,
            "ball_speed": float(self._ball_speed()),
            "car_grounded": bool(self.car.grounded),
            "arena": self.spec.key,
        }
        return float(reward), bool(terminated), info

    # ------------------------------------------------------------------
    # inputs
    # ------------------------------------------------------------------
    def _decode_action(self, action: Any, who: str) -> dict:
        prev = self._prev_jump if who == "agent" else self._prev_jump_opp

        if isinstance(action, dict):
            move = float(np.asarray(action.get("move", [0.0])).reshape(-1)[0])
            roll = float(np.asarray(action.get("roll", [0.0])).reshape(-1)[0])
            jump_raw = int(np.asarray(action.get("jump", 0)).reshape(-1)[0])
            boost_raw = int(np.asarray(action.get("boost", 0)).reshape(-1)[0])
        else:  # assume array [move, roll, jump, boost]
            arr = np.asarray(action).reshape(-1)
            move = float(arr[0]) if arr.size > 0 else 0.0
            roll = float(arr[1]) if arr.size > 1 else 0.0
            thr = 0.0 if self.action_mode == "box" else 0.5
            jump_raw = int(arr[2] > thr) if arr.size > 2 else 0
            boost_raw = int(arr[3] > thr) if arr.size > 3 else 0

        jump = bool(jump_raw and not prev)
        boost = bool(boost_raw)

        if who == "agent":
            self._prev_jump = jump_raw
        else:
            self._prev_jump_opp = jump_raw

        return {
            "move": max(-1.0, min(1.0, move)),
            "roll": max(-1.0, min(1.0, roll)),
            "jump": jump,
            "boost": boost,
        }

    def _scripted_action(self) -> dict:
        """Heuristic chase policy for the orange car (see sideswipe.baseline)."""
        from .baseline import ScriptedBot

        if not hasattr(self, "_bot"):
            self._bot = ScriptedBot("orange")
        return self._bot.act_dict(self, self.opponent)

    # ------------------------------------------------------------------
    # ball limits
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # reward / goals
    # ------------------------------------------------------------------
    def _reward_and_goal(self) -> tuple[float, bool]:
        bx, by = self.ball_cm()
        conceded = self.arena.ball_in_goal(bx, by)
        terminated = False
        reward = 0.0

        if conceded is not None:
            if conceded == "blue":
                reward -= 10.0
                self.score["orange"] += 1
            else:
                reward += 10.0
                self.score["blue"] += 1
            terminated = True
        else:
            reward += self._shaping()

        return reward, terminated

    def _shaping(self) -> float:
        """Dense guidance: move the ball goal-ward, and get to the ball.

        Both terms are plain distance deltas, not discounted potentials, so
        standing still earns exactly zero — a ``gamma * phi(s') - phi(s)`` form
        pays a small constant bonus every step whenever ``phi`` is negative,
        which the agent happily farms by parking in a corner instead of scoring.
        """
        bx, by = self.ball_cm()
        cx, cy = self.car.pos
        gx, gy = self.arena.goal_centres["orange"]

        phi = -math.hypot(bx - gx, by - gy) / (2.0 * self.half_width)
        car_dist = math.hypot(bx - cx, by - cy)

        prev_phi, prev_car = self._prev_phi, self._prev_car_dist
        self._prev_phi, self._prev_car_dist = phi, car_dist
        if prev_phi is None:
            return 0.0

        reward = (phi - prev_phi) * self.shaping_scale
        reward += (prev_car - car_dist) / (2.0 * self.half_width) * self.approach_scale
        return reward

    # ------------------------------------------------------------------
    # observations
    # ------------------------------------------------------------------
    def _obs(self) -> np.ndarray:
        cx, cy, ca = self.car.to_cm()
        cvx, cvy = self.car.velocity_cm()
        bx, by = self.ball_cm()
        bvx, bvy = self.ball_velocity_cm()

        obs = np.array(
            [
                cx / self.half_width,
                cy / self.ceiling,
                cvx / CAR_HARD,
                cvy / CAR_HARD,
                math.sin(ca),
                math.cos(ca),
                self.car.angvel / 62.8,
                1.0 if self.car.grounded else 0.0,
                self.car.boost / 100.0,
                self.car.jumps_used / 2.0,
                bx / self.half_width,
                by / self.ceiling,
                bvx / BALL_HARD,
                bvy / BALL_HARD,
                self.ball.angularVelocity / 8.0,
                (bx - cx) / self.half_width,
                (by - cy) / self.ceiling,
                (bvx - cvx) / BALL_HARD,
                (bvy - cvy) / BALL_HARD,
            ],
            dtype=np.float32,
        )
        return np.clip(obs, -10.0, 10.0)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def ball_cm(self) -> tuple[float, float]:
        p = self.ball.position
        return p.x * 100.0, p.y * 100.0

    def ball_velocity_cm(self) -> tuple[float, float]:
        v = self.ball.linearVelocity
        return v.x * 100.0, v.y * 100.0

    def _ball_speed(self) -> float:
        return math.hypot(*self.ball_velocity_cm())

    # ------------------------------------------------------------------
    # rendering
    # ------------------------------------------------------------------
    def render(self):
        if self.render_mode is None:
            return None
        frame = self._ascii_frame()
        if self.render_mode == "human":
            print(frame)
            return None
        return frame

    def _ascii_frame(self, cols: int = 64, rows: int = 22) -> str:
        grid = [[" "] * cols for _ in range(rows)]

        def project(x, y):
            u = int((x + self.half_width) / (2.0 * self.half_width) * (cols - 1))
            v = int((1.0 - y / self.ceiling) * (rows - 1))
            return max(0, min(cols - 1, u)), max(0, min(rows - 1, v))

        # arena outline
        for x, y in self.arena.outline():
            u, v = project(x, y)
            grid[v][u] = "#"

        # goals
        for team, (x0, x1, y0, y1) in self.arena.goal_zones.items():
            ch = "B" if team == "blue" else "O"
            for yy in np.linspace(y0, y1, 6):
                u, v = project((x0 + x1) * 0.5, yy)
                grid[v][u] = ch

        bx, by = self.ball_cm()
        u, v = project(bx, by)
        grid[v][u] = "o"

        for car, ch in ((self.car, "A"), (self.opponent, "E")):
            if car is None:
                continue
            cx, cy, _ = car.to_cm()
            u, v = project(cx, cy)
            grid[v][u] = ch

        header = (
            f"step {self.steps:4d}  blue {self.score['blue']} - {self.score['orange']} orange"
            f"  ball {self._ball_speed():6.0f} cm/s"
        )
        return header + "\n" + "\n".join("".join(r) for r in grid)

    def close(self):
        self.world = None
