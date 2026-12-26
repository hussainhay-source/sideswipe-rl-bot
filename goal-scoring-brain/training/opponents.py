"""Training opponents for the Action V2 self-play / curriculum.

The opponents are *rule based* on purpose: they provide a stable, diverse
curriculum so the learned agent faces opponents of very different strength.
The agent itself is never given a rule-based controller - it has to learn.

Every opponent exposes the same interface::

    opponent.reset()
    action = opponent.act(env)      # -> six integer Action V2 components

Opponents
---------
``idle``          does nothing (a free goal, used for smoke tests).
``scripted``      a V2 port of the vendored ``ScriptedBot`` idea: drive at the
                  ball and jump when close.  Deliberately weak.
``chaser_weak``   chases the ball slowly, with a reaction delay, no boost and
                  no shooting.
``chaser``        chases the ball, aims at the goal, jumps to hit, boosts
                  when far away.
``chaser_strong`` the same but with boost, dodge shots (Red) and real
                  defending.
``keeper``        stays in its own third and intercepts the ball.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# Action V2 flip indices (car frame): 0 neutral, 1 up, 2 up-forward,
# 3 forward, 4 down-forward, 5 down, 6 down-back, 7 back, 8 up-back.
FLIP_UP = 1
FLIP_UP_FORWARD = 2
FLIP_FORWARD = 3
FLIP_DOWN_FORWARD = 4
FLIP_DOWN = 5
FLIP_BACK = 7

IDLE_ACTION = np.asarray([1, 0, 0, 0, 0, 0], dtype=np.int64)


def _flip_index_for(dx: float, dy: float) -> int:
    """Quantise a local direction to the closest of the eight joystick sectors.

    The sectors are 45 degrees wide and centred on the eight directions, so
    the boundaries sit at 22.5, 67.5, ... degrees.
    """
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return FLIP_FORWARD
    angle = math.degrees(math.atan2(dy, dx)) % 360.0
    sector = int(round(angle / 45.0)) % 8
    return {
        0: FLIP_FORWARD,          # 0   forward
        1: FLIP_UP_FORWARD,       # 45  up-forward
        2: FLIP_UP,               # 90  up
        3: 8,                     # 135 up-back
        4: FLIP_BACK,             # 180 back
        5: 6,                     # 225 down-back
        6: FLIP_DOWN,             # 270 down
        7: FLIP_DOWN_FORWARD,     # 315 down-forward
    }[sector]


class BaseOpponent:
    """Common plumbing: jump edge detection and the action encoder."""

    def __init__(self, team: str, attack_dir: float, **_: Any):
        self.team = team
        # The direction this bot attacks: towards the *other* team's goal.
        self.attack_dir = 1.0 if team == "blue" else -1.0
        self._jump_prev = False
        self._steps = 0
        self._rng = np.random.default_rng(0)

    def reset(self) -> None:
        self._jump_prev = False
        self._steps = 0

    # -- helpers ------------------------------------------------------
    @property
    def car(self):
        """The car this opponent controls (its own team)."""
        return self._env.cars[self.team]

    def _opponent_goal_team(self, env: Any) -> str:
        """The team whose goal this bot attacks."""
        return env.opponent_team if self.team == env.agent_team else env.agent_team

    def _encode(
        self,
        *,
        drive: int = 1,
        jump: bool = False,
        boost: bool = False,
        flip: int = 0,
        air_roll: int = 0,
        air_control: int = 0,
    ) -> np.ndarray:
        return np.asarray(
            [int(drive), int(bool(jump)), int(bool(boost)), int(flip), int(air_roll), int(air_control)],
            dtype=np.int64,
        )

    def _drive_towards(self, car, target: tuple[float, float]) -> tuple[int, float]:
        """Return the drive command and the alignment of the car with the target."""
        fx, fy = car.forward
        dx = target[0] - car.pos[0]
        dy = target[1] - car.pos[1]
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return 1, 0.0
        ux, uy = dx / dist, dy / dist
        alignment = fx * ux + fy * uy
        if alignment > 0.35:
            return 2, alignment          # forward
        if alignment < -0.35:
            return 0, alignment          # backward
        return 1, alignment              # neutral


class IdleOpponent(BaseOpponent):
    def act(self, env: Any) -> np.ndarray:
        self._steps += 1
        return IDLE_ACTION.copy()


class ScriptedBotV2(BaseOpponent):
    """A V2 port of the vendored ScriptedBot: drive at the ball, jump when close."""

    def __init__(self, team: str, attack_dir: float, **kwargs: Any):
        super().__init__(team, attack_dir, **kwargs)

    def act(self, env: Any) -> np.ndarray:
        self._env = env
        self._steps += 1
        car = self.car
        ball = env.ball_cm()
        drive, _ = self._drive_towards(car, ball)
        distance = math.hypot(ball[0] - car.pos[0], ball[1] - car.pos[1])
        jump = distance < 320.0 and car.grounded
        return self._encode(drive=drive, jump=jump)


class ChaserBot(BaseOpponent):
    """Chase the ball, aim at the goal, hit it with a jump or a dodge."""

    def __init__(
        self,
        team: str,
        attack_dir: float,
        skill: float = 0.5,
        reaction_steps: int = 0,
        use_boost: bool = True,
        shoot: bool = True,
        defend: bool = True,
        **kwargs: Any,
    ):
        super().__init__(team, attack_dir, **kwargs)
        self.skill = float(skill)
        self.reaction_steps = int(reaction_steps)
        self.use_boost = bool(use_boost)
        self.shoot = bool(shoot)
        self.defend = bool(defend)
        self._target: tuple[float, float] | None = None
        self._pending_target: tuple[float, float] | None = None
        self._phase = 0

    def reset(self) -> None:
        super().reset()
        self._target = None
        self._pending_target = None
        self._phase = 0

    def act(self, env: Any) -> np.ndarray:
        self._env = env
        self._steps += 1
        car = self.car
        ball = env.ball_cm()
        goal = env.arena.goal_centres[self._opponent_goal_team(env)]
        own_goal = env.arena.goal_centres[self.team]
        half = env.half_width

        # Reaction delay: the bot acts on a stale target.
        if self._pending_target is None or self.reaction_steps == 0:
            self._pending_target = self._choose_target(env, ball, goal, own_goal, half)
        if self.reaction_steps == 0 or self._steps % (self.reaction_steps + 1) == 0:
            self._target = self._pending_target
        target = self._target or ball

        # A high ball is chased by driving *under* it, so the car is in place
        # when the ball comes down.
        if ball[1] > 260.0:
            target = (target[0], min(target[1], 80.0))

        drive, alignment = self._drive_towards(car, target)
        distance = math.hypot(ball[0] - car.pos[0], ball[1] - car.pos[1])

        jump = False
        boost = False
        flip = 0

        # Aim error: weaker bots aim less precisely.
        if self.skill < 1.0 and alignment > 0.0:
            wobble = math.sin(self._steps * 0.37) * (1.0 - self.skill) * 0.6
            drive = 2 if alignment + wobble > 0.2 else 1

        if self.use_boost and distance > 700.0 and alignment > 0.55 and car.boost > 15.0:
            boost = True

        if self.shoot:
            # The jump button is *held*: the bot has to release it between the
            # two presses, otherwise the second press is not an edge and the
            # dodge never happens.
            height_gap = abs(ball[1] - car.pos[1])
            reachable = height_gap < 90.0 + 70.0 * self.skill and ball[1] < 320.0
            if self._phase == 0:
                if (
                    car.grounded
                    and distance < 260.0 + 120.0 * self.skill
                    and alignment > 0.15
                    and reachable
                ):
                    jump = True
                    self._phase = 1
            elif self._phase == 1:
                # release for exactly one step
                self._phase = 2
            elif self._phase == 2:
                if not car.grounded and car.jumps_used <= 1:
                    jump = True
                    flip = self._flip_for_ball(car, ball)
                    self._phase = 3
                elif car.grounded and car.jumps_used == 0:
                    # The jump did not happen (or was consumed): try again.
                    self._phase = 0
                else:
                    self._phase = 3
            else:
                if car.grounded and car.jumps_used == 0:
                    self._phase = 0

        return self._encode(
            drive=drive,
            jump=jump,
            boost=boost,
            flip=flip,
            air_roll=0,
            air_control=0,
        )

    # ------------------------------------------------------------------
    def _choose_target(
        self,
        env: Any,
        ball: tuple[float, float],
        goal: tuple[float, float],
        own_goal: tuple[float, float],
        half: float,
    ) -> tuple[float, float]:
        """Attack the ball, or defend when the ball threatens the own goal."""
        ball_threat = self.attack_dir * (own_goal[0] - ball[0])
        if self.defend and ball_threat < half * 0.9:
            # The ball is between the opponent's goal and its own goal:
            # block the line between the ball and the own goal.
            bx, by = ball
            ox, oy = own_goal
            dx, dy = ox - bx, oy - by
            n = math.hypot(dx, dy) or 1.0
            block = (bx + dx / n * 190.0, by + dy / n * 190.0)
            if abs(block[0]) < half:
                return block
        return ball

    def _flip_for_ball(self, car, ball: tuple[float, float]) -> int:
        dx = ball[0] - car.pos[0]
        dy = ball[1] - car.pos[1]
        fx, fy = car.forward
        ux, uy = car.up
        local_x = dx * fx + dy * fy
        local_y = dx * ux + dy * uy
        return _flip_index_for(local_x, local_y)


class KeeperBot(ChaserBot):
    """A defensive opponent that never leaves its own third."""

    def __init__(self, team: str, attack_dir: float, **kwargs: Any):
        kwargs.setdefault("defend", True)
        kwargs.setdefault("use_boost", True)
        super().__init__(team, attack_dir, **kwargs)

    def _choose_target(self, env, ball, goal, own_goal, half):
        bx, by = ball
        ox, oy = own_goal
        dx, dy = ox - bx, oy - by
        n = math.hypot(dx, dy) or 1.0
        block = (bx + dx / n * 150.0, by + dy / n * 150.0)
        return block


class PolicyOpponent:
    """Self-play opponent: a trained policy plays the other car.

    The opponent observes the match from the *other* seat with the same
    Observation V2 builder, so it sees exactly what the agent would see.
    """

    def __init__(self, policy: Any, normaliser: Any, team: str, rng: Any, greedy: bool = False,
                 decide_every: int = 1):
        self.policy = policy
        self.normaliser = normaliser
        self.team = team
        self.rng = rng
        self.greedy = greedy
        # GSB-TRAINING-V5.md: decide every k steps (the agent's 10 Hz) and
        # build the memory input for a 116-input snapshot
        self.decide_every = max(1, int(decide_every))
        self._step = 0
        self._last = None
        from observations.memory import MEMORY_DIM, MemoryFeatures

        self.memory = MemoryFeatures() if int(getattr(policy, "obs_dim", 0)) == MEMORY_DIM else None

    def reset(self) -> None:
        self._step = 0
        self._last = None
        if self.memory is not None:
            self.memory.reset()

    def act(self, env: Any) -> np.ndarray:
        if self._last is not None and self._step % self.decide_every != 0:
            self._step += 1
            return self._last
        self._step += 1
        obs = env.observation_for(self.team)
        x = self.memory.build(obs) if self.memory is not None else obs
        batch = self.normaliser.normalise(np.asarray(x)[None, :])
        actions, _logp, _ent, _val = self.policy.act(batch, self.rng, greedy=self.greedy)
        if self.memory is not None:
            self.memory.commit(obs, actions[0])
        self._last = actions[0]
        return actions[0]


def make_opponent(kind: str, team: str, attack_dir: float) -> BaseOpponent:
    kind = str(kind).lower()
    if kind in {"none", "idle"}:
        return IdleOpponent(team, attack_dir)
    if kind == "scripted":
        return ScriptedBotV2(team, attack_dir)
    if kind == "chaser_weak":
        return ChaserBot(
            team, attack_dir, skill=0.25, reaction_steps=4, use_boost=False, shoot=False
        )
    if kind == "chaser":
        return ChaserBot(team, attack_dir, skill=0.6, reaction_steps=1, use_boost=True)
    if kind == "chaser_strong":
        return ChaserBot(team, attack_dir, skill=1.0, reaction_steps=0, use_boost=True)
    if kind == "keeper":
        return KeeperBot(team, attack_dir, skill=0.7, reaction_steps=1)
    if kind in {"expert", "game_expert", "game_intermediate", "game_novice"}:   # 2026-12-15
        level = {"expert": "expert", "game_expert": "expert", "game_intermediate": "intermediate",
                 "game_novice": "novice"}[kind]
        return GameBot(team, attack_dir, level=level)
    raise ValueError(f"unknown opponent kind {kind!r}")


OPPONENT_KINDS = (
    "none",
    "scripted",
    "chaser_weak",
    "chaser",
    "chaser_strong",
    "keeper",
)


# ----------------------------------------------------------------------------
# 2026-12-15: the game's own bot brain (RL Sideswipe 1.12.5 native code, Ghidra),
# game-reverse-engineering/EXPERT-BOT-SPEC.md.  A utility AI: per group (stick,
# jump/dodge, boost) every state has a score 0..1 and the highest one acts.
# It drives through the RAW game input (env.raw_control), like the live keys.
# ----------------------------------------------------------------------------
class _BallPredictor:
    """The game's PredictedBallStates: the ball alone in the real arena (walls,
    ceiling, corners) stepped ahead with the same Box2D, 0.1 s steps up to 1 s."""

    STEP_S = 0.1
    HORIZON_S = 1.0

    def __init__(self, env: Any):
        from Box2D import b2World, b2_dynamicBody
        from sideswipe.arena import Arena
        from sideswipe.world import make_circle
        from envs.match_env import BALL, BALL_R

        self.world = b2World(gravity=(0.0, -9.8), doSleep=False)
        Arena(self.world, env.spec, env.arena_chains)
        self.ball = make_circle(self.world, radius_cm=BALL_R, x_cm=0.0, y_cm=BALL_R + 3.0,
                                density=float(BALL["density"]), friction=float(BALL["friction"]),
                                restitution=float(BALL["restitution"]), category="Ball",
                                body_type=b2_dynamicBody, bullet=bool(BALL["bullet"]),
                                gravity_scale=float(BALL["gravity_scale"]))
        self.table: list = []

    def update(self, pos, vel) -> None:
        from Box2D import b2Vec2
        from sideswipe.world import vec_to_m

        self.ball.transform = (vec_to_m(pos[0], pos[1]), 0.0)
        self.ball.linearVelocity = b2Vec2(vel[0] / 100.0, vel[1] / 100.0)
        self.ball.angularVelocity = 0.0
        self.ball.awake = True
        self.table = [(0.0, float(pos[0]), float(pos[1]))]
        n = int(round(self.HORIZON_S / self.STEP_S))
        for k in range(1, n + 1):
            for _ in range(3):                       # 3 x 1/30 s = 0.1 s
                self.world.Step(1.0 / 30.0, 8, 3)
            p = self.ball.position
            self.table.append((k * self.STEP_S, float(p.x) * 100.0, float(p.y) * 100.0))

    def at(self, t: float):
        t = max(0.0, min(self.HORIZON_S, t))
        for (t0, x0, y0), (t1, x1, y1) in zip(self.table, self.table[1:]):
            if t <= t1:
                a = (t - t0) / max(1e-6, t1 - t0)
                return x0 + (x1 - x0) * a, y0 + (y1 - y0) * a
        return self.table[-1][1], self.table[-1][2]


class GameBot(BaseOpponent):
    """Novice / Intermediate / Expert, as the game's BotSettings_RL defines them."""

    raw_input = True

    def __init__(self, team: str, attack_dir: float, level: str = "expert", seed: int = 0, **kw: Any):
        super().__init__(team, attack_dir, **kw)
        self.level = level
        self._seed = int(seed)
        self.reset()

    def reset(self) -> None:
        super().reset()
        self._rng = np.random.default_rng(self._seed + self._steps)
        r = self._rng
        # BotComponent random draws (0x3793574)
        self.kickoff_jump_cm = float(r.uniform(650.0, 850.0))
        self.steer_offset_deg = float(r.uniform(-5.0, 5.0))
        self.jump_durations = [float(r.uniform(0.1, 0.5)) for _ in range(int(r.integers(5, 11)))]
        self._jd_i = 0
        self._jump_left = 0
        self._jump_state = 0          # 0 idle, 1 holding the jump, 2 released, waiting
        self._dodge_hold = 0
        self._boost_t = 0.0
        self._kickoff = True
        self._pred = None

    # ------------------------------------------------------------- helpers
    def _geo(self, env: Any):
        car = env.cars[self.team]
        other = env.cars[env.opponent_team if self.team == env.agent_team else env.agent_team]
        bx, by = env.ball_cm()
        bvx, bvy = env.ball_velocity_cm()
        goal = env.arena.goal_centres[self._opponent_goal_team(env)]
        own = env.arena.goal_centres[self.team]
        return car, other, (float(bx), float(by)), (float(bvx), float(bvy)), goal, own

    @staticmethod
    def _unit(x: float, y: float):
        n = math.hypot(x, y)
        return (x / n, y / n) if n > 1e-9 else (0.0, 0.0)

    @staticmethod
    def _ang(a, b) -> float:
        d = max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1]))
        return math.degrees(math.acos(d))

    @staticmethod
    def _predict(ball, vel, t: float):
        """Ball after t s: gravity 882 cm/s^2, floor bounce (restitution 0.7)."""
        x, y = ball
        vx, vy = vel
        dt = 0.05
        steps = int(max(0.0, t) / dt)
        for _ in range(steps):
            vy -= 882.0 * dt
            x += vx * dt
            y += vy * dt
            if y < 150.0 and vy < 0.0:
                y = 150.0
                vy = -vy * 0.7
        return x, y

    def _steer(self, car, target):
        """unit(target - car) rotated against the sideways drift (L x 90 deg)."""
        dx, dy = self._unit(target[0] - car.pos[0], target[1] - car.pos[1])
        vx, vy = car.vel[0], car.vel[1]
        lat = max(-1.0, min(1.0, (vx * -dy + vy * dx) / 1000.0))
        ang = math.radians(-lat * 90.0)
        c, s = math.cos(ang), math.sin(ang)
        return (dx * c - dy * s, dx * s + dy * c)

    # ---------------------------------------------------------------- tick
    def raw_control_for(self, env: Any) -> dict:
        self._env = env
        self._steps += 1
        car, other, ball, bvel, goal, own = self._geo(env)
        cx, cy = float(car.pos[0]), float(car.pos[1])
        dist = math.hypot(ball[0] - cx, ball[1] - cy)
        to_ball = self._unit(ball[0] - cx, ball[1] - cy)
        to_goal = self._unit(goal[0] - cx, goal[1] - cy)
        onside = self._ang(to_ball, to_goal) <= 90.0
        d_other = math.hypot(ball[0] - other.pos[0], ball[1] - other.pos[1])
        # 0x3790100 / 0x378f898: the game ranks only the bot's OWN TEAM (same team index),
        # so in 1v1 the bot is always the closest.
        closest = True
        if self._kickoff and math.hypot(*bvel) > 50.0:
            self._kickoff = False
        grounded = bool(car.grounded)
        fuel = float(car.boost) / 100.0
        side = -1.0 if self.attack_dir > 0 else 1.0       # toward the own goal along x

        # ---- the game's ball prediction (PredictedBallStates), refreshed every 3 steps
        if self._pred is None:
            self._pred = _BallPredictor(env)
        if (self._steps - 1) % 3 == 0 or not self._pred.table:
            self._pred.update(ball, bvel)

        # ---- stick group: MoveToTarget (0.1) vs SteerToBall (0.5 in the air)
        steer_score = 0.0
        if not grounded and fuel > 0.0:
            ball_above_and_falling = ball[1] > cy and car.vel[1] < 1.0
            steer_score = 0.0 if ball_above_and_falling else 0.5
        if steer_score > 0.1:
            # SteerToBall: aim = prediction after min(d/3000,1) s, 100 cm behind; curved steer + offset
            tx, ty = self._pred.at(min(dist / 3000.0, 1.0))
            tx += side * 100.0
            sx, sy = self._steer(car, (tx, ty))
            a = math.radians(self.steer_offset_deg)
            stick = (sx * math.cos(a) - sy * math.sin(a), sx * math.sin(a) + sy * math.cos(a))
        elif grounded:
            # MoveToTarget: prediction after min(d/1000,1) x 0.5 s, 150 cm behind, 1000 back if not closest
            tx, ty = self._pred.at(min(dist / 1000.0, 1.0) * 0.5)
            tx += side * 150.0
            if not closest:
                tx += side * 1000.0
            # drive along the surface toward the target (0x38cac40); creep at 10 % near the spot
            nx, ny = (float(car.normal[0]), float(car.normal[1])) if hasattr(car, "normal") else (0.0, 1.0)
            tgx, tgy = -ny, nx
            rx, ry = tx - cx, ty - cy
            if tgx * rx + tgy * ry < 0.0:
                tgx, tgy = -tgx, -tgy
            along = abs(tgx * rx + tgy * ry)
            mag = 1.0 if (dist <= 500.0 or along > 100.0) else 0.1
            stick = (tgx * mag, tgy * mag)
        else:
            stick = (0.0, 0.0)                         # MoveToTarget in the air: no stick
        fwd = tuple(car.forward)
        to_own = self._unit(own[0] - cx, own[1] - cy)
        # OpponentBlocking(30 deg): another car within 30 deg of the ball line and nearer than the ball
        ob = self._unit(other.pos[0] - cx, other.pos[1] - cy)
        d_oc = math.hypot(other.pos[0] - cx, other.pos[1] - cy)
        # the blocked test (tail of 0x378f898) also walks teammates only: never in 1v1
        blocked = False

        # ---- boost group (0x379380c / 0x37938f8), DontPress listed first (wins ties)
        boost = False
        if self.level != "novice":
            dont = 1.0 if self._ang(to_own, to_ball) <= 30.0 else 0.1
            if self.level == "intermediate" and dont < 1.0 and fuel <= 0.8:
                dont = 1.0
            if self._boost_t > 0.0:                         # Boost active: 1 - 2 t
                b_score = max(0.0, 1.0 - 2.0 * self._boost_t)
            elif grounded:
                b_score = 1.0 if (not onside and fuel >= 0.25) else 0.0
            else:
                b_score = 0.0 if blocked else 1.0
            boost = b_score > dont and fuel > 0.0
            self._boost_t = self._boost_t + 1.0 / 30.0 if boost else 0.0

        # ---- jump / dodge group (0x3793aac, 0x3793e68); JumpDodge_DontPress = 0.1
        jump = False
        moving_to_goal = (car.vel[0] * to_goal[0] + car.vel[1] * to_goal[1]) > 0.0
        if self._jump_state == 1:                      # holding a jump (<= 0.25 s)
            self._jump_left -= 1
            jump = self._jump_left > 0
            if not jump:
                self._jump_state = 2
        elif self._dodge_hold > 0:
            self._dodge_hold -= 1
            jump = True
        elif grounded:
            self._jump_state = 0
            score = 0.0
            if onside and moving_to_goal:
                bspeed = math.hypot(*bvel)
                if bspeed < 1.0:                       # ball at rest (kickoff)
                    thr = 400.0 if self.level == "novice" else self.kickoff_jump_cm
                    score = 1.0 if dist <= thr else 0.0
                else:
                    skip = False
                    if dist < 500.0:
                        rel = ((car.vel[0] - bvel[0]) * to_ball[0] + (car.vel[1] - bvel[1]) * to_ball[1])
                        skip = abs(rel) < 200.0
                    if not skip and not blocked:
                        if self.level != "novice" and fuel >= 1.0:
                            score = 1.0
                        else:
                            score = 0.5 if dist < 350.0 else 0.0
            if score > 0.1:
                hold = min(self.jump_durations[self._jd_i % len(self.jump_durations)], 0.25)
                self._jd_i += 1
                self._jump_left = max(1, int(round(hold * 30.0)))
                self._jump_state = 1
                jump = True
        elif self.level != "novice" and self._jump_state == 2 and int(car.jumps_used) <= 1 and dist <= 500.0:
            score = 1.0 - min(1.0, self._ang(to_ball, to_goal) / 90.0)
            if score > 0.1:                            # beats JumpDodge_DontPress (0.1)
                self._dodge_hold = 2                   # the dodge uses the current stick
                self._jump_state = 3
                jump = True
        return env.raw_control(float(stick[0]), float(stick[1]), bool(jump), bool(boost),
                               team=self.team, flip_exact=True)

    def act(self, env: Any) -> np.ndarray:   # not used (raw input); keep the interface
        return IDLE_ACTION.copy()
