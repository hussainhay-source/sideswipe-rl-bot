"""Action V2 match environment with real mechanics, shot execution and V2 I/O.

This subclasses the completed V1 :class:`MatchEnv` but replaces only the
vehicle/listener/step path and the observation/reward wiring.  The V1 files are
untouched and remain runnable.

The environment does not secretly move the ball for a shot.  A shot is recorded
only after a Box2D car/ball contact; the optional shot-force impulse is applied
to the ball **after** that contact and is the only extra force in the system.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

import numpy as np

from project_paths import ensure_vendor_on_path

ensure_vendor_on_path()

from Box2D import b2Vec2, b2World, b2_dynamicBody  # noqa: E402
from sideswipe.arena import Arena  # noqa: E402
from sideswipe.world import make_circle, vec_to_m  # noqa: E402

from actions.v2 import ActionV2  # noqa: E402
from envs.match_env import (  # noqa: E402
    BALL,
    BALL_R,
    DT,
    MatchEnv,
    _KICKOFF_Y,
    _OTHER,
    TEAMS,
)
from mechanics.contact import MechanicsContactListener  # noqa: E402
from mechanics.shots import ShotMechanicsLayer  # noqa: E402
from envs.scfield_arena import KICKOFF as SCFIELD_KICKOFF, is_scfield  # noqa: E402
from mechanics.vehicle import MechanicsVehicle  # noqa: E402
from observations.v2 import OBS_V2_DIM, ObservationV2  # noqa: E402
from rewards.v2 import RewardBreakdownV2, RewardV2  # noqa: E402
from state import MatchSnapshotV2, MechanicsSnapshot, ShotSnapshot  # noqa: E402

SHOT_TYPE_NAMES = {"red": "red", "gold": "gold", "purple": "purple"}


def _describe_action(action) -> dict:
    """Describe an action of either space (V2 has six components, V3 four)."""
    values = [int(v) for v in np.asarray(action).reshape(-1)]
    if len(values) == 4:
        from actions.v3 import ActionV3

        return ActionV3.describe(values)
    return ActionV2.describe(action)


class ActionV2Env(MatchEnv):
    """A 1v1 match using Action V2, Observation V2 and Reward V2.

    Parameters
    ----------
    opponent:
        ``"none"``/``"idle"`` (no opponent), ``"scripted"`` (the V2 port of
        the vendored ScriptedBot), ``"chaser"`` / ``"chaser_weak"`` /
        ``"chaser_strong"`` (heuristic opponents of different skill) or
        ``"keeper"`` (a defensive opponent).
    opponent_policy:
        Optional callable ``act(env) -> Action V2`` used for self-play.  It
        must return a six component integer action for the *opponent* car.
    """

    def __init__(
        self,
        *args: Any,
        observation_builder: Any = None,
        reward_fn: Any = None,
        opponent: str = "none",
        opponent_policy: Optional[Callable[[Any], Any]] = None,
        **kwargs: Any,
    ):
        # The parent only accepts 'scripted'/'none'/'idle'; the richer opponent
        # set is wired up here.
        super().__init__(*args, opponent="none", **kwargs)
        self.action_space = ActionV2.space()
        self.observation_builder = observation_builder or ObservationV2()
        self.reward_fn = reward_fn or RewardV2()
        self.observation_space = type(self.observation_space)(
            -10.0, 10.0, shape=(OBS_V2_DIM,), dtype=np.float32
        )
        self.dt_s = DT

        self.opponent_kind = str(opponent).lower()
        self._opponent_policy_v2 = opponent_policy
        self._opponent_bot_v2 = None
        if opponent_policy is not None:
            self.opponent_kind = "policy"
        elif self.opponent_kind in {
            "chaser",
            "chaser_weak",
            "chaser_strong",
            "keeper",
            "scripted",
            "expert", "game_expert", "game_intermediate", "game_novice",
        }:
            from training.opponents import make_opponent

            self._opponent_bot_v2 = make_opponent(
                self.opponent_kind, self.opponent_team, self.attack_dir
            )

        self.shot_layer = ShotMechanicsLayer(ball_radius_cm=BALL_R)
        # 2026-12-15: the game's own rules (mechanics/game_rules.py); off = before
        self.game_rules = False
        self._last_shot_results: list[Any] = []
        self._last_contacts: list[Any] = []
        self._prev_jump = {team: False for team in TEAMS}

        # Shot bookkeeping that the observation and the reward can read.
        self._last_shot_type = "none"
        self._last_shot_executed = False
        self._last_shot_success = False
        self._last_shot_aimed_at_goal = False
        self._last_shot_step = -1
        self._last_shot_failure_reason = ""
        self._shots_executed = 0
        self._shots_by_type = {"red": 0, "gold": 0, "purple": 0}
        self._last_contact_zone = "none"
        self._last_contact_team: str | None = None
        self._opponent_shots_executed = 0

    # ------------------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        # Deliberately mirror MatchEnv.reset but construct MechanicsVehicle.
        # Calling super().reset() would create and bind V1 TeamVehicles first.
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        elif not hasattr(self, "_rng"):
            self._rng = np.random.default_rng()

        self.world = b2World(gravity=(0.0, -9.8), doSleep=True)
        self.listener = MechanicsContactListener()
        self.world.contactListener = self.listener
        self.arena = Arena(self.world, self.spec, self.arena_chains)

        if is_scfield(self.spec):
            ball_x, car_x = self._scfield_kickoff()
        else:
            jitter = float(self._rng.uniform(-self.kickoff_jitter, self.kickoff_jitter))
            ball_x = jitter * 0.25
            car_x = {"blue": -self.half_width * 0.55, "orange": self.half_width * 0.55}
        self.ball = make_circle(
            self.world,
            radius_cm=BALL_R,
            x_cm=ball_x,
            y_cm=BALL_R + 3.0,
            density=float(BALL["density"]),
            friction=float(BALL["friction"]),
            restitution=float(BALL["restitution"]),
            category="Ball",
            body_type=b2_dynamicBody,
            bullet=bool(BALL["bullet"]),
            gravity_scale=float(BALL["gravity_scale"]),
        )
        self.cars = {
            "blue": MechanicsVehicle(
                self.world,
                car_x["blue"],
                _KICKOFF_Y,
                0.0,
                team="blue",
                arena=self.spec,
            ),
            "orange": MechanicsVehicle(
                self.world,
                car_x["orange"],
                _KICKOFF_Y,
                math.pi,
                team="orange",
                arena=self.spec,
            ),
        }
        self.listener.bind(self.ball, self.cars)
        if self.game_rules:
            from dataclasses import replace as _dc_replace

            from mechanics.game_rules import BOOST_BURN, BOOST_REGEN, GameShotLayer

            self.shot_layer = GameShotLayer(ball_radius_cm=BALL_R)
            for _car in self.cars.values():
                _car.params = _dc_replace(_car.params, boost_consumption=BOOST_BURN, boost_regen=BOOST_REGEN)
        else:
            self.shot_layer = ShotMechanicsLayer(ball_radius_cm=BALL_R)
        # Per-episode seed of the cars' own deterministic draws (the dodge
        # pre-hold rule, mechanics/vehicle.py).  Peeked from the episode RNG
        # state without consuming it, so every other random draw is unchanged.
        try:
            base = int(self._rng.bit_generator.state["state"]["state"]) & 0xFFFFFFFF
        except Exception:  # pragma: no cover - non-PCG64 generators
            base = 0
        for k, team in enumerate(TEAMS):
            self.cars[team].mech_seed = base * 2 + k
            self.cars[team]._draws = 0

        self.steps = 0
        self.score = {"blue": 0, "orange": 0}
        self._terminated = False
        self._truncated = False
        self._outcome = "ongoing"
        self._own_goal = False
        self._last_goal = None
        self._last_reward = RewardBreakdownV2()
        self._prev_jump = {team: False for team in TEAMS}
        self._last_shot_results = []
        self._last_contacts = []
        self._last_shot_type = "none"
        self._last_shot_executed = False
        self._last_shot_success = False
        self._last_shot_aimed_at_goal = False
        self._last_shot_step = -1
        self._last_shot_failure_reason = ""
        self._shots_executed = 0
        self._shots_by_type = {"red": 0, "gold": 0, "purple": 0}
        self._last_contact_zone = "none"
        self._last_contact_team = None
        self._opponent_shots_executed = 0
        self.reward_fn.reset(
            agent_team=self.agent_team,
            opponent_team=self.opponent_team,
            attack_dir=self.attack_dir,
            half_width_cm=self.half_width,
        )
        if self._opponent_bot_v2 is not None:
            self._opponent_bot_v2.reset()
        return self._obs(), {
            "arena": self.arena_key,
            "agent_team": self.agent_team,
            "opponent_team": self.opponent_team,
            "raw_state_schema": "gsb.raw_state.v2",
            "action_space": "MultiDiscrete([3,2,2,9,3,3])",
            "action_count": ActionV2.action_count,
            "observation_dim": OBS_V2_DIM,
            "opponent_kind": self.opponent_kind,
        }

    # ------------------------------------------------------------------
    def _opponent_control(self) -> dict[str, Any]:
        if self._opponent_policy_v2 is not None:
            policy = self._opponent_policy_v2
            action = policy.act(self) if hasattr(policy, "act") else policy(self)
        elif self._opponent_bot_v2 is not None:
            action = self._opponent_bot_v2.act(self)
        else:
            return {
                "move": 0.0,
                "jump": False,
                "boost": False,
                "flip_dir": (0.0, 0.0),
                "flip_index": 0,
                "air_roll": 0.0,
                "air_control": 0.0,
            }
        action = np.asarray(action, dtype=np.int64).reshape(-1)
        if action.shape[0] != 6:
            raise ValueError("an opponent action must have six components")
        return ActionV2.to_control(action)

    def _scfield_kickoff(self) -> tuple[float, dict[str, float]]:
        """The measured S.C. Field kickoff (envs/scfield_arena.KickoffLayout).

        The ball rests ~98 cm toward the goal the AGENT attacks (measured with
        the own goal on the right; expressed in the agent's frame so both team
        colours see the same layout).  The near or far layout is drawn at
        random; distances are measured from the ball.  The opponent's far
        spawn is an assumption (mirror of the agent) - see KickoffLayout.
        """
        k = SCFIELD_KICKOFF
        jitter = float(self._rng.uniform(-self.kickoff_jitter, self.kickoff_jitter))
        ball_x = self.attack_dir * k.ball_offset_toward_attacked_goal_cm + jitter * 0.25
        far = bool(self._rng.random() < k.far_probability)
        agent_d = k.agent_far_cm if far else k.agent_near_cm
        opp_d = k.opponent_far_cm if far else k.opponent_near_cm
        # the agent starts on its own side (opposite the attack direction)
        car_x = {
            self.agent_team: ball_x - self.attack_dir * agent_d,
            self.opponent_team: ball_x + self.attack_dir * opp_d,
        }
        self.kickoff_layout = {
            "layout": "far" if far else "near",
            "ball_x_cm": ball_x,
            "car_x_cm": dict(car_x),
            "opponent_spawn_is_assumption": bool(far and k.opponent_far_is_assumption),
        }
        return ball_x, car_x

    def _reset_positions(self) -> None:
        super()._reset_positions()
        if is_scfield(self.spec) and self.ball is not None:
            ball_x, car_x = self._scfield_kickoff()
            self.ball.transform = (vec_to_m(ball_x, BALL_R + 3.0), 0.0)
            self.ball.linearVelocity = b2Vec2(0.0, 0.0)
            self.ball.angularVelocity = 0.0
            self.cars["blue"].reset(car_x["blue"], _KICKOFF_Y, 0.0)
            self.cars["orange"].reset(car_x["orange"], _KICKOFF_Y, math.pi)
        if hasattr(self, "shot_layer"):
            self.shot_layer.reset()
        self._last_shot_type = "none"
        self._last_shot_executed = False
        self._last_shot_success = False
        self._last_shot_aimed_at_goal = False
        self._last_shot_failure_reason = ""
        self._last_contact_zone = "none"
        self._last_contact_team = None
        if self._opponent_bot_v2 is not None:
            self._opponent_bot_v2.reset()

    def set_game_rules(self, on: bool = True) -> None:
        """Use the game's extracted rules (mechanics/game_rules.py) from the next reset."""
        self.game_rules = bool(on)

    # ------------------------------------------------------------------
    def _control_for(self, action) -> dict[str, Any]:
        """The control dictionary for the agent.

        The default is the plain Action V2 conversion.  The Training V2
        environment overrides it to route the action through the live
        control bridge, so the training dynamics contain the real control
        degradation.  The override is the only difference, the behaviour of
        this method is unchanged.
        """
        return ActionV2.to_control(action)

    # ------------------------------------------------------------------
    def _physics_step(self, action) -> tuple[float, bool, bool, dict[str, Any]]:
        if self.world is None or self.ball is None or self.arena is None:
            raise RuntimeError("ActionV2Env.reset() must be called before step()")
        if self.listener is None:
            raise RuntimeError("contact listener is not attached")

        self.steps += 1
        agent_control = self._control_for(action)
        opponent_control = self._opponent_control()
        controls = {
            self.agent_team: agent_control,
            self.opponent_team: opponent_control,
        }
        ball_velocity_before = self.ball_velocity_cm()
        self.listener.begin_step()
        self._last_shot_results = []

        agent_jump_pressed = False
        if self.game_rules:
            for team in TEAMS:
                controls[team] = self.shot_layer.filter_control(self.cars[team], controls[team],
                                                                self._prev_jump[team])
            agent_control = controls[self.agent_team]
        for team in TEAMS:
            car = self.cars[team]
            control = controls[team]
            jump_pressed = bool(control.get("jump")) and not self._prev_jump[team]
            self._prev_jump[team] = bool(control.get("jump"))
            if team == self.agent_team:
                agent_jump_pressed = jump_pressed
            car.pre_step(DT, control)
            self.shot_layer.before_step(car, control, self.ball, self.steps)

        self.world.Step(DT, 8, 3)
        for team in TEAMS:
            self.cars[team].post_step(DT)

        contacts = self.listener.contacts_this_step()
        self._last_contacts = contacts
        bc = self.ball_cm()
        for team in TEAMS:
            car = self.cars[team]
            team_contacts = [c for c in contacts if c.team == team]
            if team_contacts:
                car.observe_ball_contact(
                    bc, BALL_R, team_contacts[0].point, self.steps
                )
                contact_point = self.shot_layer.usable_contact_point(team_contacts[0])
                self._last_contact_zone = self._zone_of(car, contact_point)
                self._last_contact_team = team
            for result in self.shot_layer.after_step(car, contacts, self.ball, self.steps):
                self._last_shot_results.append(result)

        # The shot impulse is applied inside the shot layer, so the speed caps
        # run afterwards and the recorded numbers describe the final state.
        self._apply_ball_limits()
        self.shot_layer.refresh_after_caps(self.ball, self._last_shot_results)

        self._record_shot_events()

        goal_team = self.arena.ball_in_goal(*self.ball_cm())
        touches = tuple(sorted({c.team for c in self.listener.new_contacts}))
        reward_parts = self.reward_fn.compute(
            self,
            touches=touches,
            goal_team=goal_team,
            ball_velocity_before=ball_velocity_before,
            control=agent_control,
            jump_pressed=agent_jump_pressed,
            shot_events=self._last_shot_results,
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
            "action_v2": _describe_action(action),
            "shot_events": [r.as_dict() for r in self._last_shot_results],
            "shot_state": self.shot_state(),
            "mechanics": {
                team: {
                    "jumps_used": int(self.cars[team].jumps_used),
                    "air_time_s": float(self.cars[team].air_time),
                    "jump_thrust_s": float(self.cars[team].jump_thrust),
                    "dodge_timer_s": float(self.cars[team].dodge_timer),
                    "air_roll_time_s": float(self.cars[team].air_roll_time),
                    "air_control_time_s": float(self.cars[team].air_control_time),
                    "flip_resets": int(self.cars[team].flip_reset_count),
                    "stalls": int(self.cars[team].stall_count),
                    "recovery_landings": int(self.cars[team].recovery_landings),
                    "rejected_jumps": int(self.cars[team].rejected_jump_count),
                    "rejected_boosts": int(self.cars[team].rejected_boost_count),
                    "body_angle_rad": float(self.cars[team].angle),
                    "logical_angle_rad": float(self.cars[team].logical_angle),
                    "grounded": bool(self.cars[team].grounded),
                    "normal": list(self.cars[team].normal),
                }
                for team in TEAMS
            },
        }
        return float(reward_parts.total), bool(self._terminated), bool(self._truncated), info

    # ------------------------------------------------------------------
    def _zone_of(self, car: Any, point: tuple[float, float]) -> str:
        dx = point[0] - car.to_cm()[0]
        dy = point[1] - car.to_cm()[1]
        fx, fy = car.forward
        ux, uy = car.up
        lx = dx * fx + dy * fy
        ly = dx * ux + dy * uy
        half = float(car.half_len)
        top = float(car.top)
        bottom = float(car.bottom)
        if lx >= half * 0.45 and abs(ly) <= top + 60.0:
            return "nose"
        if lx <= -half * 0.45 and abs(ly) <= top + 60.0:
            return "rear"
        if ly <= -bottom * 0.15 and abs(lx) <= half + 15.0:
            return "wheels"
        if ly >= top * 0.35 and abs(lx) <= half + 15.0:
            return "roof"
        return "side"

    def _record_shot_events(self) -> None:
        if not self._last_shot_results:
            return
        result = self._last_shot_results[-1]
        data = result.as_dict()
        # The shot layer reports both cars; the agent-facing counters only
        # follow the agent's own shots.
        if str(data.get("team")) != self.agent_team:
            self._opponent_shots_executed += 1
            return
        self._last_shot_type = data.get("shot_type", "none")
        self._last_shot_executed = bool(data.get("executed"))
        self._last_shot_success = bool(data.get("success"))
        self._last_shot_step = int(data.get("activation_step", self.steps))
        reasons = data.get("reasons") or []
        self._last_shot_failure_reason = "" if self._last_shot_success else "; ".join(reasons)
        if self._last_shot_executed:
            self._shots_executed += 1
            key = data.get("shot_type", "none")
            if key in self._shots_by_type:
                self._shots_by_type[key] += 1
        # Was the shot aimed at the opponent goal?
        goal_x, goal_y = self.arena.goal_centres[self.opponent_team]
        bx, by = self.ball_cm()
        vx, vy = self.ball_velocity_cm()
        gx, gy = goal_x - bx, goal_y - by
        n = math.hypot(gx, gy)
        if n > 1e-9 and self._last_shot_executed:
            speed = math.hypot(vx, vy)
            alignment = (vx * gx + vy * gy) / (n * speed) if speed > 1e-9 else 0.0
            self._last_shot_aimed_at_goal = alignment > 0.35
        else:
            self._last_shot_aimed_at_goal = False

    def shot_state(self) -> dict[str, Any]:
        return {
            "last_shot_type": self._last_shot_type,
            "last_shot_executed": self._last_shot_executed,
            "last_shot_success": self._last_shot_success,
            "last_shot_aimed_at_goal": self._last_shot_aimed_at_goal,
            "last_shot_step": self._last_shot_step,
            "last_shot_failure_reason": self._last_shot_failure_reason,
            "shots_executed": self._shots_executed,
            "shots_by_type": dict(self._shots_by_type),
            "last_contact_zone": self._last_contact_zone,
            "last_contact_team": self._last_contact_team,
            "opponent_shots_executed": self._opponent_shots_executed,
        }

    # ------------------------------------------------------------------
    def _mechanics_snapshot(self, team: str) -> MechanicsSnapshot:
        car = self.cars[team]
        return MechanicsSnapshot(
            jumps_used=int(car.jumps_used),
            flip_available=bool(car.flip_available),
            dodge_timer_s=float(car.dodge_timer),
            air_roll_time_s=float(car.air_roll_time),
            air_control_time_s=float(car.air_control_time),
            stall_count=int(car.stall_count),
            flip_reset_count=int(car.flip_reset_count),
            recovery_landings=int(car.recovery_landings),
            rejected_jump_count=int(car.rejected_jump_count),
            rejected_boost_count=int(car.rejected_boost_count),
            air_time_s=float(car.air_time),
            jump_thrust_s=float(car.jump_thrust),
            boost_fuel=float(car.boost),
            grounded=bool(car.grounded),
        )

    def snapshot_v2(self) -> MatchSnapshotV2:
        """A V2 snapshot: the V1 snapshot plus mechanic and shot state."""
        if self.world is None or self.ball is None or self.arena is None:
            raise RuntimeError("ActionV2Env.reset() must be called before snapshot_v2()")
        shot = ShotSnapshot(
            last_shot_type=self._last_shot_type,
            last_shot_executed=self._last_shot_executed,
            last_shot_success=self._last_shot_success,
            last_shot_aimed_at_goal=self._last_shot_aimed_at_goal,
            last_shot_step=self._last_shot_step,
            last_shot_failure_reason=self._last_shot_failure_reason,
            shots_executed=self._shots_executed,
            shots_by_type=dict(self._shots_by_type),
            last_contact_zone=self._last_contact_zone,
            last_contact_team=self._last_contact_team,
        )
        return MatchSnapshotV2(
            base=super().snapshot(),
            mechanics={team: self._mechanics_snapshot(team) for team in TEAMS},
            shot=shot,
        )

    def _obs(self) -> np.ndarray:
        return self.observation_builder.build(self.snapshot_v2())

    def observation_for(self, team: str) -> np.ndarray:
        """Build the observation of one team (used by self-play opponents)."""
        return self.observation_builder.build(self.snapshot_v2(), team=team)
