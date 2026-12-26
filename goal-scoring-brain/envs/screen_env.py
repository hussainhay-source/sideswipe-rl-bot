"""The Training V2 environment: the simulator *is* the game.

The environment differs from :class:`~envs.action_v2_env.ActionV2Env` in two
places, and both of them are the point of Training V2:

1. **The observation is not the simulator's state.**  The true state is
   rendered into a synthetic screen (see :mod:`observations.screen`) and the
   **live Vision Bridge** turns those pixels into the observation.  The
   policy therefore sees exactly what it will see in the real game: pixel
   quantisation, a drifting scale, a panning camera, a noisy heading and the
   shadow mechanics.

2. **The action is not applied directly.**  The action goes through the
   **live Action Bridge**, so the four-way stick quantisation, the heading
   error and the "the stick carries the dodge direction on a jump edge" rule
   are part of the training dynamics.

Nothing else changes: the physics, the opponents, the arena and the reward
mechanics are the ones of Action V2, except for the reward function, which
defaults to :class:`~rewards.v3.RewardV3`.

The environment therefore answers a very concrete question: *what would the
policy have learned if it had been trained on what the Vision Bridge
delivers?*
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from actions.v3 import ActionV3
from envs.action_v2_env import ActionV2Env
from live.bridge import ActionBridge, ObservationBridge
from observations.screen import ScreenCamera, ScreenProjector
from observations.v3 import OBS_V3_DIM, ObservationV3
from envs.scfield_arena import is_scfield
from rewards.v3 import RewardV3


class ScreenEnv(ActionV2Env):
    """Action V2 physics, V3 actions, and a screen-aligned observation."""

    def __init__(
        self,
        *args: Any,
        camera: ScreenCamera | None = None,
        observation_builder: Any = None,
        reward_fn: Any = None,
        opponent: str = "none",
        opponent_policy: Optional[Callable[[Any], Any]] = None,
        **kwargs: Any,
    ):
        super().__init__(
            *args,
            observation_builder=observation_builder or ObservationV3(),
            reward_fn=reward_fn or RewardV3(),
            opponent=opponent,
            opponent_policy=opponent_policy,
            **kwargs,
        )
        self.action_space = ActionV3.space()
        self.observation_space = type(self.observation_space)(
            -10.0, 10.0, shape=(OBS_V3_DIM,), dtype=np.float32
        )
        self.camera = camera or ScreenCamera()
        self.projector = ScreenProjector(self.camera)
        # The observation field is explicit: S.C. Field observes its elevated
        # goal; every other arena keeps the legacy contract of the existing
        # checkpoints (ObservationBridge.FIELD_LEGACY), unchanged.
        self.bridge_field = self.spec if is_scfield(self.spec) else ObservationBridge.FIELD_LEGACY
        self.bridge = ObservationBridge(self.agent_team, field=self.bridge_field)
        self.action_bridge = ActionBridge(self.agent_team)
        self._opponent_bridge: ActionBridge | None = None
        self._opponent_observation_bridge: ObservationBridge | None = None
        self.observation_v3 = ObservationV3()
        self._heading_rad = 0.0
        self._jump_held = False
        self._boost_held = False
        self._screen_frames = 0

    # ------------------------------------------------------------------
    def set_heading_mode(self, mode: str) -> None:
        """Select the bridges' heading estimate (ObservationBridge.HEADING_MODES)."""
        if mode not in ObservationBridge.HEADING_MODES:
            raise ValueError(f"unknown heading_mode {mode!r}")
        self.heading_mode = mode
        self.bridge.heading_mode = mode
        if self._opponent_observation_bridge is not None:
            self._opponent_observation_bridge.heading_mode = mode

    def set_velocity_mode(self, mode: str) -> None:
        """Select the bridges' velocity estimate (ObservationBridge.VELOCITY_MODES)."""
        if mode not in ObservationBridge.VELOCITY_MODES:
            raise ValueError(f"unknown velocity_mode {mode!r}")
        self.velocity_mode = mode
        self.bridge.velocity_mode = mode
        if self._opponent_observation_bridge is not None:
            self._opponent_observation_bridge.velocity_mode = mode

    #: Random start states (GSB-TRAINING-V3.md): the share of episodes that
    #: start from a sampled game situation instead of the kickoff.  0 = off
    #: (every episode is a kickoff, as before).  Scenario shares: defence
    #: (ball in the agent's half, opponent behind it attacking), open play,
    #: ball in the air.
    random_start_prob: float = 0.0
    #: GSB-TRAINING-V5.md: reflect the sim-blue seat (observation + dodge)
    #: so both seats are the same game (observations/mirror.py)
    mirror_blue: bool = False
    RANDOM_START_SCENARIOS = (("defence", 0.45), ("open", 0.35), ("aerial", 0.20))

    #: GSB-TRAINING-V4.md: after a non-final goal the match restarts from a
    #: sampled situation (same probability as the episode start) instead of
    #: the kickoff, so long episodes keep the situation mix.
    random_restart_after_goal: bool = False

    def _reset_positions(self) -> None:
        super()._reset_positions()
        if (self.random_restart_after_goal and self.random_start_prob > 0.0
                and getattr(self, "ball", None) is not None
                and float(self._rng.random()) < self.random_start_prob):
            self._place_random_start()

    #: GSB-DRILLS.md: the situation mix.  None = RANDOM_START_SCENARIOS (the
    #: mix of before, bit-identical).  A tuple of (name, weight) may add the
    #: drills of DRILL_SCENARIOS, whose balls come from the checked table
    #: training/drills/scfield_drills.json (scripts/build_drill_table.py).
    start_scenarios: Optional[tuple] = None
    DRILL_SCENARIOS = ("save_air", "save_ramp", "attack_high", "attack_ramp")
    #: save drills: P(agent starts in the own goal), P(under it); the rest upfield
    DRILL_SAVE_PLACEMENT = {"save_air": (0.6, 0.3), "save_ramp": (0.2, 0.5)}

    def set_start_scenarios(self, scenarios: Any) -> None:
        """Select the situation mix: None (default) or {name: weight}."""
        if not scenarios:
            self.start_scenarios = None
            return
        known = {n for n, _ in self.RANDOM_START_SCENARIOS} | set(self.DRILL_SCENARIOS)
        items = tuple((str(k), float(v)) for k, v in dict(scenarios).items())
        for name, weight in items:
            if name not in known:
                raise ValueError(f"unknown start scenario {name!r}")
            if weight < 0.0:
                raise ValueError(f"start scenario weight must be >= 0, got {weight!r}")
        if sum(w for _, w in items) <= 0.0:
            raise ValueError("start scenario weights must not all be 0")
        if any(n in self.DRILL_SCENARIOS for n, _ in items):
            load_drill_table()  # fail at build time, not in the middle of training
        self.start_scenarios = items

    #: GSB-GROUND-LINE.md: the bridge takes the ground line from fixed world
    #: objects, as the live S.C. Field calibration does, instead of the mode of
    #: the car's lower edge (which reads a car in the elevated goal as a car on
    #: the floor).  False = before.
    absolute_ground: bool = False

    #: GSB-SKILLS-SCHOOL.md: the skills school (short drill episodes of the
    #: original game, envs/skills_school.py).  None = before (no draw is made).
    school: Optional[dict] = None
    school_state: Optional[dict] = None

    def set_school(self, school: Any) -> None:
        from envs.skills_school import normalise_school

        self.school = normalise_school(school)
        if self.school and self.school["drill_prob"] > 0.0 and self.school["weights"].get("school_save", 0.0) + \
                self.school["weights"].get("school_save_counter", 0.0) > 0.0:
            load_drill_table()  # fail at build time, not in the middle of training

    def set_absolute_ground(self, on: bool) -> None:
        self.absolute_ground = bool(on)
        self.projector.absolute_ground = bool(on)

    def set_random_start(self, prob: float) -> None:
        if not 0.0 <= float(prob) <= 1.0:
            raise ValueError(f"random_start_prob must be in [0, 1], got {prob!r}")
        self.random_start_prob = float(prob)

    def _place_random_start(self) -> str:
        """Place ball and cars in a sampled situation (agent frame: u grows
        toward the goal the agent attacks).  Returns the scenario name."""
        from Box2D import b2Vec2
        from sideswipe.world import to_m, vec_to_m

        from envs.action_v2_env import BALL_R, _KICKOFF_Y

        rng = self._rng
        a = float(self.attack_dir)
        w = float(self.half_width)
        top = float(self.spec.ceiling_cm) - 250.0
        mix = self.start_scenarios or self.RANDOM_START_SCENARIOS
        names = [n for n, _ in mix]
        probs = np.array([p for _, p in mix], dtype=float)
        scenario = names[int(rng.choice(len(names), p=probs / probs.sum()))]
        if scenario in self.DRILL_SCENARIOS:
            self._place_drill(scenario)
            self.random_start_scenario = scenario
            return scenario
        if scenario == "defence":
            bu = rng.uniform(-0.88, -0.1) * w
            by = rng.uniform(BALL_R, 650.0)
            bvu = rng.uniform(-1600.0, 300.0)
            bvy = rng.uniform(-300.0, 700.0)
            ou = min(0.9 * w, bu + rng.uniform(250.0, 1300.0))
        elif scenario == "open":
            bu = rng.uniform(-0.85, 0.85) * w
            by = rng.uniform(BALL_R, 900.0)
            bvu = rng.uniform(-1300.0, 1300.0)
            bvy = rng.uniform(-300.0, 800.0)
            ou = rng.uniform(-0.9, 0.9) * w
        else:  # aerial
            bu = rng.uniform(-0.7, 0.7) * w
            by = rng.uniform(500.0, min(1500.0, top))
            bvu = rng.uniform(-900.0, 900.0)
            bvy = rng.uniform(-300.0, 900.0)
            ou = rng.uniform(-0.9, 0.9) * w
        by = min(by, top)
        # the agent anywhere on the field, never inside the ball
        for _ in range(20):
            au = rng.uniform(-0.92, 0.75) * w
            if by > 400.0 or abs(au - bu) > 380.0:
                break
        if by <= 400.0 and abs(ou - bu) < 380.0:
            ou = bu + (380.0 if ou >= bu else -380.0)
            ou = max(-0.92 * w, min(0.92 * w, ou))
        self.ball.transform = (vec_to_m(a * bu, by), 0.0)
        self.ball.linearVelocity = b2Vec2(to_m(a * bvu), to_m(bvy))
        self.ball.angularVelocity = 0.0
        self.ball.awake = True
        for team, u in ((self.agent_team, au), (self.opponent_team, ou)):
            car = self.cars[team]
            angle = 0.0 if team == "blue" else math.pi
            vx = float(rng.uniform(-900.0, 900.0))
            car.set_pose(a * u, _KICKOFF_Y, angle, vx, 0.0, 0.0, jumps_used=0, grounded=True)
            # the game has no reverse gear: a moving car faces its motion
            # (GSB-SIM-MATCH-GAME.md); the roof stays up (a yaw turn)
            if vx * car.facing < 0.0:
                car.facing = -car.facing
        self.random_start_scenario = scenario
        return scenario

    def _place_drill(self, scenario: str) -> None:
        """A drill start (GSB-DRILLS.md), in the agent frame (own goal at u = -a).

        The ball state is a row of the checked table (it really reaches the
        own goal / really climbs the corner - see scripts/build_drill_table.py);
        only the cars are placed here:

        * save drills - the agent IN its goal (on the goal floor), UNDER it
          (the floor before the corner) or UPFIELD coming back; the opponent
          follows the ball up as the attacker, or is far away;
        * attack drills - the agent behind the ball driving at the opponent
          goal; the opponent in its goal or in front of it.
        """
        from Box2D import b2Vec2
        from sideswipe.world import to_m, vec_to_m

        from envs.action_v2_env import _KICKOFF_Y

        rng = self._rng
        d = float(self.attack_dir)
        a = float(self.half_width)
        b = float(self.spec.goal_back_cm)
        floor_r = float(getattr(self.spec, "floor_corner_radius_cm", 0.0))
        goal_floor = float(getattr(self.spec, "goal_floor_cm", 0.0))
        rows = load_drill_table()["drills"][scenario]
        if scenario == "save_ramp" and float(rng.random()) < 0.5:
            # half of the corner balls are the ones that drop in by themselves
            rows = [r for r in rows if r[6]] or rows
        bu, by, bvu, bvy = (float(v) for v in rows[int(rng.integers(len(rows)))][:4])
        in_goal_y = goal_floor + _KICKOFF_Y
        flat = a - floor_r - 20.0          # the flat floor ends where the corner starts

        def clear_of_ball(u: float, y: float) -> float:
            if abs(y - by) < 400.0 and abs(u - bu) < 380.0:
                u = bu + (380.0 if u >= bu else -380.0)
            return u

        if scenario.startswith("save"):
            # where the agent starts: a high shot is mostly saved from IN the
            # goal; a ball climbing the corner mostly with the car UNDER the goal
            in_goal, under = self.DRILL_SAVE_PLACEMENT[scenario]
            where = float(rng.random())
            if where < in_goal:   # in the own goal
                au, ay, avu = -rng.uniform(a + 95.0, b - 95.0), in_goal_y, rng.uniform(0.0, 300.0)
            elif where < in_goal + under:   # under the own goal, before the corner
                au, ay, avu = -rng.uniform(flat - 900.0, flat), _KICKOFF_Y, rng.uniform(-900.0, 900.0)
            else:                # upfield, coming back
                au, ay, avu = rng.uniform(-flat + 900.0, 0.6 * a), _KICKOFF_Y, rng.uniform(-1500.0, 300.0)
            if float(rng.random()) < 0.7:   # the attacker follows the ball up
                ou = min(0.92 * a, bu + rng.uniform(400.0, 1400.0))
                ovu = rng.uniform(-1500.0, 0.0)
            else:
                ou, ovu = rng.uniform(0.3, 0.9) * a, rng.uniform(-600.0, 600.0)
            oy = _KICKOFF_Y
        else:
            au = max(-0.92 * a, bu - rng.uniform(300.0, 1500.0))
            ay, avu = _KICKOFF_Y, rng.uniform(0.0, 1500.0)
            if float(rng.random()) < 0.5:   # the opponent keeps its goal
                ou, oy, ovu = rng.uniform(a + 95.0, b - 95.0), in_goal_y, rng.uniform(-300.0, 0.0)
            else:
                ou, oy, ovu = rng.uniform(0.5 * a, flat), _KICKOFF_Y, rng.uniform(-600.0, 600.0)
        au = clear_of_ball(float(au), float(ay))
        ou = clear_of_ball(float(ou), float(oy))
        if ay == _KICKOFF_Y:
            au = max(-flat, min(flat, au))
        if oy == _KICKOFF_Y:
            ou = max(-flat, min(flat, ou))
        self.ball.transform = (vec_to_m(d * bu, by), 0.0)
        self.ball.linearVelocity = b2Vec2(to_m(d * bvu), to_m(bvy))
        self.ball.angularVelocity = 0.0
        self.ball.awake = True
        for team, u, y, vu in ((self.agent_team, au, ay, avu), (self.opponent_team, ou, oy, ovu)):
            car = self.cars[team]
            angle = 0.0 if team == "blue" else math.pi
            vx = d * float(vu)
            car.set_pose(d * float(u), float(y), angle, vx, 0.0, 0.0, jumps_used=0, grounded=True)
            # no reverse gear: a moving car faces its motion (a car in a goal
            # moves toward the field, so it faces the field)
            if vx * car.facing < 0.0:
                car.facing = -car.facing

    # ------------------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        self._kickoff_rush = None
        self.projector.reset()
        if self.mirror_blue:
            self.bridge.default_heading = math.pi if self.agent_team == "blue" else 0.0
        self.bridge.reset()
        self.action_bridge.reset()
        self._heading_rad = 0.0
        self._jump_held = False
        self._boost_held = False
        self._scripted_bridge = None  # a fresh game-input bridge for a scripted opponent
        self._opponent_heading_rad = None
        self._opp_jump_held = False
        self._opp_boost_held = False
        self._screen_frames = 0
        obs, info = super().reset(seed=seed, options=options)
        self.random_start_scenario = "kickoff"
        self.school_state = None
        drill = None
        if self.school is not None:   # GSB-SKILLS-SCHOOL.md (no draw at all when off)
            from envs import skills_school

            drill = skills_school.choose(self)
        if drill is not None:
            skills_school.start(self, *drill)
            self.random_start_scenario = drill[0]
            self.projector.reset()
            self.bridge.reset()
            if self._opponent_observation_bridge is not None:
                self._opponent_observation_bridge.reset()
            self._screen_frames = 0
            obs = self._obs()
            info["school"] = {"drill": drill[0], "level": drill[1]}
        elif self.random_start_prob > 0.0 and float(self._rng.random()) < self.random_start_prob:
            self._place_random_start()
            # the bridges must not carry the kickoff frame into the new state
            self.projector.reset()
            self.bridge.reset()
            if self._opponent_observation_bridge is not None:
                self._opponent_observation_bridge.reset()
            self._screen_frames = 0
            obs = self._obs()
        info["start_scenario"] = self.random_start_scenario
        info["observation_dim"] = OBS_V3_DIM
        info["action_space"] = f"MultiDiscrete({list(ActionV3.n_vec)})"
        info["action_count"] = ActionV3.action_count
        info["observation_source"] = "screen -> live ObservationBridge -> ObservationV3"
        return obs, info

    # ------------------------------------------------------------------
    def _obs(self) -> np.ndarray:
        """Build the observation through the live bridge."""
        snapshot = self.snapshot_v2()
        frame = self.projector.project(snapshot)
        self._screen_frames += 1
        now_s = self._screen_frames / 30.0
        if self.absolute_ground:
            self.bridge.calibration.ground_override_px = frame.ground_y_px
        observation, diagnostics = self.bridge.build(
            **frame.as_bridge_kwargs(),
            now_s=now_s,
            frame_height=self.camera.viewport_h,
            score_for=int(self.score[self.agent_team]),
            score_against=int(self.score[self.opponent_team]),
            elapsed_s=now_s,
            max_steps=int(self.max_steps),
        )
        self._heading_rad = float(diagnostics["heading_rad"])
        # kept for the equivalence tests and for the diagnostics
        self.last_bridge_observation = observation
        self.last_diagnostics = diagnostics
        projected = self.observation_v3.project(observation)
        if self.mirror_blue and self.agent_team == "blue":
            from observations.mirror import mirror_observation

            projected = mirror_observation(projected)
        return projected

    # ------------------------------------------------------------------
    def observation_for(self, team: str) -> np.ndarray:
        """The observation of one team (used by the self-play opponent).

        The opponent sits in the other seat, so it needs its **own** bridge:
        the attack direction flips and the two cars swap roles.  The screen is
        the same - it is the same frame of the same match.
        """
        if team == self.agent_team:
            return self._obs()
        if self._opponent_observation_bridge is None:
            self._opponent_observation_bridge = ObservationBridge(
                team, field=self.bridge_field,
                heading_mode=getattr(self, "heading_mode", ObservationBridge.HEADING_VELOCITY),
                velocity_mode=getattr(self, "velocity_mode", ObservationBridge.VELOCITY_FRAME),
            )
            if self.mirror_blue and team == "blue":
                self._opponent_observation_bridge.default_heading = math.pi
                self._opponent_observation_bridge.reset()
        snapshot = self.snapshot_v2()
        frame = self._seat_frame(self.projector.project(snapshot), snapshot, team)
        if self.absolute_ground:
            self._opponent_observation_bridge.calibration.ground_override_px = frame.ground_y_px
        observation, opponent_diagnostics = self._opponent_observation_bridge.build(
            **frame.as_bridge_kwargs(),
            now_s=self._screen_frames / 30.0,
            frame_height=self.camera.viewport_h,
            score_for=int(self.score[team]),
            score_against=int(self.score[self.agent_team]),
            elapsed_s=self._screen_frames / 30.0,
            max_steps=int(self.max_steps),
        )
        # GSB-OPPONENT-VIEW.md: the opponent turns its car-frame drive into a
        # screen direction with ITS OWN heading estimate (before 2026-12-11 it
        # used the agent's, so it often drove the wrong way)
        self._opponent_heading_rad = float(opponent_diagnostics["heading_rad"])
        projected = self.observation_v3.project(observation)
        if self.mirror_blue and team == "blue":
            from observations.mirror import mirror_observation

            projected = mirror_observation(projected)
        return projected

    @staticmethod
    def _seat_frame(frame: Any, snapshot: Any, team: str) -> Any:
        """The screen as the OTHER seat's player sees it (GSB-OPPONENT-VIEW.md).

        The projector renders the agent's screen: ``car`` is the agent's car
        and the HUD is the agent's.  The self-play opponent's bridge treats
        ``car`` as its own car, so before 2026-12-10 it steered its car while
        tracking the agent's.  Here the two cars swap and the HUD is the
        opponent's own (jump / boost), as the game shows it to that player.
        """
        from dataclasses import replace as _replace

        mech = snapshot.mechanics[team]
        return _replace(
            frame,
            car_px=frame.opponent_px, opponent_px=frame.car_px,
            car_bbox=frame.opponent_bbox, opponent_bbox=frame.car_bbox,
            jump_available=bool(mech.flip_available),
            boost_available=bool(mech.boost_fuel > 0.0),
            full_tank=True if mech.boost_fuel >= 99.999 else None,
        )

    # ------------------------------------------------------------------
    def _physics_step(self, action: Any):
        reward, terminated, truncated, info = super()._physics_step(action)
        if self.school_state is not None:   # GSB-SKILLS-SCHOOL.md: the drill's rules
            from envs import skills_school

            reward = skills_school.judge(self, reward, info)
            terminated, truncated = bool(self._terminated), bool(self._truncated)
        return reward, terminated, truncated, info

    def _control_for(self, action: Any) -> dict[str, Any]:
        """Convert the policy's action into the simulator's control."""
        values = [int(v) for v in np.asarray(action).reshape(-1)]
        return self._v3_control(values, self.agent_team, self.action_bridge)

    # ------------------------------------------------------------------
    def _opponent_control(self) -> dict[str, Any]:
        """The opponent's control.

        A self-play opponent that uses the V2 policy produces four component
        actions, so it is converted with the same rules as the agent - the
        opponent then faces exactly the same control degradation, which keeps
        the self-play fair.
        """
        rush = getattr(self, "_kickoff_rush", None)
        if rush is not None:   # envs/kickoff_rush.py (the school_kickoff drill only)
            control = rush.control(self)
            if control is not None:
                return control
            self._kickoff_rush = None
        if self._opponent_policy_v2 is not None:
            policy = self._opponent_policy_v2
            action = policy.act(self) if hasattr(policy, "act") else policy(self)
            values = [int(v) for v in np.asarray(action, dtype=np.int64).reshape(-1)]
            if len(values) == 4:
                if self._opponent_bridge is None:
                    self._opponent_bridge = ActionBridge(self.opponent_team)
                return self._v3_control(
                    values, self.opponent_team, self._opponent_bridge
                )
        bot = getattr(self, "_opponent_bot_v2", None)
        if self._opponent_policy_v2 is None and bot is not None and getattr(bot, "raw_input", False):
            return bot.raw_control_for(self)      # training/opponents.GameBot (2026-12-15)
        if self._opponent_policy_v2 is None and bot is not None:
            return self._scripted_game_control()
        return super()._opponent_control()

    def _scripted_game_control(self) -> dict[str, Any]:
        """A scripted bot's six-component action, executed through the GAME input.

        The bots think in the car's frame (move forward / back, flip in a car
        frame direction).  Sent straight to the car they could reverse and
        dodge without holding a direction - neither exists in the game
        (GSB-SIM-MATCH-GAME.md).  So the action goes through an ActionBridge
        (four-way stick, the dodge direction pre-hold) with the car's TRUE
        heading, and then through the same raw game input as the agent.
        """
        team = self.opponent_team
        action = np.asarray(self._opponent_bot_v2.act(self), dtype=np.int64).reshape(-1)
        if action.shape[0] != 6:
            raise ValueError("an opponent action must have six components")
        if getattr(self, "_scripted_bridge", None) is None:
            self._scripted_bridge = ActionBridge(team)
            self._scripted_jump_held = False
            self._scripted_boost_held = False
        car = self.cars[team]
        heading = math.atan2(car.forward[1], car.forward[0])
        intent, diag = self._scripted_bridge.to_intent(
            tuple(int(v) for v in action), heading,
            self._scripted_jump_held, self._scripted_boost_held,
        )
        self._scripted_jump_held = bool(action[1])
        self._scripted_boost_held = bool(action[2])
        return self.raw_control(float(intent.steer), float(intent.move_y), bool(intent.jump),
                                bool(intent.boost), team=team,
                                flip_exact=bool(diag.get("flip_exact", False)))

    # ------------------------------------------------------------------
    def _v3_control(
        self,
        values: list[int],
        team: str,
        bridge: ActionBridge,
    ) -> dict[str, Any]:
        """Convert a V3 action into the simulator's control.

        The conversion goes through the **live** action bridge, so the
        training dynamics contain the real control degradation:

        * the car's frame direction is rotated into the screen frame with the
          *estimated* heading (the same estimate the policy sees),
        * the four-way stick snaps the direction to one of its four axes,
        * on a jump edge the stick carries the dodge direction instead of the
          drive direction,
        * the simulator then applies the screen direction the way the game
          does: the throttle is the component of the stick along the car's
          nose, and the dodge direction is the stick direction expressed in
          the car's frame.
        """
        if self.mirror_blue and team == "blue":
            from observations.mirror import mirror_action

            values = mirror_action(values)
        is_agent = team == self.agent_team
        opp_heading = getattr(self, "_opponent_heading_rad", None)
        intent, diagnostics = bridge.to_intent(
            tuple(values[:4]),
            self._heading_rad if is_agent or opp_heading is None else opp_heading,
            self._jump_held if is_agent else getattr(self, "_opp_jump_held", False),
            self._boost_held if is_agent else getattr(self, "_opp_boost_held", False),
        )
        if not is_agent:
            # the opponent's own key state and fuel shadow (GSB-OPPONENT-VIEW.md)
            self._opp_jump_held = bool(values[1])
            self._opp_boost_held = bool(values[2])
            if self._opponent_observation_bridge is not None:
                self._opponent_observation_bridge.shadow.note_action(
                    tuple(values[:4]), self._screen_frames / 30.0, bool(values[1]), bool(values[2]))
        if team == self.agent_team:
            # The shadow of the live bridge must see the same actions.
            self.bridge.shadow.note_action(
                tuple(values[:4]),
                self._screen_frames / 30.0,
                bool(values[1]),
                bool(values[2]),
            )
            self._jump_held = bool(values[1])
            self._boost_held = bool(values[2])

        return self.raw_control(float(intent.steer), float(intent.move_y), bool(intent.jump),
                                bool(intent.boost), team=team,
                                flip_exact=bool(diagnostics.get("flip_exact", False)))

    # ------------------------------------------------------------------
    def raw_control(self, stick_x: float, stick_y: float, jump: bool, boost: bool,
                    team: str | None = None, flip_exact: bool = True) -> dict[str, Any]:
        """The simulator control for the RAW game input (screen stick, Jump, Boost).

        This is what the game receives from the keys the live runtime sends;
        ``_v3_control`` ends here after the live ActionBridge.
        """
        team = team or self.agent_team
        car = self.cars[team]
        # The car's NOSE direction (the logical heading; for the orange car it
        # is the body angle + pi) and the physical roof direction.  Using the
        # body angle here inverted the orange car's stick: a right stick drove
        # and dodged it to the LEFT (GSB-SIM-FIDELITY-REPORT.md section 7).
        forward = car.forward
        up = car.up

        # The stick is a screen direction; the throttle is its component along
        # the car's nose, exactly like the game does.
        move = stick_x * forward[0] + stick_y * forward[1]
        # The dodge direction is the stick direction in the car's frame.
        flip_x = stick_x * forward[0] + stick_y * forward[1]
        flip_y = stick_x * up[0] + stick_y * up[1]
        if not flip_exact:
            flip_x = 0.0
            flip_y = 0.0

        return {
            "move": float(move),
            "jump": bool(jump),
            "boost": bool(boost),
            "flip_dir": (float(flip_x), float(flip_y)),
            "air_roll": 0.0,
            "air_control": 0.0,
            # The raw screen stick: the car's air control and the game's dodge
            # rule ("the direction already held when Jump goes down") read it
            # (mechanics/vehicle.py, GSB-SIM-MATCH-GAME.md).
            "stick": (float(stick_x), float(stick_y)),
        }


_DRILL_TABLE: Optional[dict] = None
DRILL_TABLE_PATH = Path(__file__).resolve().parents[1] / "training" / "drills" / "scfield_drills.json"


def load_drill_table() -> dict:
    """The checked drill table (cached per process)."""
    global _DRILL_TABLE
    if _DRILL_TABLE is None:
        import json

        table = json.loads(DRILL_TABLE_PATH.read_text(encoding="utf-8"))
        if table.get("schema") != "gsb.drill_table.v1":
            raise ValueError(f"{DRILL_TABLE_PATH}: not a gsb.drill_table.v1 file")
        for name in ScreenEnv.DRILL_SCENARIOS:
            if not table["drills"].get(name):
                raise ValueError(f"{DRILL_TABLE_PATH}: drill {name!r} is empty")
        _DRILL_TABLE = table
    return _DRILL_TABLE
