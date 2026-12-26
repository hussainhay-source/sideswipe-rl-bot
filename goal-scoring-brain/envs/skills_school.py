"""The skills school (docs/handoff/GSB-SKILLS-SCHOOL.md).

A school episode is a SHORT drill of the original game: the same physics,
screen, bridges, controls and live conditions as a match; only the start
state and the episode end differ.  The policy is not told that it is in a
drill (its observation is exactly the live one).

* ``choose(env)`` - at reset, with probability ``drill_prob`` a drill is
  drawn by ``weights``; its level is drawn around the trainer's current level
  for that drill (``levels``, 1..3);
* ``start(env, drill, level)`` - places the ball and both cars (agent frame:
  ``u`` grows toward the goal the agent attacks; its own goal is at
  ``u = -a``) and arms the drill's rules;
* ``judge(env, reward, info)`` - after every simulator step: success / fail /
  timeout end the episode; small bonuses on top of the game reward (goal +12
  and conceded -12 stay as they are).

``LevelTracker`` (trainer side) moves each drill's level up at >= 60 %
success and down below 20 %, over the last ``window`` episodes played at the
current level.

With ``school`` unset nothing here runs and the env is exactly the one of
before.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Optional

import numpy as np

SCHOOL_DRILLS = (
    "school_attack",        # T1 attack and score
    "school_recover",       # T2 beaten: get back and defend
    "school_save",          # T3 hard saves (high and corner balls)
    "school_save_counter",  # T4 save, then score on the counter
    "school_air_run",       # T5 carry the ball in the air from the own half
    "school_keep_up",       # T6 score without letting the ball touch the floor
    "school_dribble",       # T7 ground control (ball on the roof)
    "school_real",          # T8 (V9f) defend moments taken from the live matches
    "school_kickoff",       # T9 (V9h) the kickoff, against the fast human kickoff
    "school_real_attack",   # T10 (V9i) attack from live moments: the opponent's attacks
                            #     (mirrored: the agent plays the attacker) and the bot's chances
    "school_dodge",         # T11 (V9j) the dodge shot: a fast double jump with the stick
                            #     toward the ball, near the ball (the user's technique)
    "school_aerial_touch",  # T12 (V9k) the user's aerial ladder, step 1: a ball tossed up
                            #     near its apex; touch it in the air above a height
    "school_aerial_shot",   # T13 (V9k) step 2: score from a tossed ball before it lands,
                            #     from different distances and angles
    "school_power_shot",    # T14 (V9m) the game's special shots (the critical strike: a
                            #     dodge into the ball with the nose), toward the goal, also
                            #     long shots from the own half
    "school_shadow",        # T15 (V9n) smart defence: an attacker carries the ball at the
                            #     own goal; get goal-side first, then win the ball (no early dive)
    "school_clear_shot",    # T16 (V9n) a special shot from the own half that clears the
                            #     ball into the opponent half (the shot for the situation)
)

#: drills added after configs were written: omitted from a config that does not name them
OPTIONAL_DRILLS = ("school_real", "school_kickoff", "school_real_attack", "school_dodge",
                   "school_aerial_touch", "school_aerial_shot", "school_power_shot",
                   "school_shadow", "school_clear_shot")

#: the episode length of each drill (s); school_save: the ball's arrival + 2 s
DRILL_SECONDS = {
    "school_attack": 8.0, "school_recover": 8.0, "school_save": None,
    "school_save_counter": 12.0, "school_air_run": 10.0, "school_keep_up": 8.0,
    "school_dribble": 10.0, "school_real": 6.0, "school_kickoff": 5.0, "school_real_attack": 6.0,
    "school_dodge": 4.0, "school_aerial_touch": 4.0, "school_aerial_shot": 6.0,
    "school_power_shot": 4.0, "school_shadow": 7.0, "school_clear_shot": 6.0,
}
SAVE_EXTRA_S = 2.0
RAMP_ARRIVAL_S = 2.5         # a corner ball that does not drop in by itself
SAVE_MAX_S = 6.0

SUCCESS_BONUS = 3.0          # on top of the game reward (a goal is +12 already)
FAIL_PENALTY = 1.0           # on top of the game reward (a goal against is -12 already)
SAVE_CREDIT = 3.0            # school_save_counter: the save itself
DRIBBLE_POTENTIAL = 0.4      # school_dribble: Phi = 0.4 * closeness (potential-based)
DRIBBLE_RANGE_CM = 700.0
GAMMA = 0.995

BALL_FLOOR_CM = 175.0
AIR_TOUCH_MIN_CM = 300.0     # V9b aerial touch: the ball centre at least this high        # ball centre below this over the flat floor = the ball touched the floor
DEFAULT_DRILL_PROB = 0.75
LEVELS = (1, 2, 3)
#: P(level) given the current level: mostly the current one, a little of the ones below
LEVEL_MIX = {1: {1: 1.0}, 2: {2: 0.75, 1: 0.25}, 3: {3: 0.7, 2: 0.2, 1: 0.1}}


# ----------------------------------------------------------------------
# configuration
# ----------------------------------------------------------------------
def normalise_school(school: Any) -> Optional[dict]:
    """``{"drill_prob": p, "weights": {drill: w}, "levels": {drill: 1..3}}``
    (levels default to 1, missing weights to 0).  Raises on a bad value."""
    if not school:
        return None
    school = dict(school)
    unknown = set(school) - {"drill_prob", "weights", "levels", "window", "up", "down",
                             "mix", "air_touch", "air_touch_max", "adaptive",
                             "adaptive_floor"}
    if unknown:
        raise ValueError(f"school: unknown keys {sorted(unknown)}")
    p = float(school.get("drill_prob", DEFAULT_DRILL_PROB))
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"school.drill_prob must be in [0, 1], got {p!r}")
    weights = {str(k): float(v) for k, v in dict(school.get("weights") or {}).items()}
    for name, w in weights.items():
        if name not in SCHOOL_DRILLS:
            raise ValueError(f"school: unknown drill {name!r}")
        if w < 0.0:
            raise ValueError(f"school: weight of {name!r} must be >= 0")
    if p > 0.0 and sum(weights.values()) <= 0.0:
        raise ValueError("school: the drill weights must not all be 0")
    levels = {str(k): int(v) for k, v in dict(school.get("levels") or {}).items()}
    for name, lv in levels.items():
        if name not in SCHOOL_DRILLS or lv not in LEVELS:
            raise ValueError(f"school: bad level {name!r}={lv!r}")
    # V9f: a drill added later (school_real) is listed only when a config names
    # it, so the configs written before it keep their sha256
    named = [d for d in SCHOOL_DRILLS if d not in OPTIONAL_DRILLS or d in weights or d in levels]
    out = {"drill_prob": p, "weights": {d: weights.get(d, 0.0) for d in named},
           "levels": {d: levels.get(d, 1) for d in named}}
    for key, default in (("window", 200), ("up", 0.6), ("down", 0.2), ("air_touch", 0.0),
                         ("air_touch_max", 4)):
        if key in school:
            out[key] = type(default)(school[key])
    if out.get("air_touch", 0.0) < 0.0:
        raise ValueError("school.air_touch must be >= 0")
    if "adaptive" in school:   # V9d: learning-potential drill weights (LevelTracker.weights)
        a = float(school["adaptive"])
        if not 0.0 <= a <= 1.0:
            raise ValueError(f"school.adaptive must be in [0, 1], got {a!r}")
        out["adaptive"] = a
    if "adaptive_floor" in school:   # V9e: per-drill minimum weight (a fraction of its base weight)
        if "adaptive" not in school:
            raise ValueError("school.adaptive_floor needs school.adaptive")
        floor = {}
        for name, f in dict(school["adaptive_floor"]).items():
            f = float(f)
            if name not in SCHOOL_DRILLS or not 0.0 <= f <= 1.0:
                raise ValueError(f"school.adaptive_floor: bad entry {name!r}={f!r}")
            floor[name] = f
        out["adaptive_floor"] = floor
    if "mix" in school:   # V9b: P(episode level | current level); default LEVEL_MIX
        mix = {}
        for cur, row in dict(school["mix"]).items():
            row = {int(k): float(v) for k, v in dict(row).items()}
            if int(cur) not in LEVELS or not row or any(k not in LEVELS or v < 0 for k, v in row.items()) \
                    or sum(row.values()) <= 0:
                raise ValueError(f"school.mix: bad row {cur!r}")
            mix[str(int(cur))] = {str(k): v for k, v in row.items()}
        if set(mix) != {"1", "2", "3"}:
            raise ValueError("school.mix needs rows for levels 1, 2 and 3")
        out["mix"] = mix
    return out


# ----------------------------------------------------------------------
# episode start
# ----------------------------------------------------------------------
def choose(env: Any) -> Optional[tuple[str, int]]:
    """(drill, level) for this episode, or None for a full match."""
    school = env.school
    rng = env._rng
    if float(rng.random()) >= school["drill_prob"]:
        return None
    names = list(SCHOOL_DRILLS)
    w = np.array([school["weights"].get(n, 0.0) for n in names], dtype=float)
    drill = names[int(rng.choice(len(names), p=w / w.sum()))]
    cur = int(school["levels"][drill])
    mix = ({int(k): v for k, v in school["mix"][str(cur)].items()} if "mix" in school
           else LEVEL_MIX[cur])
    lv = list(mix)
    pv = np.array([mix[k] for k in lv], dtype=float)
    level = int(lv[int(rng.choice(len(lv), p=pv / pv.sum()))])
    return drill, level


class _Geo:
    """The field in the agent frame."""

    def __init__(self, env: Any):
        from envs.action_v2_env import BALL_R, _KICKOFF_Y

        self.d = float(env.attack_dir)
        self.a = float(env.half_width)
        self.b = float(env.spec.goal_back_cm)
        self.goal_front = float(getattr(env.spec, "goal_front_cm", self.a))
        self.goal_floor = float(getattr(env.spec, "goal_floor_cm", 0.0))
        floor_r = float(getattr(env.spec, "floor_corner_radius_cm", 0.0))
        self.flat = self.a - floor_r - 20.0
        self.ky = float(_KICKOFF_Y)
        self.ball_r = float(BALL_R)
        self.top = float(env.spec.ceiling_cm) - 250.0
        self.in_goal_y = self.goal_floor + self.ky

    def clamp_floor(self, u: float) -> float:
        return max(-self.flat, min(self.flat, u))


def _set_ball(env: Any, g: _Geo, u: float, y: float, vu: float, vy: float) -> None:
    from Box2D import b2Vec2
    from sideswipe.world import to_m, vec_to_m

    y = min(max(y, g.ball_r + 3.0), g.top)
    env.ball.transform = (vec_to_m(g.d * u, y), 0.0)
    env.ball.linearVelocity = b2Vec2(to_m(g.d * vu), to_m(vy))
    env.ball.angularVelocity = 0.0
    env.ball.awake = True


def _set_car(env: Any, g: _Geo, team: str, u: float, y: float, vu: float) -> None:
    car = env.cars[team]
    angle = 0.0 if team == "blue" else math.pi
    vx = g.d * float(vu)
    car.set_pose(g.d * float(u), float(y), angle, vx, 0.0, 0.0, jumps_used=0, grounded=True)
    # the game has no reverse gear: a moving car faces its motion
    if vx * car.facing < 0.0:
        car.facing = -car.facing


def _keeper(rng: Any, g: _Geo) -> tuple[float, float, float]:
    """The opponent in its own goal (on the goal floor)."""
    return float(rng.uniform(g.a + 95.0, g.b - 95.0)), g.in_goal_y, float(rng.uniform(-300.0, 0.0))


def _clear(u: float, y: float, bu: float, by: float) -> float:
    """Keep a grounded car out of a low ball."""
    if abs(y - by) < 400.0 and abs(u - bu) < 380.0:
        u = bu + (380.0 if u >= bu else -380.0)
    return u


def _place(env: Any, g: _Geo, drill: str, level: int) -> float:
    """Place ball and cars; returns the drill's length in seconds."""
    rng = env._rng
    U = lambda lo, hi: float(rng.uniform(lo, hi))  # noqa: E731
    a = g.a
    seconds = DRILL_SECONDS[drill]
    opp = None  # (u, y, vu)

    if drill == "school_attack":
        if level == 1:
            bu, by, bvu, bvy = U(0.2 * a, 0.6 * a), g.ball_r, U(0.0, 400.0), 0.0
            au, avu = bu - U(300.0, 700.0), U(600.0, 1200.0)
            opp = (U(-0.9 * a, -0.5 * a), g.ky, U(-300.0, 300.0))
        else:
            air_p = 0.5 if level == 2 else 0.7
            bu = U(0.0, 0.7 * a) if level == 2 else U(-0.1 * a, 0.75 * a)
            if float(rng.random()) < air_p:
                by = U(300.0, 900.0) if level == 2 else U(300.0, 1400.0)
                bvy = U(-200.0, 600.0)
            else:
                by, bvy = g.ball_r, 0.0
            bvu = U(-400.0, 700.0) if level == 2 else U(-700.0, 900.0)
            au = bu - (U(300.0, 1200.0) if level == 2 else U(300.0, 1500.0))
            avu = U(0.0, 1500.0)
            if float(rng.random()) < 0.5:
                opp = _keeper(rng, g)
            elif level == 2:
                opp = (U(min(bu + 600.0, g.flat), g.flat), g.ky, U(-600.0, 300.0))
            else:
                opp = (bu + U(300.0, 900.0), g.ky, U(-900.0, 0.0))
        ay = g.ky

    elif drill == "school_recover":
        bu = U(-0.3 * a, 0.4 * a)
        by, bvy = (g.ball_r, 0.0) if level < 3 else (U(g.ball_r, 500.0), U(0.0, 300.0))
        bvu = {1: U(-500.0, -200.0), 2: U(-900.0, -300.0), 3: U(-1300.0, -500.0)}[level]
        ou = bu + U(250.0, 600.0)
        opp = (ou, g.ky, bvu)
        wrong_side = {1: 0.0, 2: 0.5, 3: 0.8}[level]
        if float(rng.random()) < wrong_side:     # beaten: upfield of the attacker
            au, avu = ou + U(200.0, 800.0), U(0.0, 900.0)
        else:                                     # goal side, has to meet it
            au, avu = bu - U(700.0, 1400.0), U(-300.0, 300.0)
        ay = g.ky

    elif drill in ("school_save", "school_save_counter"):
        from envs.screen_env import load_drill_table

        table = load_drill_table()["drills"]
        kind = "save_air" if float(rng.random()) < 0.65 else "save_ramp"
        rows = table[kind]
        if kind == "save_ramp" and float(rng.random()) < 0.5:
            rows = [r for r in rows if r[6]] or rows
        # a corner ball that does not drop in by itself has no arrival time
        arrival = lambda r: RAMP_ARRIVAL_S if r[4] is None else float(r[4])  # noqa: E731
        if level == 1:
            rows = [r for r in rows if arrival(r) >= 1.8] or rows
        elif level == 3:
            rows = [r for r in rows if arrival(r) <= 2.0] or rows
        row = rows[int(rng.integers(len(rows)))]
        bu, by, bvu, bvy = (float(v) for v in row[:4])
        t_goal = arrival(row)
        if drill == "school_save":
            seconds = min(SAVE_MAX_S, t_goal + SAVE_EXTRA_S)
        placement = {1: (1.0, 0.0), 2: (0.5, 0.3), 3: (0.3, 0.3)}[level]   # P(in goal), P(under)
        where = float(rng.random())
        if where < placement[0]:
            au, ay, avu = -U(a + 95.0, g.b - 95.0), g.in_goal_y, U(0.0, 300.0)
        elif where < placement[0] + placement[1]:
            au, ay, avu = -U(g.flat - 900.0, g.flat), g.ky, U(-900.0, 900.0)
        else:
            au, ay, avu = U(-g.flat + 900.0, 0.6 * a), g.ky, U(-1500.0, 300.0)
        if level == 1 or float(rng.random()) >= 0.7:
            opp = (U(0.3 * a, 0.9 * a), g.ky, U(-600.0, 600.0))
        else:                                     # the attacker follows the ball up
            opp = (min(0.92 * a, bu + U(400.0, 1400.0)), g.ky, U(-1500.0, 0.0))

    elif drill == "school_air_run":
        bu = U(-0.75 * a, -0.15 * a)
        by, bvy = {1: (U(800.0, 1300.0), U(200.0, 600.0)), 2: (U(600.0, 1300.0), U(0.0, 500.0)),
                   3: (U(500.0, 1200.0), U(-200.0, 400.0))}[level]
        bvu = U(0.0, 700.0)
        if level == 1:
            au, ay, avu = bu + U(-300.0, 300.0), g.ky, U(-200.0, 400.0)
        elif level == 2:
            au, ay, avu = bu + U(-900.0, 300.0), g.ky, U(-300.0, 900.0)
        else:
            au, ay, avu = -U(a + 95.0, g.b - 95.0), g.in_goal_y, U(0.0, 300.0)
        opp = (U(0.6 * a, 0.9 * a), g.ky, U(-300.0, 300.0)) if level == 1 else (
            _keeper(rng, g) if float(rng.random()) < 0.5 else (U(0.2 * a, 0.7 * a), g.ky, U(-600.0, 300.0)))

    elif drill == "school_keep_up":
        bu = U(0.0, 0.6 * a)
        by, bvy = {1: (U(700.0, 1100.0), U(200.0, 500.0)), 2: (U(500.0, 1100.0), U(0.0, 400.0)),
                   3: (U(400.0, 1000.0), U(-200.0, 300.0))}[level]
        bvu = U(-300.0, 600.0)
        au = bu - (U(0.0, 400.0) if level == 1 else U(-200.0, 800.0))
        ay, avu = g.ky, U(-200.0, 900.0)
        if level == 1:
            opp = (U(-0.9 * a, -0.5 * a), g.ky, U(-300.0, 300.0))
        elif level == 2 or float(rng.random()) < 0.5:
            opp = _keeper(rng, g)
        else:
            opp = (bu + U(500.0, 1200.0), g.ky, U(-600.0, 0.0))

    elif drill == "school_real":
        return _place_real(env, g, level)

    elif drill == "school_real_attack":
        return _place_real_attack(env, g, level)

    elif drill == "school_kickoff":
        # the env's own kickoff layout (reset placed it); the opponent plays the
        # fast human kickoff (envs/kickoff_rush.py) with a level-dependent share
        from envs.kickoff_rush import KICKOFF_STYLES, make_kickoff

        if float(rng.random()) < KICKOFF_RUSH_SHARE[int(level)]:
            # V9n: the user's rush and other styles (delayed, fake, pancake, plank)
            names = list(KICKOFF_STYLES)
            pw = np.array([KICKOFF_STYLES[n] for n in names], dtype=float)
            style = names[int(rng.choice(len(names), p=pw / pw.sum()))]
            env._kickoff_rush = make_kickoff(style, env.opponent_team, rng)
        return float(DRILL_SECONDS["school_kickoff"])

    elif drill == "school_dodge":
        # the ball low in front, the car driving at it: L1 a still ball on the
        # floor, the opponent far behind; L2 a rolling / low bouncing ball and
        # a keeper; L3 a faster ball and an opponent coming to challenge
        ay = g.ky
        if level == 1:
            bu, by, bvu, bvy = U(-0.1 * a, 0.5 * a), g.ball_r, 0.0, 0.0
            au, avu = bu - U(500.0, 1000.0), U(500.0, 1100.0)
            opp = (U(-0.95 * a, -0.7 * a), g.ky, U(-200.0, 200.0))
        elif level == 2:
            bu = U(-0.2 * a, 0.5 * a)
            by, bvy = (g.ball_r, 0.0) if float(rng.random()) < 0.6 else (U(g.ball_r, 400.0), U(0.0, 300.0))
            bvu = U(-400.0, 400.0)
            au, avu = bu - U(500.0, 1200.0), U(300.0, 1200.0)
            opp = _keeper(rng, g)
        else:
            bu = U(-0.3 * a, 0.5 * a)
            by, bvy = (g.ball_r, 0.0) if float(rng.random()) < 0.5 else (U(g.ball_r, 500.0), U(-100.0, 400.0))
            bvu = U(-700.0, 600.0)
            au, avu = bu - U(500.0, 1400.0), U(0.0, 1300.0)
            opp = _keeper(rng, g) if float(rng.random()) < 0.4 else (
                bu + U(700.0, 1300.0), g.ky, U(-1000.0, -300.0))

    elif drill == "school_power_shot":
        # L1 a still ball on the floor, the car driving at it; L2 a rolling /
        # low ball and a keeper; L3 long shots from the own half too
        ay = g.ky
        bu = {1: U(-0.2 * a, 0.5 * a), 2: U(-0.4 * a, 0.5 * a), 3: U(-0.7 * a, 0.4 * a)}[level]
        if level == 1:
            by, bvy, bvu = g.ball_r, 0.0, 0.0
        elif float(rng.random()) < 0.6:
            by, bvy, bvu = g.ball_r, 0.0, U(-300.0, 300.0) if level == 2 else U(-600.0, 500.0)
        else:
            by, bvy, bvu = U(g.ball_r, 350.0), U(0.0, 250.0), U(-400.0, 400.0)
        # V9n: closer and faster starts at L1/L2 (0/215 successes in V9m)
        au, avu = bu - {1: U(350.0, 700.0), 2: U(400.0, 900.0), 3: U(500.0, 1200.0)}[level], \
            {1: U(600.0, 1100.0), 2: U(500.0, 1100.0), 3: U(300.0, 1100.0)}[level]
        if level == 1:
            opp = (U(-0.95 * a, -0.75 * a), g.ky, 0.0)
            if abs(opp[0] - au) < 400.0:
                opp = (opp[0] - 400.0, g.ky, 0.0)
        elif level == 2 or float(rng.random()) < 0.6:
            opp = _keeper(rng, g)
        else:
            opp = (min(0.92 * a, bu + U(800.0, 1500.0)), g.ky, U(-900.0, -200.0))

    elif drill in ("school_aerial_touch", "school_aerial_shot"):
        # a ball tossed up so that it is near its apex when the car can reach
        # it: (distance ahead of the car, apex height, start height, sideways
        # speed) per level; the shot drill starts nearer the opponent goal
        ay = g.ky
        gball = AERIAL_G
        if drill == "school_aerial_touch":
            dist, apex, side = {1: ((250.0, 600.0), (350.0, 550.0), 100.0),
                                2: ((400.0, 1000.0), (550.0, 900.0), 250.0),
                                3: ((500.0, 1500.0), (800.0, 1700.0), 450.0)}[level]   # V9m: higher
            bu = U(-0.4 * a, 0.5 * a)
            opp = (U(-0.95 * a, -0.7 * a), g.ky, 0.0) if level < 3 else _keeper(rng, g)
        else:
            dist, apex, side = {1: ((250.0, 600.0), (350.0, 650.0), 100.0),
                                2: ((400.0, 1000.0), (500.0, 1000.0), 250.0),
                                3: ((500.0, 1500.0), (600.0, 1700.0), 450.0)}[level]   # V9m: higher
            bu = {1: U(0.45 * a, 0.7 * a), 2: U(0.2 * a, 0.65 * a), 3: U(-0.3 * a, 0.65 * a)}[level]
            if level == 1:
                opp = (U(-0.95 * a, -0.7 * a), g.ky, 0.0)
            elif level == 2 or float(rng.random()) < 0.6:
                opp = _keeper(rng, g)
            else:
                opp = (min(0.92 * a, bu + U(500.0, 1200.0)), g.ky, U(-900.0, 0.0))
        h_apex = U(*apex)
        by = U(max(g.ball_r + 60.0, h_apex - 300.0), h_apex - 60.0)
        bvy = math.sqrt(max(0.0, 2.0 * gball * (h_apex - by)))
        bvu = U(-side, side)
        au, avu = bu - U(*dist), U(0.0, 500.0)
        if au < -g.flat:   # no room behind the ball: come from the other side
            au = bu + U(*dist)
        au = g.clamp_floor(au)

    elif drill == "school_shadow":
        # an attacker carries the ball at the own goal; the agent is L1 already
        # goal-side and deep, L2 level with the ball, L3 beaten (upfield of it)
        ay = g.ky
        bu = {1: U(0.0, 0.4 * a), 2: U(-0.1 * a, 0.45 * a), 3: U(-0.2 * a, 0.5 * a)}[level]
        bvu = {1: U(-600.0, -250.0), 2: U(-900.0, -400.0), 3: U(-1200.0, -500.0)}[level]
        by, bvy = (g.ball_r, 0.0) if level < 3 or float(rng.random()) < 0.6 else (U(g.ball_r, 450.0), U(0.0, 300.0))
        ou = bu + U(250.0, 500.0)
        opp = (ou, g.ky, bvu * U(1.0, 1.3))
        if level == 1:
            au, avu = U(-0.85 * a, -0.55 * a), U(-200.0, 200.0)
        elif level == 2:
            au, avu = bu + U(-450.0, 450.0), U(-600.0, 300.0)
        else:
            au, avu = ou + U(300.0, 900.0), U(-300.0, 600.0)

    elif drill == "school_clear_shot":
        # the ball in the own half, the car goal-side of it facing upfield, an
        # attacker coming: clear it with a special shot
        ay = g.ky
        bu = {1: U(-0.5 * a, -0.2 * a), 2: U(-0.65 * a, -0.2 * a), 3: U(-0.8 * a, -0.25 * a)}[level]
        if level == 1 or float(rng.random()) < 0.6:
            by, bvy, bvu = g.ball_r, 0.0, U(-250.0, 100.0) if level > 1 else 0.0
        else:
            by, bvy, bvu = U(g.ball_r, 350.0), U(0.0, 250.0), U(-400.0, 200.0)
        au = bu - {1: U(350.0, 700.0), 2: U(400.0, 900.0), 3: U(450.0, 1000.0)}[level]
        au = max(au, -g.flat)
        avu = {1: U(500.0, 1000.0), 2: U(300.0, 1000.0), 3: U(0.0, 900.0)}[level]
        if level == 1:
            opp = (U(0.6 * a, 0.9 * a), g.ky, 0.0)
        else:
            opp = (min(0.9 * a, bu + U(900.0, 1700.0) if level == 2 else bu + U(600.0, 1300.0)),
                   g.ky, U(-1100.0, -300.0))

    elif drill == "school_dribble":
        au = U(-0.5 * a, 0.3 * a)
        avu = {1: U(300.0, 600.0), 2: U(400.0, 900.0), 3: U(600.0, 1200.0)}[level]
        ay = g.ky
        # the ball on the roof (body top ~ ky + 35 cm), a little ahead of the car centre
        bu, by, bvu, bvy = au + U(-20.0, 40.0), g.ky + 35.0 + g.ball_r + 5.0, avu, 0.0
        if level == 1:
            opp = (U(-0.95 * a, -0.75 * a), g.ky, 0.0)
            if abs(opp[0] - au) < 500.0:
                opp = (au - 600.0, g.ky, 0.0)
        elif level == 2 or float(rng.random()) < 0.5:
            opp = _keeper(rng, g)
        else:
            opp = (au + U(1200.0, 2200.0), g.ky, U(-600.0, 0.0))
    else:  # pragma: no cover - validated in normalise_school
        raise ValueError(f"unknown drill {drill!r}")

    # cars on the floor stay on the flat part and out of a low ball
    if ay == g.ky:
        au = g.clamp_floor(_clear(au, ay, bu, by) if drill != "school_dribble" else au)
    ou, oy, ovu = opp
    if oy == g.ky:
        ou = g.clamp_floor(_clear(ou, oy, bu, by))
        if abs(ou - au) < 300.0 and ay == g.ky:   # never inside each other
            ou = g.clamp_floor(au + (300.0 if ou >= au else -300.0))
    _set_ball(env, g, bu, by, bvu, bvy)
    _set_car(env, g, env.agent_team, au, ay, avu)
    _set_car(env, g, env.opponent_team, ou, oy, ovu)
    return float(seconds)


REAL_STATES_PATH = None   # set lazily: training/drills/real_states.json
_REAL_STATES: Optional[list] = None
#: per level: position jitter (cm), speed scale, P(a moment that ended in a goal against)
REAL_LEVELS = {1: (100.0, 0.85, 0.25), 2: (150.0, 1.0, 0.5), 3: (200.0, 1.1, 0.8)}
REAL_CLEAR_U = 0.0        # success: touched, and the ball back in the opponent half
#: school_kickoff: P(the opponent plays the fast human kickoff) per level
KICKOFF_RUSH_SHARE = {1: 0.5, 2: 0.75, 3: 1.0}
KICKOFF_DANGER_U = -0.4   # school_kickoff fails when the ball is this deep in the own half at the end


_REAL_ATTACKS: Optional[list] = None
#: school_real_attack per level: jitter (cm), speed scale, P(a moment that ended in a goal)
REAL_ATTACK_LEVELS = {1: (100.0, 0.85, 0.75), 2: (150.0, 1.0, 0.5), 3: (200.0, 1.1, 0.25)}
REAL_ATTACK_LOST_U = -0.3   # the attack is lost when the ball is back this deep in the own half
#: school_dodge: success = the agent's touch while its dodge is active (the
#: car's dodge_timer) that sends the ball toward the opponent goal at least
#: this fast (cm/s, along u); a goal counts too
DODGE_HIT_MIN_VU = {1: 1000.0, 2: 1000.0, 3: 1000.0}
DODGE_LOST_U = -0.4   # fail: the ball this deep in the own half
#: school_aerial_*: the ball's gravity (cm/s^2; Box2D 9.8 m/s^2 x the ball's
#: gravity_scale 0.9) for the toss; the touch drill's minimum ball-centre
#: height for a touch to count, per level
AERIAL_G = 882.0
#: school_power_shot: success = an EXECUTED special shot of the agent (the shot
#: layer: a critical strike / gold / jump shot) that sends the ball toward the
#: opponent goal at least this fast (cm/s, along u), or a goal
POWER_SHOT_MIN_VU = {1: 700.0, 2: 800.0, 3: 900.0}
POWER_SHOT_LOST_U = -0.85
#: V9n: a non-terminal credit (once per episode) for a dodge hit with the
#: nose into the ball (the critical strike's motion) in the shot drills
SHOT_TRY_CREDIT = 1.0
SHOT_TRY_MIN_VU = 800.0
#: school_shadow: the touch must come from the goal side (car u < ball u - this)
SHADOW_GOALSIDE_CM = 0.0
SHADOW_CLEAR_U = 0.25     # ... and the ball then well into the opponent half (x half width)
AERIAL_TOUCH_MIN_Y = {1: 300.0, 2: 450.0, 3: 600.0}
#: the touch must be an ATTACK on the ball, not a ball dropping on a waiting
#: car (the user, 2026-12-14): the car flies at it (speed at the touch, cm/s)
#: and the ball leaves toward the opponent goal (u velocity, cm/s)
AERIAL_CAR_MIN_SPEED = {1: 500.0, 2: 650.0, 3: 800.0}
AERIAL_HIT_MIN_VU = {1: 300.0, 2: 500.0, 3: 700.0}


def load_real_attacks() -> list:
    """The live-match attack moments (scripts/extract_real_states.py; cached)."""
    global _REAL_ATTACKS
    if _REAL_ATTACKS is None:
        import json
        from pathlib import Path

        path = Path(__file__).resolve().parents[1] / "training" / "drills" / "real_states.json"
        table = json.loads(path.read_text(encoding="utf-8"))
        _REAL_ATTACKS = list(table.get("attack_states") or [])
        if not _REAL_ATTACKS:
            raise ValueError(f"{path}: no attack_states")
    return _REAL_ATTACKS


def _place_real_attack(env: Any, g: _Geo, level: int) -> float:
    """T10: an attack moment from the live matches, jittered (agent = attacker)."""
    rng = env._rng
    states = load_real_attacks()
    jit, speed, p_scored = REAL_ATTACK_LEVELS[int(level)]
    pool = states
    if float(rng.random()) < p_scored:
        pool = [s for s in states if s["scored"]] or states
    s = pool[int(rng.integers(len(pool)))]
    J = lambda: float(rng.uniform(-jit, jit))  # noqa: E731
    bu, by, bvu, bvy = (float(v) for v in s["ball"])
    bu = max(-(g.a - g.ball_r - 20.0), min(g.a - g.ball_r - 20.0, bu + J()))
    by = by + 0.5 * J()
    _set_ball(env, g, bu, by, speed * (bvu + J()), speed * (bvy + 0.5 * J()))
    au, ay, avu, avy = (float(v) for v in s["car"])
    au, ay = au + J(), ay + (0.5 * J() if ay >= 150.0 else 0.0)
    if ay < 150.0:
        au = _clear(au, g.ky, bu, by)
    _real_car(env, g, env.agent_team, au, ay, speed * (avu + J()), speed * avy)
    ou, oy, ovu = (float(v) for v in s["opp"])
    if level == 1:                                   # the defender further off
        ou = ou + (400.0 if ou >= bu else -400.0)
    ou = ou + J()
    if oy < 150.0:
        ou = _clear(ou, g.ky, bu, by)
        if abs(ou - au) < 300.0 and ay < 150.0:
            ou = au + (300.0 if ou >= au else -300.0)
    _real_car(env, g, env.opponent_team, ou, oy, speed * ovu, 0.0)
    return float(DRILL_SECONDS["school_real_attack"])


def load_real_states() -> list:
    """The live-match start states (scripts/extract_real_states.py; cached)."""
    global _REAL_STATES, REAL_STATES_PATH
    if _REAL_STATES is None:
        import json
        from pathlib import Path

        REAL_STATES_PATH = Path(__file__).resolve().parents[1] / "training" / "drills" / "real_states.json"
        table = json.loads(REAL_STATES_PATH.read_text(encoding="utf-8"))
        if table.get("schema") != "gsb.real_states.v1" or not table.get("states"):
            raise ValueError(f"{REAL_STATES_PATH}: not a gsb.real_states.v1 file with states")
        _REAL_STATES = list(table["states"])
    return _REAL_STATES


def _real_car(env: Any, g: _Geo, team: str, u: float, y: float, vu: float, vy: float) -> None:
    """A car from a live moment: on the floor, on a goal floor, or in the air."""
    car = env.cars[team]
    if y < 150.0:                                    # on the floor (corners -> the flat edge)
        u, y, vy, grounded = g.clamp_floor(u), g.ky, 0.0, True
    elif abs(u) > g.a + 95.0 and abs(y - g.in_goal_y) < 120.0:   # on a goal floor
        u = math.copysign(min(abs(u), g.b - 95.0), u)
        y, vy, grounded = g.in_goal_y, 0.0, True
    else:                                            # in the air (one jump used)
        u = max(-(g.b - 120.0), min(g.b - 120.0, u))
        y, grounded = min(y, g.top), False
    angle = 0.0 if team == "blue" else math.pi
    vx = g.d * float(vu)
    car.set_pose(g.d * float(u), float(y), angle, vx, float(vy) if not grounded else 0.0, 0.0,
                 jumps_used=0 if grounded else 1, grounded=grounded)
    if vx * car.facing < 0.0:                        # no reverse gear: face the motion
        car.facing = -car.facing


def _place_real(env: Any, g: _Geo, level: int) -> float:
    """T8: a defensive moment from the live matches, jittered (the policy has
    to learn the situation, not the exact frame)."""
    rng = env._rng
    states = load_real_states()
    jit, speed, p_conceded = REAL_LEVELS[int(level)]
    pool = states
    if p_conceded > 0.0 and float(rng.random()) < p_conceded:
        pool = [s for s in states if s["conceded"]] or states
    s = pool[int(rng.integers(len(pool)))]
    J = lambda: float(rng.uniform(-jit, jit))  # noqa: E731
    bu, by, bvu, bvy = (float(v) for v in s["ball"])
    bu = max(-(g.a - g.ball_r - 20.0), min(g.a - g.ball_r - 20.0, bu + J()))
    by = by + 0.5 * J()
    _set_ball(env, g, bu, by, speed * (bvu + J()), speed * (bvy + 0.5 * J()))
    au, ay, avu, avy = (float(v) for v in s["car"])
    au, ay = au + J(), ay + (0.5 * J() if ay >= 150.0 else 0.0)
    if ay < 150.0:
        au = _clear(au, g.ky, bu, by)
    _real_car(env, g, env.agent_team, au, ay, avu + J(), avy)
    ou, oy, ovu = (float(v) for v in s["opp"])
    if level == 1:                                   # less pressure: the attacker further off
        ou = ou + (400.0 if ou >= bu else -400.0)
    ou = ou + J()
    if oy < 150.0:
        ou = _clear(ou, g.ky, bu, by)
        if abs(ou - au) < 300.0 and ay < 150.0:
            ou = au + (300.0 if ou >= au else -300.0)
    _real_car(env, g, env.opponent_team, ou, oy, speed * ovu, 0.0)
    return float(DRILL_SECONDS["school_real"])


def start(env: Any, drill: str, level: int) -> None:
    """Place the drill and arm its rules (``env.school_state``)."""
    from envs.match_env import DT

    g = _Geo(env)
    seconds = _place(env, g, drill, level)
    env.school_state = {
        "drill": drill, "level": int(level),
        "deadline": int(round(seconds / DT)),
        "touched": False, "saved": False, "phi": None, "air_touches": 0,
        "shots0": int(getattr(env, "_shots_executed", 0)),
        "shots_start": int(getattr(env, "_shots_executed", 0)), "shot_done": False,
        "start_u": _ball_u(env, g),
    }


# ----------------------------------------------------------------------
# rules
# ----------------------------------------------------------------------
def _ball_u(env: Any, g: _Geo) -> float:
    return g.d * float(env.ball_cm()[0])


def _ball_on_floor(g: _Geo, u: float, y: float) -> bool:
    """The ball rests on / bounces off the flat floor (the corners and the
    goal floors are not 'the floor')."""
    return abs(u) < g.flat and y < BALL_FLOOR_CM


def _dribble_phi(env: Any) -> float:
    cx, cy = env.agent_car.to_cm()[:2]
    bx, by = env.ball_cm()
    dist = math.hypot(float(bx) - float(cx), float(by) - float(cy))
    return DRIBBLE_POTENTIAL * max(0.0, 1.0 - dist / DRIBBLE_RANGE_CM)


def judge(env: Any, reward: float, info: dict) -> float:
    """Apply the drill's rules after a simulator step; returns the new reward
    and sets ``env._terminated`` / ``env._truncated`` when the drill ends."""
    st = env.school_state
    g = _Geo(env)
    agent, opp = env.agent_team, env.opponent_team
    teams = {c.team for c in (getattr(env.listener, "new_contacts", None) or [])}
    agent_touch, opp_touch = agent in teams, opp in teams
    goal_for = bool(info.get("goal")) and info.get("scorer") == agent
    goal_against = bool(info.get("goal")) and info.get("scorer") != agent
    bu = _ball_u(env, g)
    by = float(env.ball_cm()[1])
    vu = g.d * float(env.ball_velocity_cm()[0])
    if agent_touch:
        st["touched"] = True
    drill = st["drill"]
    bonus = 0.0
    result: Optional[str] = None
    time_up = env.steps >= st["deadline"]

    if drill in ("school_power_shot", "school_clear_shot") \
            and int(getattr(env, "_shots_executed", 0)) > st.get("shots_start", 1 << 30):
        st["shot_done"] = True
    if (drill in ("school_power_shot", "school_clear_shot") and agent_touch and not st.get("shot_try")
            and float(getattr(env.agent_car, "dodge_timer", 0.0)) > 0.0 and vu >= SHOT_TRY_MIN_VU):
        st["shot_try"] = True          # V9n: the dodge-hit motion, before the shot itself
        bonus += SHOT_TRY_CREDIT
    if goal_against:
        result = "fail"
    elif goal_for and drill in ("school_power_shot", "school_clear_shot") and not st.get("shot_done"):
        result = "timeout"      # V9m: a goal without a special shot is not this drill's skill
    elif goal_for:
        result = "success"
    elif drill == "school_attack":
        if bu < -0.2 * g.a:
            result = "fail"
    elif drill == "school_recover":
        # 2026-12-11 (user-approved): only a clearance into the opponent half
        # counts; a touch that merely survives the clock is a timeout
        if st["touched"] and bu > 0.15 * g.a:
            result = "success"
    elif drill == "school_save":
        if time_up and st["touched"]:
            result = "success"
    elif drill == "school_save_counter":
        if agent_touch and not st["saved"] and vu > 0.0:
            st["saved"] = True
            bonus += SAVE_CREDIT
    elif drill in ("school_air_run", "school_keep_up"):
        # V9b (Ripple-style aerial shaping): a small bonus for each touch made
        # in the air with the ball up high, a few per episode (a juggle is the
        # skill itself; the cap keeps it from outweighing the goal)
        air = float(env.school.get("air_touch", 0.0)) if env.school else 0.0
        if (air > 0.0 and agent_touch and not env.agent_car.grounded and by > AIR_TOUCH_MIN_CM
                and st["air_touches"] < int(env.school.get("air_touch_max", 4))):
            st["air_touches"] += 1
            bonus += air
        if _ball_on_floor(g, bu, by):
            result = "fail"
        elif drill == "school_keep_up" and bu < -0.1 * g.a:
            result = "fail"
    elif drill == "school_dribble":
        if opp_touch or bu < st["start_u"] - 800.0 or bu < -0.6 * g.a:
            result = "fail"
    elif drill == "school_real":
        if st["touched"] and bu > REAL_CLEAR_U:
            result = "success"
    elif drill == "school_real_attack":
        if bu < REAL_ATTACK_LOST_U * g.a:
            result = "fail"
    elif drill == "school_dodge":
        if agent_touch and float(getattr(env.agent_car, "dodge_timer", 0.0)) > 0.0 \
                and vu >= DODGE_HIT_MIN_VU[int(st["level"])]:
            result = "success"
        elif bu < DODGE_LOST_U * g.a:
            result = "fail"
    elif drill == "school_aerial_touch":
        lv = int(st["level"])
        cv = env.agent_car.vel
        if (agent_touch and not env.agent_car.grounded and by >= AERIAL_TOUCH_MIN_Y[lv]
                and math.hypot(float(cv[0]), float(cv[1])) >= AERIAL_CAR_MIN_SPEED[lv]
                and vu >= AERIAL_HIT_MIN_VU[lv]):
            result = "success"
        elif _ball_on_floor(g, bu, by):
            result = "fail"
    elif drill == "school_power_shot":
        shots = int(getattr(env, "_shots_executed", 0))
        if shots > st.get("shots0", shots) and vu >= POWER_SHOT_MIN_VU[int(st["level"])]:
            result = "success"
        elif shots > st.get("shots0", shots):
            st["shots0"] = shots          # a weak / misdirected special shot: keep trying
        elif bu < POWER_SHOT_LOST_U * g.a:
            result = "fail"
    elif drill == "school_shadow":
        cu = g.d * float(env.agent_car.to_cm()[0])
        if agent_touch and cu < bu - SHADOW_GOALSIDE_CM:
            st["gs_touch"] = True
        if st.get("gs_touch") and bu > SHADOW_CLEAR_U * g.a:
            result = "success"
    elif drill == "school_clear_shot":
        if st.get("shot_done") and bu > 0.0:
            result = "success"
    elif drill == "school_aerial_shot":
        if _ball_on_floor(g, bu, by):    # a goal must come before the ball lands
            result = "fail"
    elif drill == "school_kickoff":
        # after 5 s: the ball in the opponent half = won, deep in the own half = lost
        if time_up:
            if bu > 0.0:
                result = "success"
            elif bu < KICKOFF_DANGER_U * g.a:
                result = "fail"

    if drill == "school_dribble":   # potential-based shaping: Phi(end) = 0
        phi = 0.0 if result is not None else _dribble_phi(env)
        if st["phi"] is not None:
            bonus += GAMMA * phi - st["phi"]
        st["phi"] = phi

    if result is None and time_up:
        result = "timeout"
    if result == "success":
        bonus += SUCCESS_BONUS
    elif result == "fail":
        bonus -= FAIL_PENALTY
    if result is not None:
        env._terminated = result != "timeout"
        env._truncated = result == "timeout"
        info["school"] = {"drill": drill, "level": st["level"], "result": result,
                          "touched": bool(st["touched"]), "saved": bool(st["saved"])}
        info["terminated_reason"] = f"school_{result}"
    if bonus:
        rb = info.get("reward_breakdown")
        if isinstance(rb, dict):
            rb["school"] = float(rb.get("school", 0.0)) + bonus
    return float(reward) + bonus


# ----------------------------------------------------------------------
# trainer side
# ----------------------------------------------------------------------
class LevelTracker:
    """Each drill's current level, from its recent success at that level."""

    def __init__(self, school: dict):
        self.window = int(school.get("window", 200))
        self.up = float(school.get("up", 0.6))
        self.down = float(school.get("down", 0.2))
        self.level = {d: int(school["levels"].get(d, 1)) for d in SCHOOL_DRILLS}
        self.recent: dict[str, deque] = {d: deque(maxlen=self.window) for d in SCHOOL_DRILLS}
        self.changes: list[dict[str, Any]] = []

    def levels(self) -> dict[str, int]:
        return dict(self.level)

    def record(self, drill: str, level: int, result: str, iteration: int = -1) -> Optional[dict]:
        if drill not in self.level or int(level) != self.level[drill]:
            return None
        q = self.recent[drill]
        q.append(1 if result == "success" else 0)
        if len(q) < self.window:
            return None
        rate = sum(q) / len(q)
        new = self.level[drill]
        if rate >= self.up and new < max(LEVELS):
            new += 1
        elif rate < self.down and new > min(LEVELS):
            new -= 1
        if new == self.level[drill]:
            return None
        change = {"drill": drill, "from": self.level[drill], "to": new,
                  "rate": round(rate, 3), "iteration": int(iteration)}
        self.level[drill] = new
        q.clear()
        self.changes.append(change)
        return change

    def weights(self, base: dict[str, float], adaptive: float,
                floor: Optional[dict[str, float]] = None) -> dict[str, float]:
        """V9d: the drill weights scaled by each drill's learning potential.

        Intermediate difficulty teaches the most (Prioritized Level Replay /
        goals of intermediate difficulty): potential = 4 p (1 - p) from the
        recent success p at the current level (1.0 at p = 0.5, 0 at 0 or 1).
        weight = base * ((1 - adaptive) + adaptive * max(potential, 0.1)),
        so a drill never drops below (1 - 0.9 * adaptive) of its base weight.
        A drill with fewer than 20 recent results counts as p = 0.5.
        V9e: ``floor`` keeps a drill at >= floor[d] * base (1.0 = not adaptive)."""
        floor = floor or {}
        out = {}
        for d in SCHOOL_DRILLS:
            w = float(base.get(d, 0.0))
            q = self.recent[d]
            p = sum(q) / len(q) if len(q) >= 20 else 0.5
            pot = max(4.0 * p * (1.0 - p), 0.1)
            out[d] = round(w * max((1.0 - adaptive) + adaptive * pot, floor.get(d, 0.0)), 6)
        return out

    def rates(self) -> dict[str, Optional[float]]:
        return {d: (round(sum(q) / len(q), 3) if q else None) for d, q in self.recent.items()}

    def state_dict(self) -> dict[str, Any]:
        return {"level": dict(self.level), "recent": {d: list(q) for d, q in self.recent.items()},
                "changes": list(self.changes)}

    def load_state_dict(self, s: dict[str, Any]) -> None:
        for d in SCHOOL_DRILLS:
            self.level[d] = int(s["level"].get(d, self.level[d]))
            self.recent[d] = deque((int(v) for v in s["recent"].get(d, [])), maxlen=self.window)
        self.changes = list(s.get("changes", []))


__all__ = ["SCHOOL_DRILLS", "DRILL_SECONDS", "normalise_school", "choose", "start", "judge",
           "LevelTracker", "load_real_states"]
