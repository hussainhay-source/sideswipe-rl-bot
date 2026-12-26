"""S.C. Field training environment (envs/scfield_arena.py).

Evidence and plan: docs/handoff/GSB-SCFIELD-TRAINING-ENV-AUDIT.md.
The geometry tests drive the real Box2D world of ActionV2Env (the physics the
ScreenEnv training uses).  The checkpoint is only read, never written.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Box2D import b2Vec2  # noqa: E402

from envs.action_v2_env import ActionV2Env  # noqa: E402
from envs.match_env import MatchEnv  # noqa: E402
from envs.scfield_arena import KICKOFF, ScFieldSpec, scfield_spec  # noqa: E402
from envs.screen_env import ScreenEnv  # noqa: E402
from live.bridge import ObservationBridge  # noqa: E402
from observations.v2 import ObservationV2  # noqa: E402
from sideswipe.world import vec_to_m  # noqa: E402

A = 2129.4575            # physics.json basic pitch_half_width_cm
B = 2638.167             # physics.json basic goal_back_cm
FLOOR, TOP = 748.0, 1796.31
R = 150.0
IDLE = np.asarray([1, 0, 0, 0, 0, 0], dtype=np.int64)
CKPT = ROOT / "models" / "cycle4_v2.npz"
CKPT_SHA256 = "8ed01707a35bdef583a9b3f45c37fc5c8af494f9de7ca5c215a9fb13a6bed642"


def _env(team: str = "blue", opponent: str = "none") -> ActionV2Env:
    env = ActionV2Env(arena="scfield", team=team, opponent=opponent, episode_seconds=30.0, max_goals=5)
    env.reset(seed=0)
    for t, x in (("blue", -300.0), ("orange", 300.0)):       # park both cars mid-field, out of the shot lines
        env.cars[t].reset(x, 40.0, 0.0 if t == "blue" else math.pi)
    return env


def _launch(env: ActionV2Env, x: float, y: float, vx: float, vy: float) -> None:
    env.ball.transform = (vec_to_m(x, y), 0.0)
    env.ball.linearVelocity = b2Vec2(vx / 100.0, vy / 100.0)
    env.ball.angularVelocity = 0.0
    env.ball.awake = True


def _run(env: ActionV2Env, steps: int) -> tuple[list[dict], list[tuple[float, float]]]:
    goals, path = [], []
    for _ in range(steps):
        _obs, _r, term, trunc, info = env.step(IDLE)
        if info.get("goal"):
            goals.append({"scorer": info.get("scorer"), "goal_team": info.get("goal_team")})
            break
        path.append(env.ball_cm())
        if term or trunc:
            break
    return goals, path


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
def test_the_spec_is_basic_with_an_elevated_goal():
    s = scfield_spec()
    assert isinstance(s, ScFieldSpec) and s.key == "scfield"
    assert (s.half_width_cm, s.goal_back_cm, s.ceiling_cm) == (A, B, 2683.4106)
    assert (s.goal_floor_cm, s.goal_top_cm) == (FLOOR, TOP)
    assert s.goal_zone("orange") == (A, B, FLOOR, TOP) and s.goal_zone("blue") == (-B, -A, FLOOR, TOP)
    cx, cy = s.goal_centre("orange")
    assert abs(cx - 2383.81225) < 1e-6 and abs(cy - 1272.155) < 1e-6
    assert s.goal_centre("blue") == (-cx, cy)
    chain = s.outline()[0]
    assert (A, FLOOR) in chain and (B, FLOOR) in chain and (B, TOP) in chain and (A, TOP) in chain
    # rounded corners (GSB-SIM-MATCH-GAME.md): floor -> wall quarter pipe of
    # 390 cm (physics.json corner_radius_cm), wall -> ceiling 339.35 cm
    assert (A - 390.0, 0.0) in chain and (A, 390.0) in chain
    rc = A - 1790.1099
    assert any(abs(x - A) < 1e-6 and abs(y - (2683.4106 - rc)) < 1e-6 for x, y in chain)
    assert any(abs(x - (A - rc)) < 1e-6 and abs(y - 2683.4106) < 1e-6 for x, y in chain)


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("height", [160.0, 400.0, 600.0])
def test_low_shots_hit_the_solid_block(sign, height):
    env = _env()
    _launch(env, sign * (A - 700.0), height, sign * 2000.0, 0.0)
    goals, path = _run(env, 90)
    assert goals == []
    assert max(sign * x for x, _y in path) <= A - R + 5.0          # never past the block face
    assert path[-1][0] * sign < A - R                               # bounced back into the field


@pytest.mark.parametrize("team", ["blue", "orange"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("height", [1000.0, 1272.0, 1500.0])
def test_shots_through_the_raised_opening_score(team, sign, height):
    env = _env(team=team)
    _launch(env, sign * (A - 400.0), height, sign * 1500.0, 250.0)
    goals, _path = _run(env, 90)
    assert len(goals) == 1
    defending = "orange" if sign > 0 else "blue"                   # +X is the orange goal
    assert goals[0]["goal_team"] == defending
    assert goals[0]["scorer"] == ("blue" if defending == "orange" else "orange")
    assert env.score[goals[0]["scorer"]] == 1


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("height", [1800.0, 2100.0, 2450.0])
def test_shots_at_or_above_the_crossbar_do_not_score(sign, height):
    env = _env()
    _launch(env, sign * (A - 300.0), height, sign * 2000.0, 0.0)
    goals, path = _run(env, 60)
    assert goals == []
    assert max(sign * x for x, _y in path) <= A - R + 5.0


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("height,vy", [(160.0, 0.0), (500.0, -900.0), (700.0, 0.0)])
def test_hard_cap_balls_do_not_tunnel_into_the_block(sign, height, vy):
    env = _env()
    speed = 2800.0                                                 # physics.json ball hard_velocity_cap_cm_s
    vx = math.sqrt(speed ** 2 - vy ** 2)
    _launch(env, sign * (A - 450.0), height, sign * vx, vy)
    goals, path = _run(env, 60)
    assert goals == []
    assert all(not (sign * x > A - R + 5.0 and y < FLOOR + R - 5.0) for x, y in path)


def test_a_ball_dropped_hard_inside_the_goal_stops_on_the_goal_floor():
    """Raw Box2D world (no scoring, which would reset a ball inside the goal)."""
    from Box2D import b2World, b2_dynamicBody
    from sideswipe.arena import Arena
    from sideswipe.data import CFG
    from sideswipe.world import make_circle

    ball_cfg = CFG["ball"]
    for sign in (1.0, -1.0):
        world = b2World(gravity=(0.0, -9.8), doSleep=True)
        Arena(world, scfield_spec())
        ball = make_circle(world, radius_cm=R, x_cm=sign * (A + 250.0), y_cm=1100.0,
                           density=float(ball_cfg["density"]), friction=float(ball_cfg["friction"]),
                           restitution=float(ball_cfg["restitution"]), category="Ball",
                           body_type=b2_dynamicBody, bullet=True, gravity_scale=float(ball_cfg["gravity_scale"]))
        ball.linearVelocity = b2Vec2(0.0, -28.0)                    # 2800 cm/s straight down
        ys = []
        for _ in range(900):                                          # 15 s: the bounces die out
            world.Step(1.0 / 60.0, 8, 3)
            ys.append(ball.position.y * 100.0)
        assert min(ys) >= FLOOR + R - 5.0                            # never into the block
        assert abs(ys[-1] - (FLOOR + R)) < 10.0                       # resting on the goal floor


# ---------------------------------------------------------------------------
# cars
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("team", ["blue", "orange"])
def test_a_grounded_car_cannot_drive_into_the_block(team):
    env = _env(team=team)
    car = env.cars[team]
    sign = 1.0 if team == "blue" else -1.0                         # drive toward the goal it faces
    car.reset(sign * (A - 600.0), 40.0, 0.0 if team == "blue" else math.pi)
    forward = np.asarray([2, 0, 1, 0, 0, 0], dtype=np.int64)      # full throttle + boost
    xs = []
    for _ in range(120):
        env.step(forward)
        xs.append(sign * car.pos[0])
    assert max(xs) <= A and max(xs) > A - 200.0                    # it reached the wall but never passed it


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_car_above_the_block_enters_and_stands_on_the_goal_floor(sign):
    env = _env(team="blue")
    car = env.cars["blue"]
    car.reset(sign * (A - 150.0), 950.0, 0.0)
    car.vel = [sign * 900.0, 0.0]
    entered = False
    for _ in range(90):
        env.step(IDLE)
        x, y = car.pos
        bottom = y + car._rotated_extents()[2]
        if sign * x > A:
            entered = True
            assert bottom >= FLOOR - 1.0                            # never below the goal floor
            assert sign * x <= B                                    # never through the back wall
    assert entered
    assert abs(car.pos[1] + car._rotated_extents()[2] - FLOOR) < 30.0   # resting on the block top


def test_v1_match_env_refuses_scfield():
    env = MatchEnv(arena="scfield", opponent="none")
    with pytest.raises(NotImplementedError):
        env.reset(seed=0)


# ---------------------------------------------------------------------------
# goal centres: observation == reward == opponents
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("team", ["blue", "orange"])
def test_goal_observations_match_hand_calculation_and_reward(team):
    env = ScreenEnv(arena="scfield", team=team, opponent="chaser", episode_seconds=10.0, max_goals=2)
    env.reset(seed=4)
    spec = env.spec
    assert env.bridge.field == "scfield"
    geo = env.bridge._geometry
    for t in ("blue", "orange"):
        assert geo["goal_centres"][t] == spec.goal_centre(t) == env.arena.goal_centres[t]
        assert geo["goal_zones"][t] == spec.goal_zone(t) == env.arena.goal_zones[t]
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(120):
        env.step(env.action_space.sample() if rng.random() < 0.5 else np.asarray([1, 0, 0, 0]))
        d = env.last_diagnostics
        if not d["calibration_valid"] or d["ball_cm"] is None or d["car_cm"] is None:
            continue
        layout = dict(zip(ObservationV2().layout, env.last_bridge_observation))
        a, ceiling = spec.half_width_cm, spec.ceiling_cm
        diag = math.hypot(a, ceiling)
        gx, gy = spec.goal_centre(env.opponent_team)
        ox, oy = spec.goal_centre(env.agent_team)
        cx, cy = d["car_cm"]
        bx, by = d["ball_cm"]
        tol = 2e-3
        dist = math.hypot(gx - cx, gy - cy)
        assert abs(layout["goal_dist"] - dist / diag) < tol
        assert abs(layout["goal_cos"] - (gx - cx) / dist) < tol and abs(layout["goal_sin"] - (gy - cy) / dist) < tol
        odist = math.hypot(ox - cx, oy - cy)
        assert abs(layout["own_goal_dist"] - odist / diag) < tol
        assert abs(layout["own_goal_cos"] - (ox - cx) / odist) < tol
        assert abs(layout["ball_goal_dist"] - math.hypot(gx - bx, gy - by) / diag) < tol
        checked += 1
    assert checked > 20
    # the reward's goal direction is towards the very same centre
    rx, ry = env.reward_fn._goal_direction(env)
    bx, by = env.ball_cm()
    gx, gy = spec.goal_centre(env.opponent_team)
    n = math.hypot(gx - bx, gy - by)
    assert abs(rx - (gx - bx) / n) < 1e-9 and abs(ry - (gy - by) / n) < 1e-9


def test_opponents_aim_at_the_same_goal_centre():
    import inspect

    from training import opponents

    src = inspect.getsource(opponents.ChaserBot.act)
    assert "env.arena.goal_centres" in src                         # the bots read the env's arena ...
    env = _env()
    assert env.arena.goal_centres == {t: scfield_spec().goal_centre(t) for t in ("blue", "orange")}


def test_the_legacy_bridge_contract_is_unchanged():
    assert ObservationBridge("blue").field == ObservationBridge.FIELD_LEGACY
    geo = ObservationBridge("orange")._geometry
    assert geo["goal_centres"] == {"blue": (-2566.1606, 374.0), "orange": (2566.1606, 374.0)}
    assert geo["half_width_cm"] == A and geo["arena_key"] == "basic"
    for arena in ("basic", "longfield"):
        env = ScreenEnv(arena=arena, team="blue", opponent="none")
        assert env.bridge.field == ObservationBridge.FIELD_LEGACY
    with pytest.raises(ValueError):
        ObservationBridge("blue", field="longfield")


# ---------------------------------------------------------------------------
# kickoff
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("team", ["blue", "orange"])
def test_kickoff_matches_the_measured_layouts(team):
    layouts = set()
    for seed in range(40):
        env = ActionV2Env(arena="scfield", team=team, opponent="none")
        env.reset(seed=seed)
        bx, by = env.ball_cm()
        k = env.kickoff_layout
        layouts.add(k["layout"])
        assert abs(bx - env.attack_dir * KICKOFF.ball_offset_toward_attacked_goal_cm) <= 30.0 + 0.01
        assert abs(by - (R + 3.0)) < 1.0
        agent = env.cars[env.agent_team].pos[0]
        opp = env.cars[env.opponent_team].pos[0]
        want = KICKOFF.agent_far_cm if k["layout"] == "far" else KICKOFF.agent_near_cm
        assert abs(abs(agent - bx) - want) < 0.01 and abs(abs(opp - bx) - want) < 0.01   # Box2D float32
        assert np.sign(agent - bx) == -env.attack_dir and np.sign(opp - bx) == env.attack_dir
        assert abs(agent) < A and abs(opp) < A
        assert k["opponent_spawn_is_assumption"] == (k["layout"] == "far")
    assert layouts == {"near", "far"}


def test_kickoff_after_a_goal_uses_the_same_layouts():
    env = _env(team="orange")
    _launch(env, -(A - 400.0), 1272.0, -1500.0, 250.0)             # orange scores in the blue goal
    goals, _ = _run(env, 90)
    assert goals and goals[0]["scorer"] == "orange"
    bx, _by = env.ball_cm()
    assert abs(bx - env.attack_dir * KICKOFF.ball_offset_toward_attacked_goal_cm) <= 30.0 + 1e-6
    assert env.kickoff_layout["layout"] in {"near", "far"}


# ---------------------------------------------------------------------------
# opponents can score through the raised opening
# ---------------------------------------------------------------------------
def test_the_strong_opponent_scores_through_the_raised_opening():
    """With the game-calibrated car (boost cap 1600, dodge 980 cm/s;
    GSB-SIM-MATCH-GAME.md) the scripted strong chaser scores far less often
    than with the old 2300 / 1850 values, so this runs long episodes on
    several seeds; every goal must still enter ABOVE the block."""
    goals = []
    for seed in range(1, 25):  # goals are rare with the game-calibrated car: search seeds
        if goals:
            break
        env = ActionV2Env(arena="scfield", team="orange", opponent="chaser_strong", episode_seconds=90.0,
                          max_goals=5)
        env.reset(seed=seed)
        prev = env.ball_cm()
        for _ in range(env.max_steps):
            _o, _r, term, trunc, info = env.step(IDLE)
            if info.get("goal"):
                goals.append((info.get("scorer"), prev))
            prev = env.ball_cm()
            if term or trunc:
                break
    assert goals, "the ball must be able to reach the raised opening in play"
    for _scorer, (x, y) in goals:
        assert y >= FLOOR + R - 30.0 and abs(x) >= A - 400.0        # entered above the block


# ---------------------------------------------------------------------------
# model contract
# ---------------------------------------------------------------------------
def test_dimensions_and_the_existing_checkpoint_contract():
    from actions.v3 import N_VEC
    from observations.v3 import OBS_V3_DIM
    from training.ppo import load_checkpoint

    assert OBS_V3_DIM == 52
    env = ScreenEnv(arena="scfield", team="orange", opponent="chaser", episode_seconds=5.0)
    obs, _ = env.reset(seed=2)
    assert obs.shape == (52,) and env.observation_space.shape == (52,)
    assert tuple(env.action_space.nvec) == tuple(N_VEC)
    if not CKPT.is_file():
        pytest.skip("checkpoint not present")
    before = hashlib.sha256(CKPT.read_bytes()).hexdigest()
    assert before == CKPT_SHA256
    policy, _opt, normaliser, _meta = load_checkpoint(CKPT, np.random.default_rng(0))
    assert policy.obs_dim == 52 and tuple(policy.action_dims) == tuple(N_VEC)
    actions, *_ = policy.act(normaliser.normalise(obs[None, :]), np.random.default_rng(0), greedy=True)
    env.step(actions[0])
    assert hashlib.sha256(CKPT.read_bytes()).hexdigest() == CKPT_SHA256


# ---------------------------------------------------------------------------
# Basic / LongField regression: byte-identical to the code before the change
# ---------------------------------------------------------------------------
def test_basic_and_longfield_are_unchanged():
    import importlib.util

    spec = importlib.util.spec_from_file_location("_field_fingerprint", ROOT / "tests" / "_field_fingerprint.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    all_fingerprints = mod.all_fingerprints

    baseline = json.loads((ROOT / "tests" / "baselines" / "field_regression_fingerprint_pre_scfield.json")
                          .read_text(encoding="utf-8"))["cases"]
    assert all_fingerprints() == baseline


def test_training_script_defaults_to_scfield_and_keeps_the_old_pool_selectable():
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_training_v2 as rt

    assert rt.DEFAULT_ARENAS == ("scfield",)
    assert rt.parse_arenas("basic,longfield") == ("basic", "longfield")
    with pytest.raises(ValueError):
        rt.parse_arenas("shortfield")
    fns = rt.build_env_fns(4, ("chaser",), 7, 5.0, 2, None, None)
    envs = [f() for f in fns]
    assert {e.spec.key for e in envs} == {"scfield"} and {e.agent_team for e in envs} == {"blue", "orange"}
    old = [f() for f in rt.build_env_fns(4, ("chaser",), 7, 5.0, 2, None, None, arenas=("basic", "longfield"))]
    assert [e.spec.key for e in old] == ["basic", "longfield", "basic", "longfield"]
