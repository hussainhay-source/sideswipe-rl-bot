"""The simulator matches the real game (docs/handoff/GSB-SIM-MATCH-GAME.md).

Air control, the turnaround, the dodge pre-hold rule, the rounded S.C. Field
corners (wall / ceiling driving), the game-fitted boost / dodge / coasting
values and the optional robustness switches (R1, R2, R4).
"""

from __future__ import annotations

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

from envs.screen_env import ScreenEnv  # noqa: E402
from mechanics.vehicle import DEFAULT_PARAMS, MechanicsVehicle  # noqa: E402

DT = 1.0 / 30.0


def _env(team: str = "orange", arena: str = "scfield") -> ScreenEnv:
    env = ScreenEnv(arena=arena, team=team, opponent="none", episode_seconds=60.0, max_goals=9)
    env.reset(seed=3)
    for fx in env.ball.fixtures:            # the ball never touches the car in these tests
        flt = fx.filterData
        flt.maskBits = 0
        fx.filterData = flt
    _park_ball(env)
    return env


def _park_ball(env):
    env.ball.transform = ((0.0, 25.0), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.ball.gravityScale = 0.0


def _raw(env, sx=0.0, sy=0.0, jump=False, boost=False, n=1):
    for _ in range(n):
        env._control_for = lambda _a, _c=(sx, sy, jump, boost): env.raw_control(*_c)
        env.step(np.array([1, 0, 0, 0]))
        _park_ball(env)


def _airborne(env, x=0.0, y=900.0, facing_right=True):
    car = env.agent_car
    car.set_pose(x, y, 0.0 if env.agent_team == "blue" else math.pi, 0.0, 300.0, 0.0,
                 jumps_used=1, grounded=False)
    want = 1.0 if facing_right else -1.0
    if car.facing != want:
        car.facing = want
        car.angle = 0.0
        car.body.transform = (car.body.position, 0.0)
    return car


def _nose(car):
    return car.forward


# ---------------------------------------------------------------------------
# A. air control
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("team", ["blue", "orange"])
def test_stick_up_points_the_nose_up_and_holds_it(team):
    env = _env(team)
    car = _airborne(env, y=1200.0)
    _raw(env, 0.0, 1.0, n=6)                       # 0.2 s
    mid = math.degrees(math.atan2(_nose(car)[1], _nose(car)[0]))
    _raw(env, 0.0, 1.0, n=12)                      # 0.6 s in total
    nose = _nose(car)
    assert 20.0 < mid < 85.0                        # turning, not instant (~0.3 s to vertical)
    assert nose[1] > 0.97, nose                     # nose up
    held = car.logical_angle
    _raw(env, 0.0, 1.0, n=6)
    assert abs(car.logical_angle - held) < 0.05     # holds the target


@pytest.mark.parametrize("team", ["blue", "orange"])
def test_stick_down_points_the_nose_down(team):
    env = _env(team)
    car = _airborne(env, y=1500.0)
    _raw(env, 0.0, -1.0, n=18)
    assert _nose(car)[1] < -0.97


@pytest.mark.parametrize("team", ["blue", "orange"])
def test_stick_behind_the_nose_turns_the_car_around(team):
    env = _env(team)
    car = _airborne(env, y=1200.0, facing_right=False)
    angle0 = car.angle
    _raw(env, 1.0, 0.0, n=1)
    assert car.facing == 1.0 and car.last_action_events.get("turnaround")
    assert abs(car.angle - angle0) < 1e-6           # a yaw turn: the roof stays
    _raw(env, 1.0, 0.0, n=12)
    assert _nose(car)[0] > 0.97                     # faces the stick, flat
    assert car.turn_count == 1


def test_no_stick_no_rotation():
    env = _env("orange")
    car = _airborne(env, y=1200.0)
    a0 = car.logical_angle
    _raw(env, 0.0, 0.0, n=20)
    assert abs(car.logical_angle - a0) < 1e-3


def test_air_control_rate_never_exceeds_air_roll_speed():
    env = _env("blue")
    car = _airborne(env, y=1500.0)
    rates = []
    for _ in range(15):
        _raw(env, 0.0, -1.0)
        rates.append(abs(car.angvel))
    assert max(rates) <= math.radians(525.0) + 1e-6


# ---------------------------------------------------------------------------
# dodge: the direction must already be held (GSB-PHYSICS-PROBE.md)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("team", ["blue", "orange"])
@pytest.mark.parametrize("sx", [1.0, -1.0])
def test_dodge_needs_the_direction_held_first(team, sx):
    env = _env(team)
    car = _airborne(env, y=900.0)
    _raw(env, sx, 0.0, jump=True)                   # direction and Jump in the same frame
    assert car.last_action_events.get("double_jump") and not car.last_action_events.get("dodge")

    env = _env(team)
    car = _airborne(env, y=900.0)
    _raw(env, sx, 0.0, n=6)                         # the live bridge's six-frame pre-hold
    _raw(env, sx, 0.0, jump=True)
    assert car.last_action_events.get("dodge")
    assert math.copysign(1.0, car.vel[0]) == sx
    assert abs(car.vel[0]) == pytest.approx(DEFAULT_PARAMS.dodge_speed, rel=0.02)


def test_the_policy_dodge_through_the_bridge_still_works():
    env = _env("orange")
    car = _airborne(env, y=900.0)
    env._jump_held = False
    for _ in range(7):
        env.step((1, 1, 0, 4))                      # V3 dodge left: 6 pre-hold frames + Jump
        _park_ball(env)
    assert car.last_action_events.get("dodge") and car.vel[0] < -900.0


def test_partial_prehold_is_a_seeded_coin_flip():
    outcomes = []
    for seed in range(40):
        env = ScreenEnv(arena="scfield", team="orange", opponent="none", episode_seconds=10.0)
        env.reset(seed=seed)
        car = _airborne(env, y=900.0)
        _raw(env, 1.0, 0.0, n=4)                    # 3 frames held before the press
        _raw(env, 1.0, 0.0, jump=True)
        outcomes.append(bool(car.last_action_events.get("dodge")))
    share = sum(outcomes) / len(outcomes)
    assert 0.2 < share < 0.75                       # game: 7 of 15 with 3 frames
    # and it replays exactly
    env = ScreenEnv(arena="scfield", team="orange", opponent="none", episode_seconds=10.0)
    env.reset(seed=0)
    car = _airborne(env, y=900.0)
    _raw(env, 1.0, 0.0, n=4)
    _raw(env, 1.0, 0.0, jump=True)
    assert bool(car.last_action_events.get("dodge")) == outcomes[0]


# ---------------------------------------------------------------------------
# turnaround on the ground; boost goes along the stick
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("team", ["blue", "orange"])
@pytest.mark.parametrize("sx", [1.0, -1.0])
def test_boost_moves_the_car_toward_the_stick_from_rest(team, sx):
    env = _env(team)
    car = env.agent_car
    car.set_pose(0.0, 30.0, 0.0 if team == "blue" else math.pi, jumps_used=0, grounded=True)
    x0 = car.to_cm()[0]
    _raw(env, sx, 0.0, boost=True, n=30)            # 1 s
    dx = car.to_cm()[0] - x0
    assert sx * dx > 900.0, dx                      # the old sim barely moved (boost fought a reverse)
    assert car.forward[0] * sx > 0.99


def test_ground_turnaround_has_a_short_standstill():
    env = _env("orange")                            # faces left
    car = env.agent_car
    car.set_pose(0.0, 30.0, math.pi, jumps_used=0, grounded=True)
    _raw(env, 1.0, 0.0, n=3)
    assert car.facing == 1.0 and abs(car.vel[0]) < 1.0      # turning: no drive yet
    _raw(env, 1.0, 0.0, n=6)
    assert car.vel[0] > 300.0


def test_boost_cap_and_coasting():
    env = _env("blue")
    car = env.agent_car
    car.set_pose(-1500.0, 30.0, 0.0, jumps_used=0, grounded=True)
    _raw(env, 1.0, 0.0, boost=True, n=27)
    assert car.vel[0] == pytest.approx(DEFAULT_PARAMS.boost_cap, abs=1.0)
    v = [car.vel[0]]
    for _ in range(4):
        _raw(env, 0.0, 0.0, n=8)
        v.append(car.vel[0])
    assert all(a > b for a, b in zip(v, v[1:]))     # coasting slows the car
    assert v[1] < 0.75 * v[0] and v[-1] < 0.25 * v[0]      # ~0.4 s time constant at speed


# ---------------------------------------------------------------------------
# B. rounded corners: wall and ceiling driving
# ---------------------------------------------------------------------------
def test_scfield_outline_has_rounded_corners_and_the_goal_is_intact():
    from envs.scfield_arena import scfield_spec

    s = scfield_spec()
    arcs = s.corner_arcs()
    assert len(arcs) == 4
    radii = sorted(round(a[2], 2) for a in arcs)
    assert radii == [339.35, 339.35, 390.0, 390.0]
    chain = s.outline()[0]
    for cx, cy, r, sx, sy in arcs:              # every arc vertex is on its circle
        pts = [(x, y) for x, y in chain if sx * (x - cx) >= -1e-6 and sy * (y - cy) >= -1e-6
               and abs(math.hypot(x - cx, y - cy) - r) < 1e-6]
        assert len(pts) >= 17
    assert s.goal_zone("orange") == (s.half_width_cm, s.goal_back_cm, 748.0, 1796.31)


@pytest.mark.parametrize("team", ["blue", "orange"])
def test_boosting_into_the_wall_climbs_it_and_reaches_the_ceiling(team):
    env = _env(team)
    car = env.agent_car
    car.set_pose(0.0, 30.0, 0.0 if team == "blue" else math.pi, jumps_used=0, grounded=True)
    ys, on_wall, inside = [], 0, True
    from envs.scfield_arena import scfield_spec

    arcs = scfield_spec().corner_arcs()
    for k in range(120):
        sy = 1.0 if car.pos[0] > 1900.0 else 0.0
        _raw(env, 0.0 if sy else 1.0, sy, boost=True)
        ys.append(car.pos[1])
        if car.grounded and abs(car.normal[0] + 1.0) < 0.05:
            on_wall += 1
        c, s = math.cos(car.angle), math.sin(car.angle)
        for lx, ly in car._poly_local:
            vx = car.pos[0] + c * lx - s * ly
            vy = car.pos[1] + s * lx + c * ly
            for cx, cy, r, ax, ay in arcs:
                if ax * (vx - cx) > 0 and ay * (vy - cy) > 0 and math.hypot(vx - cx, vy - cy) > r + 1.0:
                    inside = False
    assert on_wall > 5                               # wheels on the right wall
    assert max(ys) > 2400.0                          # up to the ceiling
    assert inside                                    # never through the quarter pipes


def test_a_flat_ceiling_holds_the_car_for_a_moment_only():
    env = _env("blue")
    car = env.agent_car
    # upside down on the ceiling, driving left
    car.set_pose(800.0, 2683.4106 - 30.0, math.pi, -1200.0, 0.0, 0.0, jumps_used=0, grounded=True)
    held = 0
    for k in range(60):
        _raw(env, -1.0, 0.0)
        if car.grounded and car.normal[1] < -0.9:
            held += 1
        else:
            break
    assert 12 <= held <= 30                          # 0.4-1.0 s (probe: ~0.7 s)
    _raw(env, 0.0, 0.0, n=20)
    assert car.pos[1] < 2400.0                       # then it falls


def test_released_on_the_wall_the_car_slides_down():
    env = _env("blue")
    car = env.agent_car
    # the wall above the goal opening (1796) and below the upper corner (2344)
    car.set_pose(2129.4575 - 30.0, 2100.0, math.pi / 2.0, 0.0, 0.0, 0.0, jumps_used=0, grounded=True)
    _raw(env, 1.0, 0.0, n=15)                        # stick into the wall: held
    y_held = car.pos[1]
    assert abs(y_held - 2100.0) < 20.0
    _raw(env, 0.0, 0.0, n=30)                        # released: slides
    assert car.pos[1] < y_held - 150.0


def test_ball_rolls_up_the_quarter_pipe():
    env = ScreenEnv(arena="scfield", team="orange", opponent="none", episode_seconds=10.0)
    env.reset(seed=0)
    for t in env.cars:
        env.cars[t].set_pose(-1000.0 if t == "blue" else -600.0, 30.0, 0.0 if t == "blue" else math.pi,
                             jumps_used=0, grounded=True)
    env.ball.transform = ((14.0, 1.5), 0.0)
    env.ball.linearVelocity = b2Vec2(15.0, 0.0)
    env.ball.angularVelocity = 0.0
    ys = []
    for _ in range(30):
        env._control_for = lambda _a: env.raw_control(0.0, 0.0, False, False)
        env.step(np.array([1, 0, 0, 0]))
        ys.append(env.ball_cm()[1])
    assert max(ys) > 350.0                           # rose along the curve instead of bouncing flat


# ---------------------------------------------------------------------------
# the probe replay (scripts/validate_sim_vs_game.py)
# ---------------------------------------------------------------------------
def test_probe_replay_reproduces_the_key_game_numbers():
    sys.path.insert(0, str(ROOT / "scripts"))
    import validate_sim_vs_game as v

    path = v.PROBE_DIR / v.PROBES["air"]
    if not path.is_file():
        pytest.skip("probe recordings not present")
    probe = v.load_probe("air", path)
    sim = v.replay(probe)
    for trial in ("air_up_0", "air_up_1"):
        onset = probe.trials[trial] + 0.4
        g = v.aspect_metrics(probe.frame_el, probe.frame_aspect, onset)
        s = v.aspect_metrics(sim.aspect_t, sim.aspect, onset)
        assert abs(g["t_vertical"] - s["t_vertical"]) < 0.12
        assert s["late_aspect"] < 0.6 and g["late_aspect"] < 0.6


# ---------------------------------------------------------------------------
# E. robustness switches
# ---------------------------------------------------------------------------
def _build(**kw):
    from rewards.v3 import RewardV3
    from training.rollout import build_screen_env

    return build_screen_env(arena="scfield", team="orange", episode_seconds=4.0, max_goals=2,
                            reward_fn=RewardV3(), opponent_kind="chaser", projector_seed=9,
                            action_repeat=3, **kw)


def _rollout(env, seed=21, n=25):
    obs, info = env.reset(seed=seed)
    out = [obs.copy()]
    rng = np.random.default_rng(1)
    for _ in range(n):
        a = [int(rng.integers(0, k)) for k in (3, 2, 2, 5)]
        obs, r, term, trunc, info = env.step(a)
        out.append(obs.copy())
        if term or trunc:
            break
    return out, info


def test_switches_off_build_the_same_env_as_before():
    from envs.live_conditions import LiveConditionsEnv
    from envs.sim_robustness import SimRobustnessEnv

    plain = _build()
    zero = _build(physics_randomization=0.0, obs_noise=0.0, act_delay_max_steps=0, decision_jitter=0.0)
    assert isinstance(plain, LiveConditionsEnv) and isinstance(zero, LiveConditionsEnv)
    assert not isinstance(plain.env, SimRobustnessEnv)
    a, _ = _rollout(plain)
    b, _ = _rollout(zero)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_physics_randomisation_is_seeded_shared_and_in_range():
    from envs.sim_robustness import PHYSICS_RANGES

    env = _build(physics_randomization=1.0)
    _o, info = env.reset(seed=5)
    draw = info["physics_draw"]
    for name, (lo, hi) in PHYSICS_RANGES.items():
        assert lo - 1e-9 <= draw["vehicle"][name] <= hi + 1e-9
    cars = env.env.env.cars
    assert cars["blue"].params == cars["orange"].params
    assert cars["blue"].params.boost_cap == pytest.approx(DEFAULT_PARAMS.boost_cap * draw["vehicle"]["boost_cap"])
    assert 0.6 <= env.env.env.listener.ball_static_restitution <= 0.9
    _o, info2 = env.reset(seed=5)
    assert info2["physics_draw"] == draw
    _o, info3 = env.reset(seed=6)
    assert info3["physics_draw"] != draw
    half = _build(physics_randomization=0.5)
    _o, info4 = half.reset(seed=5)
    for name in PHYSICS_RANGES:
        assert info4["physics_draw"]["vehicle"][name] - 1.0 == pytest.approx(
            0.5 * (draw["vehicle"][name] - 1.0))


def test_action_delay_and_decision_jitter():
    env = _build(act_delay_max_steps=2, decision_jitter=1.0)
    seen = set()
    for seed in range(12):
        env.reset(seed=seed)
        seen.add(env.act_delay_steps)
        reps = set()
        for _ in range(6):
            env.step([2, 0, 1, 0])
            reps.add(env.last_repeat)
        assert reps <= {2, 4} and reps
    assert seen == {0, 1, 2}
    # delayed keys: with d steps of latency the first d steps are neutral
    env = _build(act_delay_max_steps=2)
    for seed in range(20):
        env.reset(seed=seed)
        if env.act_delay_steps == 2:
            break
    car = env.env.agent_car
    x0 = car.to_cm()[0]
    env.env.step([2, 0, 1, 0])          # bypass the wrapper: moves at once
    moved_direct = abs(car.to_cm()[0] - x0)
    env.reset(seed=seed)
    car = env.env.agent_car
    x0 = car.to_cm()[0]
    env.action_repeat = 1
    env.step([2, 0, 1, 0])
    assert abs(car.to_cm()[0] - x0) < 1.0 < moved_direct


def test_observation_noise_is_seeded_and_reaches_the_bridge():
    a = _build(obs_noise=1.0)
    b = _build(obs_noise=1.0)
    ra, ia = _rollout(a, seed=4)
    rb, ib = _rollout(b, seed=4)
    assert all(np.array_equal(x, y) for x, y in zip(ra, rb))
    assert 5.0 <= a.env.projector.position_noise_cm[0] <= 10.0
    plain, _ = _rollout(_build(), seed=4)
    assert not all(np.array_equal(x, y) for x, y in zip(ra, plain))


def test_config_switches_and_live_v6():
    from training.config import EnvConfig, TrainConfig, load_config

    assert EnvConfig().physics_randomization == 0.0 and EnvConfig().act_delay_max_steps == 0
    cfg = load_config(ROOT / "training" / "configs" / "live_v6.json")
    v5 = json.loads((ROOT / "training" / "configs" / "live_v5m.json").read_text(encoding="utf-8"))
    v6 = json.loads((ROOT / "training" / "configs" / "live_v6.json").read_text(encoding="utf-8"))
    assert cfg.env.physics_randomization == 0.5 and cfg.env.obs_noise == 1.0
    assert cfg.env.act_delay_max_steps == 2 and cfg.env.decision_jitter == 0.4
    for key in set(v5["env"]):
        assert v6["env"][key] == v5["env"][key]
    bad = dict(v6)
    bad["env"] = dict(v6["env"], physics_randomization=2.0)
    with pytest.raises(Exception):
        TrainConfig.from_dict(bad)


def test_parallel_matches_serial_with_the_switches_on():
    from training.parallel_slots import ParallelSlotManager, build_env_from_spec
    from training.rollout import SlotManager, derive_seed

    def spec(slot, entry_id, team):
        common = dict(arena="scfield", team=team, episode_seconds=1.0, max_goals=2,
                      projector_seed=derive_seed(slot.seed, 13), action_repeat=3,
                      obs_delay_max_steps=2, obs_drop_max=0.2, heading_mode="window",
                      velocity_mode="frame", stop_frac_max=0.4, random_start_prob=0.5,
                      physics_randomization=0.5, obs_noise=1.0, act_delay_max_steps=2,
                      decision_jitter=0.4)
        reward = dict(hold_mode="potential", hold_potential=0.3, hold_gamma=0.995,
                      shot_proxy_legacy_units=False)
        return {"common": common, "reward": reward, "opponent": {"kind": "scripted", "scripted_kind": entry_id}}

    kinds = ("chaser", "keeper", "scripted")

    def choose(slot_index, episode):
        seed = derive_seed(7, slot_index, episode)
        return kinds[(slot_index + episode) % 3], ("orange", "blue")[seed % 2], seed

    def run(manager, steps=20):
        rng = np.random.default_rng(0)
        manager.ensure_started()
        trace = [manager.observations().copy()]
        for _ in range(steps):
            actions = np.stack([rng.integers(0, n, size=len(manager.slots)) for n in (3, 2, 2, 5)], axis=1)
            obs, r, d, _infos = manager.step(actions)
            trace.append((obs.copy(), r.copy(), d.copy()))
        return trace

    cache: dict = {}
    serial = SlotManager(2, lambda s, e, t: build_env_from_spec(spec(s, e, t), cache), choose)
    par = ParallelSlotManager(2, spec, choose, workers=2)
    try:
        ts, tp = run(serial), run(par)
        assert np.array_equal(ts[0], tp[0])
        for a, b in zip(ts[1:], tp[1:]):
            assert all(np.array_equal(x, y) for x, y in zip(a, b))
    finally:
        par.close()


def test_vehicle_params_scaling():
    p = DEFAULT_PARAMS.scaled(boost_cap=1.1, dodge_speed=0.9)
    assert p.boost_cap == pytest.approx(DEFAULT_PARAMS.boost_cap * 1.1)
    assert p.dodge_speed == pytest.approx(DEFAULT_PARAMS.dodge_speed * 0.9)
    with pytest.raises(KeyError):
        DEFAULT_PARAMS.scaled(nonsense=1.0)
    assert isinstance(DEFAULT_PARAMS.boost_cap, float) and MechanicsVehicle is not None
