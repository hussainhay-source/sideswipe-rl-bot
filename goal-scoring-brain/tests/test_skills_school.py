"""The skills school (docs/handoff/GSB-SKILLS-SCHOOL.md): off = before,
every drill starts and ends by its rules, deterministic per seed, the level
tracker, and an exact trainer resume with the school on."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from envs.screen_env import ScreenEnv
from envs.skills_school import (DRILL_SECONDS, FAIL_PENALTY, SCHOOL_DRILLS, SUCCESS_BONUS, LevelTracker,
                                normalise_school)

ROOT = Path(__file__).resolve().parents[1]


def school_env(drill: str, level: int = 2, team: str = "blue", opponent: str = "none") -> ScreenEnv:
    env = ScreenEnv(arena="scfield", team=team, opponent=opponent, episode_seconds=120.0, max_goals=99)
    env.set_school({"drill_prob": 1.0, "weights": {drill: 1.0}, "levels": {drill: level}})
    return env


def run_episode(env: ScreenEnv, seed: int, action_seed: int = 0, max_steps: int = 2000):
    obs, info = env.reset(seed=seed)
    rng = np.random.default_rng(action_seed)
    trace, ret = [np.asarray(obs).copy()], 0.0
    for _ in range(max_steps):
        obs, r, term, trunc, info = env.step(rng.integers([3, 2, 2, 5]))
        trace.append(np.asarray(obs).copy())
        ret += r
        if term or trunc:
            return info, ret, trace
    raise AssertionError("the drill never ended")


# ----------------------------------------------------------------------
def test_off_means_no_draw_and_the_old_configs_keep_their_sha256():
    from training.config import load_config
    from training.rollout import EpisodeSlot

    a = ScreenEnv(arena="scfield", team="blue", opponent="none", episode_seconds=10.0, max_goals=99)
    b = ScreenEnv(arena="scfield", team="blue", opponent="none", episode_seconds=10.0, max_goals=99)
    b.set_school(None)
    oa, _ = a.reset(seed=5)
    ob, _ = b.reset(seed=5)
    assert np.array_equal(oa, ob) and a.school_state is None and b.school_state is None
    assert load_config(ROOT / "training/configs/live_v8c.json").sha256().startswith("9cfee4d8cb91")
    run_cfg = json.loads((ROOT / "tests/baselines/live_v8c_run_config.json").read_text())
    from training.config import TrainConfig

    assert TrainConfig.from_dict(run_cfg).sha256().startswith("d54ed447195f")
    assert "extra" not in EpisodeSlot(0).state_dict()


def test_bad_school_settings_are_rejected():
    with pytest.raises(ValueError):
        normalise_school({"weights": {"no_such_drill": 1.0}})
    with pytest.raises(ValueError):
        normalise_school({"drill_prob": 1.5, "weights": {"school_save": 1.0}})
    with pytest.raises(ValueError):
        normalise_school({"weights": {"school_save": 1.0}, "levels": {"school_save": 4}})
    with pytest.raises(ValueError):
        normalise_school({"drill_prob": 0.5, "weights": {}})
    s = normalise_school({"weights": {"school_attack": 2.0}})
    assert s["drill_prob"] == 0.75 and s["levels"]["school_attack"] == 1 and s["weights"]["school_save"] == 0.0


@pytest.mark.parametrize("drill", SCHOOL_DRILLS)
@pytest.mark.parametrize("team", ["blue", "orange"])
def test_every_drill_starts_and_ends_within_its_time(drill, team):
    from envs.match_env import DT

    env = school_env(drill, level=3, team=team)
    info, _ret, _ = run_episode(env, seed=321)
    sch = info["school"]
    assert sch["drill"] == drill and sch["level"] in (1, 2, 3)
    assert sch["result"] in ("success", "fail", "timeout")
    limit = DRILL_SECONDS[drill] or 6.0
    assert env.steps <= int(round(limit / DT)) + 1
    # nothing overlaps at the start: both cars clear of each other
    env.reset(seed=321)
    au = float(env.agent_car.to_cm()[0])
    ou = float(env.opponent_car.to_cm()[0])
    ay, oy = float(env.agent_car.to_cm()[1]), float(env.opponent_car.to_cm()[1])
    assert abs(au - ou) >= 299.0 or abs(ay - oy) > 300.0


@pytest.mark.parametrize("drill", SCHOOL_DRILLS)
def test_drills_are_deterministic_per_seed(drill):
    i1, r1, t1 = run_episode(school_env(drill), seed=77, action_seed=3)
    i2, r2, t2 = run_episode(school_env(drill), seed=77, action_seed=3)
    assert i1["school"] == i2["school"] and r1 == r2 and len(t1) == len(t2)
    assert all(np.array_equal(x, y) for x, y in zip(t1, t2))


def test_a_goal_for_is_a_success_and_pays_the_bonus_on_top():
    from Box2D import b2Vec2
    from sideswipe.world import to_m, vec_to_m

    env = school_env("school_attack", level=1)
    env.reset(seed=4)
    gx, gy = env.arena.goal_centres[env.opponent_team][:2]
    env.ball.transform = (vec_to_m(float(gx), float(gy)), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    _o, r, term, trunc, info = env.step(np.array([1, 0, 0, 0]))
    assert term and not trunc and info["school"]["result"] == "success"
    assert info["reward_breakdown"]["school"] == pytest.approx(SUCCESS_BONUS)
    assert r > 12.0


def test_a_goal_against_fails_a_save():
    from Box2D import b2Vec2
    from sideswipe.world import vec_to_m

    env = school_env("school_save", level=2)
    env.reset(seed=4)
    gx, gy = env.arena.goal_centres[env.agent_team][:2]
    env.ball.transform = (vec_to_m(float(gx), float(gy)), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    _o, r, term, _t, info = env.step(np.array([1, 0, 0, 0]))
    assert term and info["school"]["result"] == "fail"
    assert info["reward_breakdown"]["school"] == pytest.approx(-FAIL_PENALTY)
    assert r < -12.0


def test_the_ball_on_the_floor_ends_keep_up():
    from Box2D import b2Vec2
    from sideswipe.world import vec_to_m

    env = school_env("school_keep_up", level=1)
    env.reset(seed=8)
    d = float(env.attack_dir)
    au = d * float(env.agent_car.to_cm()[0])                  # agent frame
    flat = float(env.half_width) - 410.0
    bu = min(au + 700.0, flat - 100.0)                        # on the floor, clear of the car
    env.ball.transform = (vec_to_m(d * bu, 152.0), 0.0)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    _o, _r, term, _t, info = env.step(np.array([1, 0, 0, 0]))
    assert term and info["school"]["result"] == "fail"


def test_drills_are_mixed_with_full_matches():
    env = ScreenEnv(arena="scfield", team="blue", opponent="none", episode_seconds=10.0, max_goals=99)
    env.set_school({"drill_prob": 0.75, "weights": {d: 1.0 for d in SCHOOL_DRILLS}})
    drills = sum(env.reset(seed=s)[1].get("school") is not None for s in range(400))
    assert 0.68 < drills / 400 < 0.82


def test_the_level_tracker_moves_up_and_down():
    t = LevelTracker(normalise_school({"weights": {"school_save": 1.0}, "window": 10}))
    assert t.level["school_save"] == 1
    for _ in range(10):
        t.record("school_save", 1, "success")
    assert t.level["school_save"] == 2
    t.record("school_save", 1, "fail")            # an episode of an old level does not count
    assert len(t.recent["school_save"]) == 0
    for _ in range(10):
        t.record("school_save", 2, "fail")
    assert t.level["school_save"] == 1
    s = t.state_dict()
    t2 = LevelTracker(normalise_school({"weights": {"school_save": 1.0}, "window": 10}))
    t2.load_state_dict(json.loads(json.dumps(s)))
    assert t2.levels() == t.levels() and t2.changes == t.changes


def test_trainer_resume_is_exact_with_the_school_on(tmp_path: Path):
    from scripts.train_league import LeagueTrainer
    from test_training_checkpoints import tiny_config

    quiet = lambda *_: None  # noqa: E731
    base = tiny_config(iterations=6)
    school = {"drill_prob": 0.8, "weights": {d: 1.0 for d in SCHOOL_DRILLS}, "window": 2,
              "up": 0.5, "down": 0.5}
    cfg = replace(base, env=replace(base.env, arena="scfield", episode_seconds=20.0, action_repeat=3,
                                    school=normalise_school(school)))
    a = LeagueTrainer.new_run(cfg, tmp_path / "a", stamp="x", log=quiet)
    a.run()
    b = LeagueTrainer.new_run(cfg, tmp_path / "b", stamp="x", log=quiet)
    b.run(max_iterations=3)
    run_b = b.run_dir
    del b
    resumed = LeagueTrainer.resume(run_b, log=quiet)
    resumed.run()
    assert np.array_equal(a.policy.get_flat(), resumed.policy.get_flat())
    assert a.school.levels() == resumed.school.levels()
    rows = [json.loads(line) for line in (a.run_dir / "metrics.jsonl").read_text().splitlines()]
    rows = [r for r in rows if "school" in r]
    assert rows and sum(sum(v["n"] for v in r["school"]["episodes"].values()) for r in rows) > 0


# ----------------------------------------------------------------------
# V9b: level mix and aerial touches
# ----------------------------------------------------------------------
V9B_MIX = {"1": {"1": 0.7, "2": 0.2, "3": 0.1}, "2": {"1": 0.2, "2": 0.6, "3": 0.2},
           "3": {"1": 0.1, "2": 0.2, "3": 0.7}}


def test_the_level_mix_draws_harder_levels_at_level_one():
    env = ScreenEnv(arena="scfield", team="blue", opponent="none", episode_seconds=10.0, max_goals=99)
    env.set_school({"drill_prob": 1.0, "weights": {"school_attack": 1.0}, "mix": V9B_MIX})
    levels = [env.reset(seed=s)[1]["school"]["level"] for s in range(300)]
    share = {lv: levels.count(lv) / 300 for lv in (1, 2, 3)}
    assert 0.6 < share[1] < 0.8 and 0.12 < share[2] < 0.28 and 0.04 < share[3] < 0.17


def test_no_mix_key_keeps_the_old_draws():
    a = school_env("school_attack", level=2)
    b = ScreenEnv(arena="scfield", team="blue", opponent="none", episode_seconds=120.0, max_goals=99)
    b.set_school({"drill_prob": 1.0, "weights": {"school_attack": 1.0}, "levels": {"school_attack": 2},
                  "air_touch": 0.0})
    for s in range(20):
        assert np.array_equal(a.reset(seed=s)[0], b.reset(seed=s)[0])


def test_bad_mix_or_air_touch_is_rejected():
    with pytest.raises(ValueError):
        normalise_school({"weights": {"school_attack": 1.0}, "mix": {"1": {"4": 1.0}}})
    with pytest.raises(ValueError):
        normalise_school({"weights": {"school_attack": 1.0}, "air_touch": -1.0})


def test_an_air_touch_pays_a_capped_bonus(monkeypatch):
    from envs import skills_school
    from types import SimpleNamespace

    env = school_env("school_keep_up", level=1)
    env.set_school({"drill_prob": 1.0, "weights": {"school_keep_up": 1.0}, "air_touch": 0.5,
                    "air_touch_max": 2})
    env.reset(seed=8)
    env.agent_car.grounded = False
    env.listener.new_contacts = [SimpleNamespace(team=env.agent_team)]
    paid = []
    for _ in range(4):
        info = {"goal": False, "reward_breakdown": {}}
        r = skills_school.judge(env, 0.0, info)
        paid.append(r)
        if env.school_state is None or env._terminated:
            break
    assert paid[:2] == [0.5, 0.5] and all(v == 0.0 for v in paid[2:])


# ----------------------------------------------------------------------
# V9d: learning-potential (adaptive) drill weights
# ----------------------------------------------------------------------
def test_adaptive_is_validated_and_optional():
    assert "adaptive" not in normalise_school({"weights": {"school_save": 1.0}})
    assert normalise_school({"weights": {"school_save": 1.0}, "adaptive": 0.75})["adaptive"] == 0.75
    with pytest.raises(ValueError):
        normalise_school({"weights": {"school_save": 1.0}, "adaptive": 1.5})


def test_adaptive_weights_favour_intermediate_success():
    t = LevelTracker(normalise_school({"weights": {d: 1.0 for d in SCHOOL_DRILLS}, "window": 200}))
    base = {d: 10.0 for d in SCHOOL_DRILLS}
    assert t.weights(base, 0.75) == base                      # no results yet: neutral
    for _ in range(100):
        t.recent["school_attack"].append(1); t.recent["school_attack"].append(0)   # p = 0.5
        t.recent["school_save"].append(0); t.recent["school_save"].append(0)       # p = 0
    for i in range(100):
        t.recent["school_dribble"].append(1 if i % 10 else 0)                       # p = 0.9
    w = t.weights(base, 0.75)
    assert w["school_attack"] == pytest.approx(10.0)
    assert w["school_save"] == pytest.approx(10.0 * (0.25 + 0.75 * 0.1))
    assert w["school_dribble"] == pytest.approx(10.0 * (0.25 + 0.75 * 0.36))
    assert w["school_attack"] > w["school_dribble"] > w["school_save"] > 0.0


def test_trainer_resume_is_exact_with_adaptive_weights(tmp_path: Path):
    from scripts.train_league import LeagueTrainer
    from test_training_checkpoints import tiny_config

    quiet = lambda *_: None  # noqa: E731
    base = tiny_config(iterations=6)
    school = {"drill_prob": 0.8, "weights": {d: 1.0 for d in SCHOOL_DRILLS}, "window": 4,
              "up": 0.9, "down": 0.0, "adaptive": 0.75}
    cfg = replace(base, env=replace(base.env, arena="scfield", episode_seconds=20.0, action_repeat=3,
                                    school=normalise_school(school)))
    a = LeagueTrainer.new_run(cfg, tmp_path / "a", stamp="x", log=quiet)
    a.run()
    b = LeagueTrainer.new_run(cfg, tmp_path / "b", stamp="x", log=quiet)
    b.run(max_iterations=3)
    run_b = b.run_dir
    del b
    resumed = LeagueTrainer.resume(run_b, log=quiet)
    resumed.run()
    assert np.array_equal(a.policy.get_flat(), resumed.policy.get_flat())
    rows = [json.loads(line) for line in (a.run_dir / "metrics.jsonl").read_text().splitlines()]
    rows = [r for r in rows if "school" in r]
    assert rows and all("weights" in r["school"] for r in rows)


def test_v9e_adaptive_floor():
    from envs.skills_school import LevelTracker, normalise_school, SCHOOL_DRILLS
    import pytest as _pt
    with _pt.raises(ValueError):
        normalise_school({"weights": {d: 10.0 for d in SCHOOL_DRILLS}, "adaptive_floor": {"school_air_run": 1.0}})
    with _pt.raises(ValueError):
        normalise_school({"weights": {d: 10.0 for d in SCHOOL_DRILLS}, "adaptive": 0.75, "adaptive_floor": {"school_air_run": 1.5}})
    with _pt.raises(ValueError):
        normalise_school({"weights": {d: 10.0 for d in SCHOOL_DRILLS}, "adaptive": 0.75, "adaptive_floor": {"nope": 1.0}})
    s = normalise_school({"weights": {d: 10.0 for d in SCHOOL_DRILLS}, "adaptive": 0.75, "adaptive_floor": {"school_air_run": 1.0}})
    assert s["adaptive_floor"] == {"school_air_run": 1.0}
    tr = LevelTracker(s)
    for d in SCHOOL_DRILLS:
        tr.recent[d].extend([1] * 2 + [0] * 28)   # p ~ 0.067: low potential
    base = {d: 10.0 for d in SCHOOL_DRILLS}
    w0 = tr.weights(base, 0.75)
    w1 = tr.weights(base, 0.75, s["adaptive_floor"])
    assert w1["school_air_run"] == 10.0 and w0["school_air_run"] < 6.0
    assert all(w1[d] == w0[d] for d in SCHOOL_DRILLS if d != "school_air_run")


def test_v9f_real_states_drill():
    from envs.skills_school import OPTIONAL_DRILLS, REAL_LEVELS, load_real_states, normalise_school
    states = load_real_states()
    assert {s["kind"] for s in states} == {"high", "counter"} and any(s["conceded"] for s in states)
    assert "school_real" not in normalise_school({"weights": {"school_save": 1.0}})["weights"]
    assert "school_real" in OPTIONAL_DRILLS and set(REAL_LEVELS) == {1, 2, 3}
    env = school_env("school_real", level=3, team="orange", opponent="none")
    for seed in range(12):
        env.reset(seed=seed)
        assert env.school_state["drill"] == "school_real"
        bx, by = env.ball_cm()
        assert abs(bx) < env.spec.goal_back_cm and 0.0 < by < env.spec.ceiling_cm
