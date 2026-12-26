"""GSB-DRILLS.md: the checked drill starts are opt-in and change nothing by default."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.match_env import DT  # noqa: E402
from envs.screen_env import ScreenEnv, load_drill_table  # noqa: E402
from training.config import ConfigError, TrainConfig, load_config  # noqa: E402

NEUTRAL = np.array([1, 0, 0, 0])


def _env(team: str, scenarios=None) -> ScreenEnv:
    env = ScreenEnv(arena="scfield", team=team, opponent="none", episode_seconds=4.0, max_goals=99)
    env.set_random_start(1.0)
    if scenarios is not None:
        env.set_start_scenarios(scenarios)
    return env


def _state(env: ScreenEnv) -> tuple:
    return (env.ball_cm(), env.ball_velocity_cm(),
            tuple(tuple(env.cars[t].pos) for t in ("blue", "orange")), env.random_start_scenario)


@pytest.mark.parametrize("team", ["blue", "orange"])
def test_the_default_mix_is_unchanged(team):
    explicit = dict(ScreenEnv.RANDOM_START_SCENARIOS)
    for seed in range(12):
        a, b = _env(team), _env(team, explicit)
        a.reset(seed=seed)
        b.reset(seed=seed)
        assert _state(a) == _state(b)


def test_the_table_is_complete_and_checked():
    table = load_drill_table()
    assert table["schema"] == "gsb.drill_table.v1"
    for name in ScreenEnv.DRILL_SCENARIOS:
        rows = table["drills"][name]
        assert len(rows) >= 500
    # every high-shot row scored untouched, inside the time window
    assert all(r[6] == 1 and table["t_min_s"] <= r[4] <= table["t_max_s"] for r in table["drills"]["save_air"])
    # attack balls never score by themselves
    assert not any(r[6] for name in ("attack_high", "attack_ramp") for r in table["drills"][name])


@pytest.mark.parametrize("team", ["blue", "orange"])
def test_a_high_shot_goes_into_the_agents_own_goal(team):
    env = _env(team, {"save_air": 1.0})
    conceded = 0
    for seed in range(20):
        env.reset(seed=seed)
        assert env.random_start_scenario == "save_air"
        for _ in range(int(3.5 / DT)):
            _o, _r, term, trunc, info = env.step(NEUTRAL)
            if info.get("goal"):
                conceded += info["goal_team"] == env.agent_team
                break
            if term or trunc:
                break
    assert conceded >= 18


@pytest.mark.parametrize("team", ["blue", "orange"])
def test_a_car_placed_in_the_goal_stays_in_it_and_nothing_overlaps(team):
    env = _env(team, {"save_air": 1.0})
    in_goal = 0
    for seed in range(30):
        env.reset(seed=seed)
        car = env.cars[env.agent_team]
        bx, by = env.ball_cm()
        assert not (abs(car.pos[0] - bx) < 230 and abs(car.pos[1] - by) < 230)
        own_goal_x = env.arena.goal_centres[env.agent_team][0]
        if abs(car.pos[0]) > env.half_width:
            in_goal += 1
            assert np.sign(car.pos[0]) == np.sign(own_goal_x)   # its OWN goal
            for _ in range(5):
                env.step(NEUTRAL)
            assert abs(env.cars[env.agent_team].pos[0]) > env.half_width
    assert in_goal >= 10


def test_attack_balls_start_on_the_opponent_side():
    for team in ("blue", "orange"):
        env = _env(team, {"attack_high": 1.0})
        for seed in range(10):
            env.reset(seed=seed)
            opp_goal_x = env.arena.goal_centres[env.opponent_team][0]
            assert np.sign(env.ball_cm()[0]) == np.sign(opp_goal_x)


def test_unknown_scenarios_are_rejected():
    with pytest.raises(ValueError):
        _env("blue", {"nope": 1.0})
    data = json.loads((ROOT / "training" / "configs" / "live_v7.json").read_text(encoding="utf-8"))
    data["env"]["start_scenarios"] = {"nope": 1.0}
    with pytest.raises(ConfigError):
        TrainConfig.from_dict(data)


def test_older_configs_keep_their_sha256_and_v7_round_trips():
    v6 = load_config(ROOT / "training" / "configs" / "live_v6.json")
    assert "start_scenarios" not in v6.to_dict()["env"]
    v7 = load_config(ROOT / "training" / "configs" / "live_v7.json")
    again = TrainConfig.from_json(v7.to_json())
    assert again.sha256() == v7.sha256()
    assert dict(again.env.start_scenarios)["save_air"] > 0.0
