"""V9c touch-height reward (rewards/v3.py, 2026-12-12)."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rewards.v3 import RewardV3

ROOT = Path(__file__).resolve().parents[1]


def fake_env(h_cm: float, grounded: bool = False):
    return SimpleNamespace(agent_car=SimpleNamespace(grounded=grounded), ball_cm=lambda: (0.0, h_cm))


def test_off_by_default_pays_nothing():
    r = RewardV3()
    assert r._touch_height(fake_env(1500.0), True) == 0.0


def test_pays_only_airborne_high_contacts_and_is_capped():
    r = RewardV3(touch_height_scale=1.5, touch_height_cap=2)
    assert r._touch_height(fake_env(1500.0, grounded=True), True) == 0.0   # on the ground
    assert r._touch_height(fake_env(250.0), True) == 0.0                   # ball too low
    assert r._touch_height(fake_env(1500.0), False) == 0.0                 # no contact
    assert r._touch_height(fake_env(1500.0), True) == pytest.approx(1.5)   # full height
    mid = r._touch_height(fake_env(450.0), True)                           # cbrt(150/1200) = 0.5
    assert mid == pytest.approx(0.75)
    assert r._touch_height(fake_env(1500.0), True) == 0.0                  # cap reached
    r.reset("blue", "orange", -1.0, 2500.0)
    assert r._touch_height(fake_env(1500.0), True) == pytest.approx(1.5)   # reset clears the cap


def test_bad_values_are_rejected():
    with pytest.raises(ValueError):
        RewardV3(touch_height_scale=-1.0)
    with pytest.raises(ValueError):
        RewardV3(touch_height_cap=-1)


def test_compute_adds_it_to_the_total_on_a_real_env():
    from Box2D import b2Vec2
    from envs.screen_env import ScreenEnv

    rw = RewardV3(hold_mode="potential", touch_height_scale=1.5)
    env = ScreenEnv(arena="scfield", team="blue", opponent="none", episode_seconds=120.0,
                    max_goals=99, reward_fn=rw)
    env.reset(seed=3)
    x = env.ball.position.x
    env.ball.position = b2Vec2(x, 15.0)        # 1500 cm
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    env.agent_car.grounded = False
    base = RewardV3(hold_mode="potential")
    base.reset(rw.agent_team, rw.opponent_team, rw.attack_dir, rw.half_width_cm)
    kw = dict(touches=[env.agent_team], goal_team=None, ball_velocity_before=(0.0, 0.0),
              control={"move": 1.0}, jump_pressed=False)
    with_th = rw.compute(env, **kw)
    without = base.compute(env, **kw)
    assert with_th.touch_height == pytest.approx(1.5)
    assert with_th.total == pytest.approx(without.total + 1.5)
    assert "touch_height" in with_th.as_dict() and "touch_height" not in without.as_dict()


def test_old_configs_keep_their_sha_and_the_new_key_round_trips():
    from training.config import TrainConfig, load_config
    assert load_config(ROOT / "training/configs/live_v8c.json").sha256().startswith("9cfee4d8cb91")
    assert load_config(ROOT / "training/configs/live_v9b.json").sha256().startswith("9d0dafd92909")
    d = json.loads((ROOT / "training/configs/live_v9b.json").read_text(encoding="utf-8"))
    d.setdefault("reward", {})["touch_height"] = 1.5
    cfg = TrainConfig.from_dict(d)
    assert cfg.reward.touch_height == 1.5 and cfg.reward.touch_height_cap == 5
    assert cfg.sha256() != load_config(ROOT / "training/configs/live_v9b.json").sha256()
