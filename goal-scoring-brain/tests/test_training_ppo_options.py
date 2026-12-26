"""P0 PPO options, colour sampling and the orange promotion gate (scripts/train_league.py)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from training.config import EvalConfig, PPOHyperparameters, TrainConfig
from training.ppo import FactorisedCategoricalPolicy
from training.rollout import ReturnScaler, normalise_advantages


# ----------------------------------------------------------------------
# advantage normalisation
# ----------------------------------------------------------------------
def test_normalise_advantages():
    adv = np.random.default_rng(0).normal(5.0, 30.0, 256)
    out = normalise_advantages(adv)
    assert abs(out.mean()) < 1e-12 and abs(out.std() - 1.0) < 1e-6
    assert np.array_equal(np.argsort(out), np.argsort(adv))            # order preserved
    assert normalise_advantages(np.array([3.0])).tolist() == [0.0]


# ----------------------------------------------------------------------
# reward scaling by the running return std
# ----------------------------------------------------------------------
def test_return_scaler_normalises_by_the_return_std_and_resets_on_done():
    sc = ReturnScaler(2, gamma=0.995)
    assert (sc.clip, sc.min_std) == (50.0, 0.1)
    rng = np.random.default_rng(1)
    for t in range(3000):
        r = rng.normal(0.0, 0.05, 2)
        if t % 400 == 399:
            r[0] += 12.0                                                    # a goal
        done = np.array([t % 400 == 399, False])
        sc.scale(r, done)
        if done[0]:
            assert sc.returns[0] == 0.0
    # a goal is scaled by the return std, NOT capped (a clip of 10 would cap it here)
    scaled_goal = sc.scale(np.array([12.0, 0.0]), np.array([False, False]))[0]
    assert scaled_goal == pytest.approx(12.0 / sc.std(), rel=1e-12)
    assert 10.0 < scaled_goal < 50.0
    # conceding with an own goal (-18) stays worse than conceding (-12)
    both = sc.scale(np.array([-12.0, -18.0]), np.array([False, False]))
    assert both[1] < both[0] < 0
    # the floor bounds early scaling; the clip is a safety net
    fresh = ReturnScaler(1, 0.995)
    fresh.scale(np.array([0.001]), np.array([False]))
    assert fresh.std() == 0.1
    # statistics update before scaling, so one big reward also raises the std ...
    assert fresh.scale(np.array([12.0]), np.array([False]))[0] < 12.0
    # ... but with well-established tiny statistics the safety clip bites
    settled = ReturnScaler(1, 0.995)
    settled.var, settled.count = 1e-6, 1e12
    assert settled.scale(np.array([12.0]), np.array([False]))[0] == 50.0


def test_return_scaler_state_roundtrip_continues_identically():
    a = ReturnScaler(3, 0.99)
    rng = np.random.default_rng(2)
    for _ in range(50):
        a.scale(rng.normal(size=3), rng.random(3) < 0.1)
    import json

    b = ReturnScaler.from_state_dict(json.loads(json.dumps(a.state_dict())))
    for _ in range(20):
        r, d = rng.normal(size=3), rng.random(3) < 0.1
        assert np.array_equal(a.scale(r, d), b.scale(r, d))


# ----------------------------------------------------------------------
# value clipping off
# ----------------------------------------------------------------------
def test_value_clip_off_keeps_the_critic_gradient():
    from scripts.train_league import NO_VALUE_CLIP

    rng = np.random.default_rng(3)
    pol = FactorisedCategoricalPolicy(52, (3, 2, 2, 5), (16,), rng)
    obs = rng.normal(size=(32, 52))
    actions = np.zeros((32, 4), dtype=np.int64)
    _l, value = pol.forward(obs)
    old_values = value - 1.0          # the critic already moved 1.0 (> 0.2 clip window)
    returns = value + 5.0             # ... and still needs to move a lot
    args = (obs, actions, np.zeros(32), np.zeros(32), returns, old_values)
    clipped, _ = pol.evaluate_actions(*args, 0.2, 0.2, 0.0, 0.5)
    unclipped, _ = pol.evaluate_actions(*args, 0.2, NO_VALUE_CLIP, 0.0, 0.5)
    assert np.allclose(clipped["Wv"], 0.0) and np.allclose(clipped["bv"], 0.0)   # frozen critic
    assert np.abs(unclipped["bv"]).max() > 0.1
    # with clipping off the value gradient is exactly that of 0.5 * (v - R)^2
    assert unclipped["bv"][0] == pytest.approx(np.mean(value - returns) * 0.5)


# ----------------------------------------------------------------------
# the flags are wired into the trainer (one tiny iteration each)
# ----------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("over", [
    dict(advantage_normalisation="none"),
    dict(advantage_normalisation="batch"),
    dict(reward_scaling="none"),
    dict(value_clip_enabled=True),
])
def test_each_ppo_flag_runs(tmp_path: Path, over):
    from scripts.train_league import LeagueTrainer
    from tests.test_training_checkpoints import tiny_config

    base = tiny_config(iterations=1, eval=EvalConfig(opponents=("idle",), episodes_per_opponent=1,
                                                     episode_seconds=0.5, eval_every=100))
    cfg = replace(base, ppo=replace(base.ppo, **over))
    tr = LeagueTrainer.new_run(cfg, tmp_path, stamp="f", log=lambda *_: None)
    before = tr.policy.get_flat().copy()
    tr.run()
    assert np.all(np.isfinite(tr.policy.get_flat()))
    assert not np.array_equal(before, tr.policy.get_flat())
    assert (tr.scaler is None) == (cfg.ppo.reward_scaling == "none")


def test_flags_change_the_update(tmp_path: Path):
    """Same seed, one flag flipped -> different parameters (the flag is live)."""
    from scripts.train_league import LeagueTrainer
    from tests.test_training_checkpoints import tiny_config

    base = tiny_config(iterations=1, eval=EvalConfig(opponents=("idle",), episodes_per_opponent=1,
                                                     episode_seconds=0.5, eval_every=100))
    results = {}
    for name, ppo in (("default", base.ppo),
                      ("no_adv_norm", replace(base.ppo, advantage_normalisation="none")),
                      ("no_scaling", replace(base.ppo, reward_scaling="none"))):
        tr = LeagueTrainer.new_run(replace(base, ppo=ppo), tmp_path, stamp=name, log=lambda *_: None)
        tr.run()
        results[name] = tr.policy.get_flat()
    assert not np.array_equal(results["default"], results["no_adv_norm"])
    assert not np.array_equal(results["default"], results["no_scaling"])


# ----------------------------------------------------------------------
# colours
# ----------------------------------------------------------------------
def test_colour_sampling_follows_the_configured_share():
    from scripts.train_league import episode_colour

    colours = [episode_colour(s, 0.7) for s in range(4000)]
    share = colours.count("orange") / len(colours)
    assert 0.67 < share < 0.73
    assert colours == [episode_colour(s, 0.7) for s in range(4000)]          # deterministic
    assert {episode_colour(s, 1.0) for s in range(200)} == {"orange"}
    assert {episode_colour(s, 0.0) for s in range(200)} == {"blue"}


@pytest.mark.slow
def test_evaluation_is_paired_and_promotion_uses_orange(tmp_path: Path):
    from scripts.train_league import LeagueTrainer
    from tests.test_training_checkpoints import tiny_config

    cfg = tiny_config(iterations=1, eval=EvalConfig(opponents=("idle", "chaser"), episodes_per_opponent=2,
                                                    episode_seconds=0.5, eval_every=1))
    tr = LeagueTrainer.new_run(cfg, tmp_path, stamp="p", log=lambda *_: None)
    result = tr.evaluate_now()
    rows = result["rows"]
    assert len(rows) == 2 * 2 * 2                                        # opponents x seeds x colours
    for seed in result["protocol"]["seeds"]:
        assert {r["team"] for r in rows if r["seed"] == seed} == {"orange", "blue"}
    assert result["rating"]["colour"] == "orange"
    assert result["rating"]["games"] == sum(1 for r in rows if r["team"] == "orange")
    assert result["by_team"]["orange"]["episodes"] == result["by_team"]["blue"]["episodes"] == 4
    tr.run()
    best = tr.manager.best()
    rec = tr.manager.record(best["name"])
    assert rec["eval"]["promotion_colour"] == "orange"


def test_default_config_promotes_on_orange():
    cfg = TrainConfig()
    assert cfg.eval.promotion_colour == "orange"
    with pytest.raises(Exception):
        replace(cfg, eval=EvalConfig(colours=("blue",), promotion_colour="orange")).validate()
    assert PPOHyperparameters().value_clip_enabled is False
