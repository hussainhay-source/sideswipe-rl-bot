"""training/config.py: typed, validated, schema-versioned config + CLI gating."""

from __future__ import annotations

import json
from dataclasses import fields, replace
from pathlib import Path

import pytest

from training.config import (
    SCHEMA_VERSION,
    CheckpointConfig,
    ConfigError,
    CurriculumStage,
    EnvConfig,
    EvalConfig,
    LeagueConfig,
    LeagueRatios,
    PPOHyperparameters,
    RewardConfig,
    TrainConfig,
    load_config,
    save_config,
)
from training.ppo import PPOConfig


def test_default_config_is_valid_and_targets_scfield():
    cfg = TrainConfig()
    cfg.validate()
    assert cfg.schema_version == SCHEMA_VERSION
    assert cfg.env.arena == "scfield"
    assert cfg.curriculum[0].start_fraction == 0.0


def test_json_roundtrip_is_exact_and_hash_is_stable():
    cfg = TrainConfig(run_name="x", seed=11, init_from="C:/some/ckpt.npz")
    text = cfg.to_json()
    back = TrainConfig.from_json(text)
    assert back == cfg
    assert back.sha256() == cfg.sha256()
    assert json.loads(text)["schema_version"] == SCHEMA_VERSION
    assert TrainConfig(seed=12).sha256() != cfg.sha256()


def test_ppo_section_mirrors_ppo_config_defaults():
    ppo = PPOHyperparameters().to_ppo_config(seed=5)
    ref = PPOConfig(seed=5)
    for f in fields(PPOConfig):
        if f.name == "log_interval":
            continue
        assert getattr(ppo, f.name) == getattr(ref, f.name), f.name


def test_unknown_key_and_wrong_schema_are_rejected():
    data = TrainConfig().to_dict()
    data["ppo"]["learning_rat"] = 1e-3
    with pytest.raises(ConfigError, match="learning_rat: unknown key"):
        TrainConfig.from_dict(data)
    data = TrainConfig().to_dict()
    data["schema_version"] = "gsb.train_league.config.v1"
    with pytest.raises(ConfigError, match="schema_version"):
        TrainConfig.from_dict(data)


def test_type_errors_are_reported():
    data = TrainConfig().to_dict()
    data["ppo"]["n_envs"] = "8"
    data["eval"]["colours"] = "orange"
    with pytest.raises(ConfigError) as exc:
        TrainConfig.from_dict(data)
    text = str(exc.value)
    assert "n_envs: expected an int" in text and "colours: expected a list" in text


def test_validation_lists_every_problem():
    cfg = TrainConfig(
        iterations=0,
        env=EnvConfig(arena="mars", max_goals=0, orange_probability=1.5),
        ppo=PPOHyperparameters(gamma=1.5, minibatch_size=100000, normaliser_update="sometimes",
                               advantage_normalisation="global", reward_scaling="popart"),
        reward=RewardConfig(hold_mode="farm"),
        league=LeagueConfig(pfsp_weighting="greedy"),
        curriculum=(CurriculumStage("a", 0.2, ("chaser",)), CurriculumStage("b", 0.1, ("robot",),
                                                                           LeagueRatios(0, 0, 0, 0))),
        eval=EvalConfig(opponents=(), eval_every=0, colours=("orange",), promotion_colour="blue"),
        checkpoint=CheckpointConfig(keep_last=0),
    )
    with pytest.raises(ConfigError) as exc:
        cfg.validate()
    errors = exc.value.errors
    joined = "\n".join(errors)
    for needle in ("iterations", "env.arena", "max_goals", "gamma", "minibatch_size",
                   "normaliser_update", "pfsp_weighting", "fraction 0.0", "strictly increasing",
                   "unknown scripted", "ratios", "eval.opponents", "eval_every", "keep_last",
                   "orange_probability", "advantage_normalisation", "reward_scaling", "hold_mode",
                   "promotion_colour"):
        assert needle in joined, needle
    assert len(errors) >= 14


def test_schedule_stage_and_learning_rate():
    cfg = TrainConfig(iterations=100)
    assert cfg.stage_for(0).name == "warmup"
    assert cfg.stage_for(30).name == "mixed"
    assert cfg.stage_for(99).name == "league"
    assert cfg.learning_rate_at(0) == pytest.approx(3e-4)
    assert cfg.learning_rate_at(100) == pytest.approx(1e-4)
    frozen = cfg.frozen_schedule()
    assert frozen.schedule_iterations == 100
    # extending a frozen run does not move the schedule
    extended = replace(frozen, iterations=400)
    assert extended.stage_for(30).name == "mixed"
    assert extended.learning_rate_at(200) == pytest.approx(1e-4)


def test_defaults_encode_the_p0_decisions():
    cfg = TrainConfig()
    assert cfg.schema_version == "gsb.train_league.config.v2"
    assert cfg.env.orange_probability == 0.7                       # live colour first
    assert cfg.eval.promotion_colour == "orange" and cfg.eval.paired
    assert cfg.ppo.advantage_normalisation == "minibatch"
    assert cfg.ppo.reward_scaling == "return_std"
    assert cfg.ppo.value_clip_enabled is False
    assert cfg.reward.hold_mode == "potential"
    assert cfg.reward.shot_proxy_legacy_units is False
    assert cfg.init_reset_value_head is True


def test_warnings():
    assert any("elevated" in w for w in TrainConfig().warnings())
    ft = TrainConfig(init_from="x.npz")
    assert any("normaliser" in w for w in ft.warnings())
    assert not any("normaliser" in w for w in replace(
        ft, ppo=PPOHyperparameters(normaliser_update="frozen")).warnings())
    assert any("minority" in w for w in TrainConfig(env=EnvConfig(orange_probability=0.2)).warnings())


def test_save_config_never_overwrites(tmp_path: Path):
    path = tmp_path / "config.json"
    save_config(TrainConfig(), path)
    assert load_config(path) == TrainConfig()
    with pytest.raises(FileExistsError):
        save_config(TrainConfig(seed=1), path)
    assert load_config(path) == TrainConfig()


# ----------------------------------------------------------------------
# CLI gating
# ----------------------------------------------------------------------
def _runs_listing():
    from scripts.train_league import RUNS_ROOT

    return sorted(p.name for p in RUNS_ROOT.iterdir()) if RUNS_ROOT.exists() else None


def test_cli_refuses_without_the_explicit_flag(capsys):
    from scripts.train_league import main

    before = _runs_listing()
    assert main(["--iterations", "1", "--run-name", "should_not_exist"]) == 2
    assert "REFUSED" in capsys.readouterr().out
    assert _runs_listing() == before


def test_cli_print_config_writes_nothing(capsys):
    from scripts.train_league import main

    before = _runs_listing()
    assert main(["--print-config", "--iterations", "7"]) == 0
    out = capsys.readouterr().out
    payload = json.loads(out[: out.rindex("}") + 1])
    assert payload["iterations"] == 7 and payload["schedule_iterations"] == 7
    assert _runs_listing() == before


def test_cli_refuses_resume_outside_training_runs(tmp_path: Path, capsys):
    from scripts.train_league import main

    before = _runs_listing()
    assert main(["--i-understand-this-starts-training", "--resume", str(tmp_path)]) == 2
    assert "training_runs" in capsys.readouterr().out
    assert _runs_listing() == before
    assert list(tmp_path.iterdir()) == []


def test_cli_rejects_invalid_config_before_anything(tmp_path: Path, capsys):
    from scripts.train_league import main

    bad = tmp_path / "bad.json"
    data = TrainConfig().to_dict()
    data["ppo"]["gamma"] = 2.0
    bad.write_text(json.dumps(data), encoding="utf-8")
    before = _runs_listing()
    assert main(["--i-understand-this-starts-training", "--config", str(bad)]) == 2
    assert "gamma" in capsys.readouterr().out
    assert _runs_listing() == before
