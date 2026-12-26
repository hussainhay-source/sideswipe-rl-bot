"""training/checkpoints.py and the end-to-end train -> checkpoint -> resume smoke.

Everything is written under pytest's ``tmp_path``; the only project file read
is nothing (a tiny policy is created in memory).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from project_paths import PROJECT_ROOT
from training.checkpoints import (
    CheckpointError,
    CheckpointManager,
    assert_safe_run_dir,
    sha256_file,
)
from training.config import (
    CheckpointConfig,
    ConfigError,
    CurriculumStage,
    EnvConfig,
    EvalConfig,
    LeagueConfig,
    LeagueRatios,
    PPOHyperparameters,
    TrainConfig,
)
from training.ppo import Adam, FactorisedCategoricalPolicy, PPOConfig, RunningNormaliser, load_checkpoint, save_checkpoint


def _tiny_policy(seed: int = 0):
    rng = np.random.default_rng(seed)
    policy = FactorisedCategoricalPolicy(52, (3, 2, 2, 5), (8,), rng)
    opt = Adam(policy.params, 3e-4)
    opt.t = 3
    norm = RunningNormaliser(52)
    norm.update(rng.standard_normal((10, 52)))
    return policy, opt, norm, rng


def _save(mgr: CheckpointManager, iteration: int, seed: int = 0, **kw):
    policy, opt, norm, rng = _tiny_policy(seed)
    return mgr.save(iteration, policy, opt, norm, PPOConfig(), {"x": 1},
                    {"rng_state": rng.bit_generator.state, "note": "t"}, **kw)


# ----------------------------------------------------------------------
# run directory safety
# ----------------------------------------------------------------------
@pytest.mark.parametrize("name", ["training_artifacts", "training_artifacts_v2_cycle4", "training_v2_artifacts",
                                  "action_v2_artifacts", "vendor", "live"])
def test_protected_areas_are_refused(name):
    with pytest.raises(CheckpointError):
        assert_safe_run_dir(PROJECT_ROOT / name / "run_x")
    with pytest.raises(CheckpointError):
        assert_safe_run_dir(PROJECT_ROOT)


def test_create_run_makes_a_new_directory_only(tmp_path: Path):
    mgr = CheckpointManager.create_run(tmp_path, "r", stamp="s1")
    assert mgr.run_dir == tmp_path / "r_s1"
    assert (mgr.run_dir / "manifest.json").is_file() and (mgr.run_dir / "checkpoints").is_dir()
    with pytest.raises(FileExistsError):
        CheckpointManager.create_run(tmp_path, "r", stamp="s1")
    with pytest.raises(CheckpointError):
        CheckpointManager.create_run(PROJECT_ROOT / "training_artifacts_v2_cycle4", "r", stamp="nope")
    assert not (PROJECT_ROOT / "training_artifacts_v2_cycle4" / "r_nope").exists()
    with pytest.raises(CheckpointError):
        CheckpointManager.open_run(tmp_path)


# ----------------------------------------------------------------------
# save / load / integrity
# ----------------------------------------------------------------------
def test_save_is_atomic_hashed_and_legacy_loadable(tmp_path: Path):
    mgr = CheckpointManager.create_run(tmp_path, "r", stamp="s")
    rec = _save(mgr, 20)
    files = {k: mgr.run_dir / v for k, v in rec["files"].items()}
    assert all(p.is_file() for p in files.values())
    assert {k: sha256_file(p) for k, p in files.items()} == rec["sha256"]
    assert not [p for p in mgr.ckpt_dir.iterdir() if p.name.startswith(".tmp")]
    manifest = json.loads(mgr.manifest_path.read_text(encoding="utf-8"))
    assert manifest["checkpoints"][0]["name"] == "iter_000020"
    # the npz is the plain training.ppo format
    policy, opt, norm, meta = load_checkpoint(files["npz"], np.random.default_rng(1))
    ref, ref_opt, ref_norm, _ = _tiny_policy(0)
    assert np.array_equal(policy.get_flat(), ref.get_flat())
    assert opt.t == 3 and meta["iteration"] == 20
    assert np.array_equal(norm.mean, ref_norm.mean)
    # the manager's load verifies and returns the resume state
    *_, resume = mgr.load()
    assert resume["iteration"] == 20 and resume["note"] == "t"
    assert resume["rng_state"] == _tiny_policy(0)[3].bit_generator.state
    restored = np.random.default_rng(123)
    restored.bit_generator.state = resume["rng_state"]
    assert restored.random() == _tiny_policy(0)[3].random()


def test_never_overwrites(tmp_path: Path):
    mgr = CheckpointManager.create_run(tmp_path, "r", stamp="s")
    rec = _save(mgr, 5)
    digest = rec["sha256"]["npz"]
    with pytest.raises(FileExistsError):
        _save(mgr, 5, seed=1)
    # a stray file with a future checkpoint's name is not clobbered either
    stray = mgr.ckpt_dir / "iter_000006.npz"
    stray.write_bytes(b"user data")
    with pytest.raises(FileExistsError):
        _save(mgr, 6)
    assert stray.read_bytes() == b"user data"
    assert sha256_file(mgr.run_dir / rec["files"]["npz"]) == digest


def test_tampering_is_detected(tmp_path: Path):
    mgr = CheckpointManager.create_run(tmp_path, "r", stamp="s")
    rec = _save(mgr, 1)
    assert mgr.verify("iter_000001")
    resume = mgr.run_dir / rec["files"]["resume"]
    resume.write_text(resume.read_text(encoding="utf-8").replace('"t"', '"x"'), encoding="utf-8")
    assert not mgr.verify("iter_000001")
    with pytest.raises(CheckpointError, match="sha256"):
        mgr.load()


def test_best_pointer_follows_the_rating(tmp_path: Path):
    mgr = CheckpointManager.create_run(tmp_path, "r", stamp="s")
    for i in (1, 2, 3):
        _save(mgr, i)
    assert mgr.set_rating("iter_000001", 1000.0)
    assert mgr.set_rating("iter_000002", 1100.0)
    assert not mgr.set_rating("iter_000003", 1050.0)
    assert mgr.best()["name"] == "iter_000002"
    reopened = CheckpointManager.open_run(mgr.run_dir)
    assert reopened.best()["name"] == "iter_000002"


# ----------------------------------------------------------------------
# retention
# ----------------------------------------------------------------------
def test_retention_never_deletes_protected_checkpoints(tmp_path: Path):
    mgr = CheckpointManager.create_run(tmp_path, "r", stamp="s", keep_last=2, keep_every=5)
    external = tmp_path / "outside.npz"
    policy, opt, norm, _ = _tiny_policy()
    save_checkpoint(external, policy, opt, norm, PPOConfig(), {})
    ext_digest = sha256_file(external)
    mgr.register_external(external, "init_from")
    for i in range(1, 11):
        _save(mgr, i)
    mgr.set_rating("iter_000002", 1200.0)      # best
    mgr.mark_user_best("iter_000003")          # user marked
    league_snapshot = mgr.path_of("iter_000004")
    # a record that (wrongly) points outside the run must never be deleted
    rec7 = mgr.record("iter_000007")
    rec7["files"] = dict(rec7["files"], npz="../outside.npz")
    deleted = mgr.apply_retention(extra_protected=[league_snapshot])
    assert deleted == ["iter_000001", "iter_000006", "iter_000008"]
    kept = {r["name"] for r in mgr.records()}
    assert kept == {"iter_000002", "iter_000003", "iter_000004", "iter_000005", "iter_000007",
                    "iter_000009", "iter_000010"}
    assert external.is_file() and sha256_file(external) == ext_digest
    for name in deleted:
        rec = mgr.record(name)
        assert rec["deleted"] and rec["sha256"]["npz"]
        assert not (mgr.run_dir / rec["files"]["npz"]).exists()
    with pytest.raises(CheckpointError):
        mgr.load("iter_000001")
    # running retention again changes nothing
    assert mgr.apply_retention(extra_protected=[league_snapshot]) == []


# ----------------------------------------------------------------------
# end-to-end smoke: train -> checkpoint -> resume continues identically
# ----------------------------------------------------------------------
def tiny_config(iterations: int = 3, **over) -> TrainConfig:
    """Tiny but real: 2 slots, 24-step rollouts, 1 s (30-step) episodes, so
    episodes span iterations and new episodes keep sampling the league."""
    cfg = TrainConfig(
        run_name="tiny",
        seed=3,
        iterations=iterations,
        env=EnvConfig(episode_seconds=1.0, orange_probability=0.7),
        ppo=PPOHyperparameters(n_envs=2, rollout_steps=24, hidden_sizes=(16, 16),
                               minibatch_size=16, update_epochs=2),
        league=LeagueConfig(snapshot_every=1, min_snapshot_gap=0, max_snapshots=2),
        curriculum=(
            CurriculumStage("s0", 0.0, ("chaser", "idle"), LeagueRatios(scripted=1.0)),
            CurriculumStage("s1", 0.3, ("keeper", "scripted"),
                            LeagueRatios(latest=0.4, best=0.2, historical=0.2, scripted=0.2)),
        ),
        eval=EvalConfig(opponents=("idle", "chaser"), episodes_per_opponent=1,
                        episode_seconds=1.0, eval_every=3),
        checkpoint=CheckpointConfig(checkpoint_every=1, keep_last=2, keep_every=0),
    )
    from dataclasses import replace

    return replace(cfg, **over) if over else cfg


def _iteration_rows(run_dir: Path) -> list[dict]:
    rows = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    out = []
    for r in rows:
        if "iteration" in r and "event" not in r:
            r = dict(r)
            r.pop("timing")
            out.append(r)
    return out


def _league_state_without_paths(trainer) -> dict:
    state = trainer.league.state_dict()
    for e in state["entries"]:
        e["checkpoint"] = Path(e["checkpoint"]).name if e["checkpoint"] else None
    return state


def _evals(run_dir: Path) -> list[dict]:
    out = []
    for line in (run_dir / "evaluations.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        row.pop("eval_seconds")
        out.append(row)
    return out


@pytest.mark.slow
def test_train_checkpoint_resume_mid_episode_continues_identically(tmp_path: Path):
    from scripts.train_league import LeagueTrainer

    quiet = lambda *_: None  # noqa: E731
    cfg = tiny_config(iterations=6)
    a = LeagueTrainer.new_run(cfg, tmp_path / "a", stamp="x", log=quiet)
    a.run()

    b = LeagueTrainer.new_run(cfg, tmp_path / "b", stamp="x", log=quiet)
    summary = b.run(max_iterations=3)
    assert summary["stop_reason"] == "budget_exhausted" and summary["iteration"] == 3
    rng_after_3 = b.rng.bit_generator.state
    in_flight = [(s.episode, s.steps) for s in b.slots.slots]
    assert all(steps > 0 for _e, steps in in_flight), "the checkpoint must be mid-episode"
    run_b = b.run_dir
    del b

    resumed = LeagueTrainer.resume(run_b, log=quiet)          # replays the open episodes
    assert resumed.iteration == 3
    assert resumed.rng.bit_generator.state == rng_after_3
    assert [(s.episode, s.steps) for s in resumed.slots.slots] == in_flight
    resumed.run()

    assert a.iteration == resumed.iteration == 6
    assert a.total_steps == resumed.total_steps == 6 * 2 * 24
    assert np.array_equal(a.policy.get_flat(), resumed.policy.get_flat())
    for k in a.optimiser.m:
        assert np.array_equal(a.optimiser.m[k], resumed.optimiser.m[k])
        assert np.array_equal(a.optimiser.v[k], resumed.optimiser.v[k])
    assert a.optimiser.t == resumed.optimiser.t > 0
    assert np.array_equal(a.normaliser.mean, resumed.normaliser.mean)
    assert np.array_equal(a.normaliser.var, resumed.normaliser.var)
    assert a.rng.bit_generator.state == resumed.rng.bit_generator.state
    assert a.scaler.state_dict() == resumed.scaler.state_dict()
    assert a.slots.state_dict() == resumed.slots.state_dict()
    assert _league_state_without_paths(a) == _league_state_without_paths(resumed)
    assert _iteration_rows(a.run_dir) == _iteration_rows(run_b)
    assert _evals(a.run_dir) == _evals(run_b)
    rows = _iteration_rows(run_b)
    # the league really used policy snapshots in stage s1, and both colours were played
    used = set()
    for row in rows:
        used |= set(row["slot_opponent_steps"])
    assert any(u.startswith("snap:") for u in used)
    assert all(sum(r["by_colour"][c]["steps"] for r in rows) > 0 for c in ("orange", "blue"))

    mgr = CheckpointManager.open_run(run_b)
    assert mgr.latest()["iteration"] == 6
    assert all(mgr.verify(r["name"]) for r in mgr.records())
    assert mgr.best() is not None
    assert [e["iteration"] for e in _evals(run_b)] == [3, 6]
    assert {p.name for p in (tmp_path / "b").iterdir()} == {"tiny_x"}


@pytest.mark.slow
def test_an_episode_spans_iterations_and_reaches_its_natural_length(tmp_path: Path):
    from scripts.train_league import LeagueTrainer

    cfg = tiny_config(
        iterations=4,
        env=EnvConfig(episode_seconds=3.0, max_goals=50, orange_probability=1.0),   # 90 steps
        ppo=PPOHyperparameters(n_envs=1, rollout_steps=24, hidden_sizes=(16, 16), minibatch_size=8,
                               update_epochs=1),
        curriculum=(CurriculumStage("s0", 0.0, ("idle",), LeagueRatios(scripted=1.0)),),
        eval=EvalConfig(opponents=("idle",), episodes_per_opponent=1, episode_seconds=0.5, eval_every=100),
    )
    tr = LeagueTrainer.new_run(cfg, tmp_path, stamp="span", log=lambda *_: None)
    tr.run(max_iterations=3)
    slot = tr.slots.slots[0]
    assert (slot.episode, slot.steps) == (0, 72)        # one episode across 3 iterations
    assert slot.team == "orange"
    tr.run()
    rows = _iteration_rows(tr.run_dir)
    assert [r["episodes_finished"] for r in rows] == [0, 0, 0, 1]
    assert rows[-1]["mean_episode_length"] == 90.0      # the full 3 s, not the 24-step rollout
    assert (tr.slots.slots[0].episode, tr.slots.slots[0].steps) == (1, 6)


def test_resume_refuses_a_replay_that_does_not_match(tmp_path: Path):
    from scripts.train_league import LeagueTrainer
    from training.rollout import ReplayMismatch

    cfg = tiny_config(iterations=2, eval=EvalConfig(opponents=("idle",), episodes_per_opponent=1,
                                                    episode_seconds=0.5, eval_every=100))
    tr = LeagueTrainer.new_run(cfg, tmp_path, stamp="mm", log=lambda *_: None)
    tr.run(max_iterations=1)
    states = tr.slots.state_dict()
    states[0]["actions"][0] = [(states[0]["actions"][0][0] + 1) % 3, 1, 1, 2]
    with pytest.raises(ReplayMismatch):
        tr.slots.restore(states)


@pytest.mark.slow
def test_init_from_fine_tune_reads_the_source_only(tmp_path: Path):
    from scripts.train_league import LeagueTrainer

    src = tmp_path / "src" / "parent.npz"
    rng = np.random.default_rng(42)
    parent = FactorisedCategoricalPolicy(52, (3, 2, 2, 5), (16, 16), rng)
    norm = RunningNormaliser(52)
    norm.update(rng.standard_normal((50, 52)))
    save_checkpoint(src, parent, Adam(parent.params, 1e-3), norm, PPOConfig(), {})
    digest = sha256_file(src)

    cfg = tiny_config(iterations=1, init_from=str(src), init_reset_value_head=False)
    tr = LeagueTrainer.new_run(cfg, tmp_path / "runs", stamp="ft", log=lambda *_: None)
    assert np.array_equal(tr.policy.get_flat(), parent.get_flat())
    assert np.array_equal(tr.normaliser.mean, norm.mean)
    assert tr.optimiser.t == 0
    assert "init" in tr.league.entries and tr.league.entries["init"].sha256 == digest
    ext = tr.manager.record("external:init_from")
    assert ext["protected"] and ext["sha256"]["npz"] == digest
    tr.run()
    assert sha256_file(src) == digest
    assert not np.array_equal(tr.policy.get_flat(), parent.get_flat())

    bad = tiny_config(iterations=1, init_from=str(src),
                      ppo=PPOHyperparameters(n_envs=2, rollout_steps=24, hidden_sizes=(32,), minibatch_size=16))
    with pytest.raises(ConfigError, match="hidden_sizes"):
        LeagueTrainer.new_run(bad, tmp_path / "runs", stamp="bad", log=lambda *_: None)
    assert not (tmp_path / "runs" / "tiny_bad").exists()


def test_init_from_resets_only_the_value_head_by_default(tmp_path: Path):
    from scripts.train_league import LeagueTrainer

    src = tmp_path / "src" / "parent.npz"
    rng = np.random.default_rng(7)
    parent = FactorisedCategoricalPolicy(52, (3, 2, 2, 5), (16, 16), rng)
    parent.params["Wv"] = parent.params["Wv"] + 5.0
    parent.params["bv"] = parent.params["bv"] + 3.0
    save_checkpoint(src, parent, Adam(parent.params, 1e-3), RunningNormaliser(52), PPOConfig(), {})
    tr = LeagueTrainer.new_run(tiny_config(iterations=1, init_from=str(src)), tmp_path / "runs",
                               stamp="vh", log=lambda *_: None)
    for k in parent.params:
        same = np.array_equal(tr.policy.params[k], parent.params[k])
        assert same == (k not in ("Wv", "bv")), k
    assert np.all(tr.policy.params["bv"] == 0.0) and np.abs(tr.policy.params["Wv"]).max() < 0.1
