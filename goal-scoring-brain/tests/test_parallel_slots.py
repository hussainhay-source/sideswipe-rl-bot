"""ParallelSlotManager reproduces SlotManager exactly (GSB-PARALLEL-TRAINING.md)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.parallel_slots import ParallelSlotManager, build_env_from_spec  # noqa: E402
from training.rollout import SlotManager, derive_seed  # noqa: E402

KINDS = ("chaser", "keeper", "scripted")


def _spec(slot, entry_id, team):
    common = dict(arena="scfield", team=team, episode_seconds=1.0, max_goals=2,
                  projector_seed=derive_seed(slot.seed, 13), action_repeat=3,
                  obs_delay_max_steps=2, obs_drop_max=0.2, heading_mode="window",
                  velocity_mode="frame", stop_frac_max=0.4, random_start_prob=0.5)
    reward = dict(hold_mode="potential", hold_potential=0.3, hold_gamma=0.995,
                  shot_proxy_legacy_units=False)
    return {"common": common, "reward": reward,
            "opponent": {"kind": "scripted", "scripted_kind": entry_id}}


def _choose(slot_index, episode):
    seed = derive_seed(7, slot_index, episode)
    return KINDS[(slot_index + episode) % 3], ("orange", "blue")[seed % 2], seed


def _run(manager, steps=30):
    rng = np.random.default_rng(0)
    manager.ensure_started()
    trace = [manager.observations().copy()]
    for _ in range(steps):
        actions = np.stack([rng.integers(0, n, size=len(manager.slots)) for n in (3, 2, 2, 5)], axis=1)
        obs, r, d, infos = manager.step(actions)
        trace.append((obs.copy(), r.copy(), d.copy(),
                      [(i.get("goal"), i.get("episode_end")) for i in infos]))
    return trace, manager.state_dict()


def test_parallel_slots_match_serial_slots_exactly():
    cache: dict = {}
    serial = SlotManager(3, lambda s, e, t: build_env_from_spec(_spec(s, e, t), cache), _choose)
    par = ParallelSlotManager(3, _spec, _choose, workers=2)
    try:
        ts, ss = _run(serial)
        tp, sp = _run(par)
        assert len(ts) == len(tp)
        assert np.array_equal(ts[0], tp[0])
        for a, b in zip(ts[1:], tp[1:]):
            assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
            assert a[3] == b[3]
        assert ss == sp
        assert any(e for step in ts[1:] for _g, e in step[3])   # at least one episode ended
        # resume: a fresh parallel manager replays the in-flight episodes
        par2 = ParallelSlotManager(3, _spec, _choose, workers=3)
        try:
            par2.restore(sp)
            assert par2.state_dict() == sp
        finally:
            par2.close()
    finally:
        par.close()


def test_parallel_evaluation_rows_match_serial():
    from evaluation.deterministic_eval import EvalProtocol, PolicyAgent, evaluate
    from training.ppo import FactorisedCategoricalPolicy, RunningNormaliser

    rng = np.random.default_rng(1)
    agent = PolicyAgent(FactorisedCategoricalPolicy(52, (3, 2, 2, 5), (16, 16), rng), RunningNormaliser(52))
    protocol = EvalProtocol(arena="scfield", opponents=("chaser", "keeper"), episodes_per_opponent=2,
                            base_seed=50, episode_seconds=1.0, max_goals=2, greedy=True,
                            teams=("orange", "blue"), paired=True, action_repeat=3, heading_mode="window",
                            stop_frac_max=0.3)
    serial = evaluate(agent, protocol)
    par = ParallelSlotManager(2, _spec, _choose, workers=3)
    try:
        parallel = evaluate(agent, protocol, runner=par.run_eval)
    finally:
        par.close()
    assert serial["rows"] == parallel["rows"] and serial["digest"] == parallel["digest"]
