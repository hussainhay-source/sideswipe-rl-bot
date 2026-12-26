"""Episode slots stepped in worker processes (GSB-PARALLEL-TRAINING.md).

``ParallelSlotManager`` has the same interface and produces the same results
as :class:`training.rollout.SlotManager`; only where the environments live
differs.  The league sampling (``choose``) stays in the trainer process and
runs in slot order exactly as the serial manager runs it, so a run with
workers replays bit-identically to a serial run and resumes from the same
checkpoints.

An environment is described by a picklable *spec* (``env_spec``) and built
in the worker by :func:`build_env_from_spec`; a self-play snapshot opponent
is loaded in the worker from its checkpoint (sha256 checked, cached).
"""

from __future__ import annotations

import multiprocessing as mp
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np

from training.rollout import EpisodeSlot, ReplayMismatch, obs_digest

#: the info keys the trainer reads (everything else stays in the worker)
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")

INFO_KEYS = ("goal", "agent_team", "scorer", "own_goal", "shot_events", "school")


import os as _os
SNAPSHOT_CACHE_MAX = int(_os.environ.get("GSB_SNAPSHOT_CACHE", "10"))
_VERIFIED: set = set()   # snapshot hashes already checked in this worker


def build_env_from_spec(spec: dict[str, Any], cache: dict[str, tuple[Any, Any]]) -> Any:
    """Build one episode's environment from its spec (serial and workers)."""
    from rewards.v3 import RewardV3
    from training.checkpoints import CheckpointError, sha256_file
    from training.ppo import load_checkpoint
    from training.rollout import build_screen_env

    common = dict(spec["common"])
    common["reward_fn"] = RewardV3(**spec["reward"])
    if spec["opponent"]["kind"] == "scripted":
        return build_screen_env(opponent_kind=spec["opponent"]["scripted_kind"], **common)
    path, sha = spec["opponent"]["checkpoint"], spec["opponent"]["sha256"]
    if sha in cache:
        cache[sha] = cache.pop(sha)          # most recently used last
    else:
        if sha not in _VERIFIED:             # the file is hashed once per worker
            if sha256_file(Path(path)) != sha:
                raise CheckpointError(f"league snapshot {path} changed on disk (sha256 mismatch)")
            _VERIFIED.add(sha)
        from training.ppo import load_policy_only
        pol, norm = load_policy_only(Path(path), np.random.default_rng(0))
        cache[sha] = (pol, norm)
        # 2026-12-16: bounded (LRU). Unbounded, every snapshot the league ever
        # sampled stayed in every worker; with the 3x1024 + critic network
        # (~60 MB each with its C++ copy) the 16 GB machine ran out of memory.
        while len(cache) > SNAPSHOT_CACHE_MAX:
            cache.pop(next(iter(cache)))
    pol, norm = cache[sha]
    return build_screen_env(opponent_kind=None, policy=pol, normaliser=norm,
                            opponent_rng_seed=spec["opponent"]["rng_seed"],
                            opponent_greedy=spec["opponent"]["greedy"], **common)


def _reduce_info(info: dict[str, Any]) -> dict[str, Any]:
    out = {k: info[k] for k in INFO_KEYS if k in info}
    if "shot_events" in out:
        out["shot_events"] = [{"team": ev.get("team"), "executed": ev.get("executed")}
                              for ev in out["shot_events"]]
    return out


def _priority_class() -> int | None:
    """This process's Windows priority class (None elsewhere)."""
    try:
        import ctypes

        k = ctypes.windll.kernel32
        return int(k.GetPriorityClass(k.GetCurrentProcess())) or None
    except Exception:  # noqa: BLE001 - not Windows
        return None


def _set_priority(cls: int | None) -> None:
    if not cls:
        return
    try:
        import ctypes

        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), int(cls))
    except Exception:  # noqa: BLE001 - not Windows
        pass


def _worker(conn: Any) -> None:
    envs: dict[int, Any] = {}
    cache: dict[str, tuple[Any, Any]] = {}
    while True:
        try:
            cmd, payload = conn.recv()
        except EOFError:
            return
        try:
            if cmd == "close":
                conn.send(("ok", None))
                return
            if cmd == "start":
                idx, spec, seed = payload
                envs[idx] = build_env_from_spec(spec, cache)
                obs, _info = envs[idx].reset(seed=seed)
                conn.send(("ok", np.asarray(obs, dtype=np.float32)))
            elif cmd == "step":
                out = []
                for idx, action in payload:
                    env = envs[idx]
                    obs, r, term, trunc, info = env.step(np.asarray(action, dtype=np.int64))
                    score = None
                    if term or trunc:
                        score = (int(env.score[env.agent_team]), int(env.score[env.opponent_team]))
                    out.append((idx, np.asarray(obs, dtype=np.float32), float(r), bool(term),
                                bool(trunc), _reduce_info(dict(info)), score))
                conn.send(("ok", out))
            elif cmd == "eval":
                from evaluation.deterministic_eval import play_episode

                agent, protocol, jobs = payload
                conn.send(("ok", [(k, play_episode(agent, protocol, o, t, s)) for k, (o, t, s) in jobs]))
            elif cmd == "priority":
                _set_priority(payload)
                conn.send(("ok", None))
            elif cmd == "replay":
                idx, spec, seed, actions = payload
                envs[idx] = build_env_from_spec(spec, cache)
                obs, _ = envs[idx].reset(seed=seed)
                ret, steps, ended = 0.0, 0, False
                for a in actions:
                    obs, r, term, trunc, _i = envs[idx].step(np.asarray(a, dtype=np.int64))
                    ret += float(r)
                    steps += 1
                    if term or trunc:
                        ended = True
                        break
                conn.send(("ok", (np.asarray(obs, dtype=np.float32), ret, steps, ended)))
            else:
                raise ValueError(f"unknown command {cmd!r}")
        except BaseException:  # noqa: BLE001 - reported to the trainer
            conn.send(("error", traceback.format_exc()))


class ParallelSlotManager:
    """``n`` persistent episode slots spread over ``workers`` processes."""

    def __init__(self, n: int, env_spec: Callable[[EpisodeSlot, str, str], dict[str, Any]],
                 choose: Callable[[int, int], tuple[str, str, int]], workers: int):
        if workers < 1:
            raise ValueError("workers must be >= 1")
        self.slots = [EpisodeSlot(i) for i in range(n)]
        self.env_spec = env_spec
        self.choose = choose
        self.n_workers = min(int(workers), n)
        ctx = mp.get_context("spawn")
        self._conns = []
        self._procs = []
        # one BLAS thread per worker: the workers already use one core each
        # (the trainer's own numpy is loaded already and keeps its threads)
        import os

        saved = {k: os.environ.get(k) for k in _THREAD_VARS}
        os.environ.update({k: "1" for k in _THREAD_VARS})
        try:
            for _ in range(self.n_workers):
                parent, child = ctx.Pipe()
                p = ctx.Process(target=_worker, args=(child,), daemon=True)
                p.start()
                child.close()
                self._conns.append(parent)
                self._procs.append(p)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self._owner = [i % self.n_workers for i in range(n)]   # slot -> worker

    # ------------------------------------------------------------------
    def _call(self, w: int, cmd: str, payload: Any) -> Any:
        self._conns[w].send((cmd, payload))
        return self._recv(w)

    def _recv(self, w: int) -> Any:
        status, value = self._conns[w].recv()
        if status != "ok":
            raise RuntimeError(f"slot worker {w} failed:\n{value}")
        return value

    def _start(self, slot: EpisodeSlot) -> None:
        slot.episode += 1
        entry_id, team, seed = self.choose(slot.index, slot.episode)
        slot.opponent, slot.team, slot.seed = entry_id, team, int(seed)
        slot.actions, slot.steps, slot.ep_return = [], 0, 0.0
        slot.extra = {}
        spec = self.env_spec(slot, entry_id, team)
        slot.obs = self._call(self._owner[slot.index], "start", (slot.index, spec, slot.seed))
        slot.env = True   # marker: the environment lives in a worker

    def ensure_started(self) -> None:
        for slot in self.slots:
            if slot.env is None:
                self._start(slot)

    def observations(self) -> np.ndarray:
        return np.asarray([s.obs for s in self.slots], dtype=np.float32)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        n = len(self.slots)
        per_worker: list[list[tuple[int, list[int]]]] = [[] for _ in range(self.n_workers)]
        acts = []
        for i in range(n):
            a = [int(v) for v in np.asarray(actions[i]).reshape(-1)]
            acts.append(a)
            per_worker[self._owner[i]].append((i, a))
        for w in range(self.n_workers):
            self._conns[w].send(("step", per_worker[w]))
        results: dict[int, tuple] = {}
        for w in range(self.n_workers):
            for item in self._recv(w):
                results[item[0]] = item
        rewards = np.zeros(n, dtype=np.float64)
        dones = np.zeros(n, dtype=bool)
        infos: list[dict[str, Any]] = []
        for i, slot in enumerate(self.slots):       # slot order, as the serial manager
            _idx, obs, r, term, trunc, info, score = results[i]
            slot.actions.append(acts[i])
            slot.steps += 1
            slot.ep_return += r
            rewards[i] = r
            done = bool(term or trunc)
            dones[i] = done
            info["slot_team"] = slot.team
            info["slot_opponent"] = slot.opponent
            if done:
                gf, ga = score
                info["episode_end"] = {
                    "opponent": slot.opponent, "team": slot.team, "seed": slot.seed,
                    "length": slot.steps, "return": slot.ep_return,
                    "goals_for": gf, "goals_against": ga,
                    "outcome": "win" if gf > ga else ("loss" if gf < ga else "draw"),
                    "truncated": bool(trunc and not term),
                }
                self._start(slot)
            else:
                slot.obs = obs
            infos.append(info)
        return self.observations(), rewards, dones, infos

    # ------------------------------------------------------------------
    def state_dict(self) -> list[dict[str, Any]]:
        return [s.state_dict() for s in self.slots]

    def restore(self, states: list[dict[str, Any]]) -> None:
        if len(states) != len(self.slots):
            raise ReplayMismatch(f"{len(states)} slot states for {len(self.slots)} slots")
        for slot, st in zip(self.slots, states):
            slot.episode = int(st["episode"])
            slot.seed, slot.team, slot.opponent = int(st["seed"]), st["team"], st["opponent"]
            slot.extra = dict(st.get("extra") or {})
            spec = self.env_spec(slot, slot.opponent, slot.team)
            self._conns[self._owner[slot.index]].send(
                ("replay", (slot.index, spec, slot.seed, st["actions"])))
        for slot, st in zip(self.slots, states):
            obs, ret, steps, ended = self._recv(self._owner[slot.index])
            if ended:
                raise ReplayMismatch(f"slot {slot.index}: the replayed episode ended early")
            slot.actions = [[int(v) for v in a] for a in st["actions"]]
            slot.steps, slot.ep_return, slot.obs = steps, ret, obs
            slot.env = True
            if slot.steps != int(st["steps"]) or slot.ep_return != float(st["ep_return"]):
                raise ReplayMismatch(f"slot {slot.index}: replayed return/steps differ")
            if obs_digest(slot.obs) != st["obs_sha256"]:
                raise ReplayMismatch(f"slot {slot.index}: replayed observation differs")

    def in_flight_opponents(self) -> list[str]:
        return [s.opponent for s in self.slots if s.env is not None]

    def follow_priority(self) -> None:
        """Give every worker the trainer's current priority class."""
        cls = _priority_class()
        for w in range(self.n_workers):
            self._call(w, "priority", cls)

    def run_eval(self, agent: Any, protocol: Any, jobs: list[tuple[str, str, int]]) -> list[dict[str, Any]]:
        """Play evaluation episodes on the workers; rows in the jobs' order."""
        per_worker: list[list] = [[] for _ in range(self.n_workers)]
        for k, job in enumerate(jobs):
            per_worker[k % self.n_workers].append((k, job))
        for w in range(self.n_workers):
            self._conns[w].send(("eval", (agent, protocol, per_worker[w])))
        rows: dict[int, dict[str, Any]] = {}
        for w in range(self.n_workers):
            for k, row in self._recv(w):
                rows[k] = row
        return [rows[k] for k in range(len(jobs))]

    def close(self) -> None:
        for w, conn in enumerate(self._conns):
            try:
                conn.send(("close", None))
                conn.recv()
            except (EOFError, OSError, BrokenPipeError):
                pass
            conn.close()
        for p in self._procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
