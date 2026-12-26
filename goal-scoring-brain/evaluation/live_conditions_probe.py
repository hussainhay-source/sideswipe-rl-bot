"""How a policy behaves in the simulator under live-like observation conditions.

For a checkpoint (the deployed one by default), as ORANGE (the live colour),
against a scripted opponent, measure per episode:
* touches: steps where the agent's car touched the ball (ball chasing);
* key_change_rate: share of steps whose pressed-key set (W/A/S/D/Space/Shift,
  from the same live ActionBridge intent the game receives) differs from the
  previous step's - the "stutter" seen live (live run 2026-12-08 03:58:
  1,358 key changes in 2,416 controlled frames = 0.56);
* action_change_rate: share of steps whose policy action vector changed.

Conditions (applied to the policy's observation only; the simulator is exact):
* clean: the observation as trained;
* delay_k: the observation from k steps ago (live frame age ~60 ms = 2 steps);
* drop_p: with probability p the previous observation is reused (lost frames;
  live: 693 vision-loss frames of 2,416);
* noise_s: Gaussian noise of s (in normalised units, std 1) on every feature;
* live: delay 2 + drop 0.25 + noise 0.15 together;
* repeat_3: a decision every 3 steps (10 Hz), held in between (action repeat).
Numbers only; deterministic per seed.  No game, no input.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.screen_env import ScreenEnv  # noqa: E402
from training.ppo import load_checkpoint  # noqa: E402

CONDITIONS: dict[str, dict[str, float]] = {
    "clean": {},
    "delay_2": {"delay": 2},
    "drop_0.25": {"drop": 0.25},
    "noise_0.15": {"noise": 0.15},
    "live": {"delay": 2, "drop": 0.25, "noise": 0.15},
    "repeat_3": {"repeat": 3},
    "live+repeat_3": {"delay": 2, "drop": 0.25, "noise": 0.15, "repeat": 3},
}


def _keys(intent: Any) -> frozenset:
    k = set()
    sx, sy = float(intent.steer), float(intent.move_y)
    if sx > 0.5:
        k.add("D")
    elif sx < -0.5:
        k.add("A")
    if sy > 0.5:
        k.add("W")
    elif sy < -0.5:
        k.add("S")
    if intent.jump:
        k.add("SPACE")
    if intent.boost:
        k.add("SHIFT")
    return frozenset(k)


def run_episode(policy, normaliser, cond: dict, opponent: str, seed: int, team: str = "orange",
                episode_seconds: float = 30.0) -> dict[str, Any]:
    rng = np.random.default_rng([seed, 99])
    env = ScreenEnv(arena="scfield", team=team, opponent=opponent, episode_seconds=episode_seconds, max_goals=2)
    obs, _ = env.reset(seed=seed)
    intents: list = []
    original = env.action_bridge.to_intent

    def spy(*a, **k):
        intent, diag = original(*a, **k)
        intents.append(_keys(intent))
        return intent, diag

    env.action_bridge.to_intent = spy
    history: deque = deque(maxlen=int(cond.get("delay", 0)) + 1)
    seen = None
    touches = steps = action_changes = 0
    last_action = None
    done = False
    while not done:
        history.append(np.asarray(obs, dtype=np.float64))
        o = history[0]
        if seen is not None and rng.random() < cond.get("drop", 0.0):
            o = seen
        seen = o
        x = normaliser.normalise(o[None, :])
        if cond.get("noise"):
            x = x + rng.normal(0.0, cond["noise"], size=x.shape)
        if last_action is None or steps % int(cond.get("repeat", 1)) == 0:
            action = policy.act(x, rng, greedy=True)[0][0]   # a new decision
        else:
            action = last_action                              # hold the previous decision
        if last_action is not None and not np.array_equal(action, last_action):
            action_changes += 1
        last_action = action
        obs, _r, term, trunc, _info = env.step(np.asarray(action, dtype=np.int64))
        done = bool(term or trunc)
        steps += 1
        if env.agent_team in {c.team for c in env.listener.new_contacts}:
            touches += 1
    agent_intents = intents  # the spy is on the agent's bridge only (the opponent has its own)
    changes = sum(1 for a, b in zip(agent_intents, agent_intents[1:]) if a != b)
    return {"touches": touches, "steps": steps, "goals_for": int(env.score[env.agent_team]),
            "key_change_rate": changes / max(1, len(agent_intents) - 1),
            "action_change_rate": action_changes / max(1, steps - 1)}


def evaluate(checkpoint: Path, episodes: int, opponents: list[str], base_seed: int) -> dict[str, Any]:
    policy, _o, normaliser, _m = load_checkpoint(checkpoint, np.random.default_rng(0))
    out: dict[str, Any] = {"checkpoint": str(checkpoint), "episodes": episodes, "opponents": opponents,
                           "base_seed": base_seed, "conditions": CONDITIONS, "results": {}}
    for name, cond in CONDITIONS.items():
        for opp in opponents:
            rows = [run_episode(policy, normaliser, cond, opp, base_seed + i) for i in range(episodes)]
            t = np.array([r["touches"] for r in rows], float)
            out["results"][f"{name}|{opp}"] = {
                "touches_mean": round(float(t.mean()), 2),
                "touches_ci95": [round(float(t.mean() - 1.96 * t.std(ddof=1) / np.sqrt(len(t))), 2),
                                 round(float(t.mean() + 1.96 * t.std(ddof=1) / np.sqrt(len(t))), 2)],
                "episodes_ge5_touches": int((t >= 5).sum()),
                "goals_for": int(sum(r["goals_for"] for r in rows)),
                "key_change_rate": round(float(np.mean([r["key_change_rate"] for r in rows])), 3),
                "action_change_rate": round(float(np.mean([r["action_change_rate"] for r in rows])), 3),
            }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--opponents", default="idle,chaser")
    ap.add_argument("--base-seed", type=int, default=7000)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.checkpoint is None:
        from live.launcher_config import DEFAULT_CHECKPOINT
        a.checkpoint = Path(DEFAULT_CHECKPOINT)
    res = evaluate(a.checkpoint, a.episodes, a.opponents.split(","), a.base_seed)
    text = json.dumps(res, indent=2)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        if a.out.exists():
            raise SystemExit(f"refusing to overwrite {a.out}")
        a.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
