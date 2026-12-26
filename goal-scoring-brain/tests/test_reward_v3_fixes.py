"""rewards/v3.py fixes (2026-12-08): shot_proxy cosine gate and the hold modes.

* C8 (GSB-RESEARCH-RECOMMENDATIONS): ``_shot_proxy`` compared a velocity
  component in cm/s with the cosine threshold 0.35.  The gate is now a real
  cosine; ``shot_proxy_legacy_units=True`` reproduces the old behaviour
  bit-for-bit (checked against the pre-fix field fingerprints).
* C9: ``hold`` pays 0.3/s for having touched the ball last, even while idle.
  ``hold_mode="potential"`` turns it into potential-based shaping; ``"off"``
  removes it.  The default stays ``"legacy"`` (Reward V3 reproducible).
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
from Box2D import b2Vec2

from envs.screen_env import ScreenEnv
from rewards.v3 import RewardV3

ROOT = Path(__file__).resolve().parents[1]


def _env(team: str = "orange", arena: str = "scfield") -> ScreenEnv:
    env = ScreenEnv(arena=arena, team=team, opponent="none", episode_seconds=30.0, max_goals=2)
    env.reset(seed=6)
    return env


def _proxy(env: ScreenEnv, vx: float, vy: float, **kw) -> float:
    fn = RewardV3(**kw)
    fn.reset(agent_team=env.agent_team, opponent_team=env.opponent_team,
             attack_dir=env.attack_dir, half_width_cm=env.half_width)
    env.ball.linearVelocity = b2Vec2(vx / 100.0, vy / 100.0)
    return fn._shot_proxy(env, True)


def _goal_dir(env: ScreenEnv) -> tuple[float, float]:
    gx, gy = env.arena.goal_centres[env.opponent_team]
    bx, by = env.ball_cm()
    n = math.hypot(gx - bx, gy - by)
    return (gx - bx) / n, (gy - by) / n


@pytest.mark.parametrize("team", ["blue", "orange"])
def test_the_alignment_gate_is_a_cosine(team):
    env = _env(team)
    ux, uy = _goal_dir(env)
    # 2000 cm/s at cos = 0.2 to the goal: a fast ball that is NOT a shot
    c = 0.2
    s = math.sqrt(1 - c * c)
    vx, vy = 2000 * (c * ux - s * uy), 2000 * (c * uy + s * ux)
    assert _proxy(env, vx, vy) == 0.0
    # the old units let it through (component 400 cm/s > 0.35)
    assert _proxy(env, vx, vy, shot_proxy_legacy_units=True) > 0.0
    # straight at the goal centre, 1800 cm/s: full pace x cosine 1
    assert _proxy(env, 1800 * ux, 1800 * uy) == pytest.approx(1.0, abs=1e-6)
    # 1350 cm/s straight: half pace
    assert _proxy(env, 1350 * ux, 1350 * uy) == pytest.approx(0.5, abs=1e-6)
    # cosine 0.5 at 1800 cm/s: quality 0.5
    c = 0.5
    s = math.sqrt(1 - c * c)
    assert _proxy(env, 1800 * (c * ux - s * uy), 1800 * (c * uy + s * ux)) == pytest.approx(0.5, abs=1e-6)
    # slow or backwards balls never pay
    assert _proxy(env, 800 * ux, 800 * uy) == 0.0
    assert _proxy(env, -2000 * ux, -2000 * uy) == 0.0


def test_legacy_units_reproduce_the_pre_fix_fingerprints():
    spec = importlib.util.spec_from_file_location("_ff", ROOT / "tests" / "_field_fingerprint.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    legacy = json.loads((ROOT / "tests" / "baselines" / "field_regression_fingerprint_shot_proxy_legacy.json")
                        .read_text(encoding="utf-8"))["cases"]
    init = RewardV3.__init__

    def legacy_init(self, *a, **k):
        k.setdefault("shot_proxy_legacy_units", True)
        init(self, *a, **k)

    RewardV3.__init__ = legacy_init
    try:
        for case in legacy:
            if case.startswith("ScreenEnv"):
                assert mod.fingerprint(*case.split("|")) == legacy[case], case
    finally:
        RewardV3.__init__ = init


def _possession_sequence(mode: str, steps_holding: int = 60, **kw) -> list[float]:
    """Agent touches once, holds possession, then the opponent touches."""
    env = _env("orange")
    fn = RewardV3(hold_mode=mode, **kw)
    fn.reset(agent_team=env.agent_team, opponent_team=env.opponent_team,
             attack_dir=env.attack_dir, half_width_cm=env.half_width)
    common = dict(goal_team=None, ball_velocity_before=(0.0, 0.0),
                  control={"move": 0.0, "jump": False, "boost": False}, jump_pressed=False)
    env.ball.linearVelocity = b2Vec2(0.0, 0.0)
    out = [fn.compute(env, touches=[env.agent_team], **common).hold]
    for _ in range(steps_holding):
        out.append(fn.compute(env, touches=[], **common).hold)
    out.append(fn.compute(env, touches=[env.opponent_team], **common).hold)
    return out


def test_legacy_hold_is_farmable_and_off_pays_nothing():
    legacy = _possession_sequence("legacy", 300)
    assert sum(legacy) == pytest.approx(0.01 * 301)          # 10 s of doing nothing: +3.0
    assert all(v == 0.0 for v in _possession_sequence("off", 300))


def test_potential_hold_is_bounded_and_telescopes():
    gamma, c = 0.995, 0.3
    seq = _possession_sequence("potential", 300, hold_potential=c, hold_gamma=gamma)
    assert seq[0] == pytest.approx(gamma * c)                  # gaining possession
    assert all(v == pytest.approx((gamma - 1) * c) for v in seq[1:-1])   # holding costs a little
    assert seq[-1] == pytest.approx(-c)                        # losing it
    # discounted sum telescopes to gamma^T Phi_T - Phi_0 = 0 - 0
    disc = sum(gamma ** t * v for t, v in enumerate(seq))
    assert disc == pytest.approx(0.0, abs=1e-9)
    # undiscounted, holding never pays: farming is impossible
    assert sum(seq) < 0.0
    assert sum(_possession_sequence("potential", 3000, hold_potential=c, hold_gamma=gamma)) < sum(seq)


def test_potential_hold_is_cleared_by_a_goal_and_reset():
    env = _env("orange")
    fn = RewardV3(hold_mode="potential", hold_potential=0.3, hold_gamma=0.995)
    fn.reset(agent_team=env.agent_team, opponent_team=env.opponent_team,
             attack_dir=env.attack_dir, half_width_cm=env.half_width)
    common = dict(ball_velocity_before=(0.0, 0.0),
                  control={"move": 0.0, "jump": False, "boost": False}, jump_pressed=False)
    fn.compute(env, touches=[env.agent_team], goal_team=None, **common)
    scored = fn.compute(env, touches=[], goal_team=env.opponent_team, **common)
    assert scored.hold == pytest.approx(-0.3)
    assert scored.goal == fn.goal_reward
    fn.compute(env, touches=[env.agent_team], goal_team=None, **common)
    fn.reset(agent_team=env.agent_team, opponent_team=env.opponent_team,
             attack_dir=env.attack_dir, half_width_cm=env.half_width)
    assert fn.compute(env, touches=[], goal_team=None, **common).hold == 0.0


def test_unknown_hold_mode_is_refused():
    with pytest.raises(ValueError):
        RewardV3(hold_mode="sometimes")


def test_touch_then_idle_episode_no_longer_farms_with_potential():
    """The empirical farm: one touch, then idle for the rest of the episode."""
    totals = {}
    for mode in ("legacy", "potential"):
        env = ScreenEnv(arena="scfield", team="orange", opponent="idle", episode_seconds=12.0,
                        max_goals=2, reward_fn=RewardV3(hold_mode=mode))
        env.reset(seed=3)
        touched = False
        hold = 0.0
        done = False
        while not done:
            if not touched:
                bx = env.ball_cm()[0]
                cx = env.agent_car.to_cm()[0]
                # crude approach: drive toward the ball until the first
                # contact (V3 drive is car-frame along the bridge's heading
                # estimate; the game turns the car around, it has no reverse)
                toward = 1.0 if bx > cx else -1.0
                action = [2 if toward * math.cos(env._heading_rad) >= 0.0 else 0, 0, 0, 0]
            else:
                action = [1, 0, 0, 0]
            _o, _r, term, trunc, info = env.step(action)
            hold += info["reward_breakdown"]["hold"]
            touched = touched or any(c.team == env.agent_team for c in env.listener.new_contacts)
            done = term or trunc
        assert touched
        totals[mode] = hold
    # legacy pays +0.01 per held step (0.40 here since the 2026-12-10 kickoff layout;
    # it was > 0.5 with the old, farther spawns); potential stays bounded
    assert totals["legacy"] > 0.3 and totals["legacy"] > totals["potential"] + 0.3
    assert totals["potential"] <= 0.3 + 1e-9
