"""GSB-OPPONENT-VIEW.md: the self-play opponent sees its OWN car and HUD."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from envs.screen_env import ScreenEnv  # noqa: E402


def test_the_opponent_bridge_tracks_the_opponents_car():
    for agent_team in ("orange", "blue"):
        env = ScreenEnv(arena="scfield", team=agent_team, opponent="none", episode_seconds=10.0)
        env.set_absolute_ground(True)
        env.reset(seed=5)
        for _ in range(30):
            env.step(np.array([2, 0, 0, 0]))
            env.observation_for(env.opponent_team)
        snap = env.snapshot_v2()
        frame = env._seat_frame(env.projector.project(snap), snap, env.opponent_team)
        bridge = env._opponent_observation_bridge
        _obs, diag = bridge.build(**frame.as_bridge_kwargs(), now_s=2.0, frame_height=519,
                                  score_for=0, score_against=0, elapsed_s=2.0, max_steps=300)
        own = env.cars[env.opponent_team].pos
        other = env.cars[env.agent_team].pos
        assert abs(diag["car_cm"][0] - own[0]) < 80.0
        assert abs(diag["opponent_cm"][0] - other[0]) < 80.0


def test_the_opponent_hud_is_its_own():
    env = ScreenEnv(arena="scfield", team="orange", opponent="none", episode_seconds=10.0)
    env.reset(seed=2)
    env.cars[env.agent_team].boost_fuel = 0.0
    snap = env.snapshot_v2()
    frame = env.projector.project(snap)
    seat = env._seat_frame(frame, snap, env.opponent_team)
    assert seat.car_px == frame.opponent_px and seat.opponent_px == frame.car_px
    assert seat.boost_available == bool(snap.mechanics[env.opponent_team].boost_fuel > 0.0)
