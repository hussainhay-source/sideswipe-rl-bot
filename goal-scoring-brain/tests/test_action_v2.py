"""Action V2 space tests: the space itself, its decoding and its limits."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from gymnasium import spaces

from actions.v1 import ActionV1
from actions.v2 import (
    ACTION_COUNT,
    ACTION_LABELS,
    ACTION_MEANINGS,
    AIR_CONTROL_VALUES,
    AIR_ROLL_VALUES,
    DRIVE_VALUES,
    FLIP_DIRECTIONS,
    FLIP_LABELS,
    JUMP_VALUES,
    BOOST_VALUES,
    ActionV2,
)
from envs.action_v2_env import ActionV2Env
from envs.match_env import MatchEnv
from observations.v2 import OBS_V2_DIM


def test_action_space_is_exact_multidiscrete():
    env = ActionV2Env(arena="basic", opponent="none", episode_seconds=1.0)
    assert isinstance(env.action_space, spaces.MultiDiscrete)
    assert env.action_space.nvec.tolist() == [3, 2, 2, 9, 3, 3]
    assert int(np.prod(env.action_space.nvec)) == 972
    assert ACTION_COUNT == 972
    assert len(ACTION_MEANINGS) == 972
    assert len(ACTION_LABELS) == 972


def test_every_dimension_has_the_documented_cardinality():
    assert len(DRIVE_VALUES) == 3
    assert len(JUMP_VALUES) == 2
    assert len(BOOST_VALUES) == 2
    assert len(FLIP_DIRECTIONS) == 9
    assert len(AIR_ROLL_VALUES) == 3
    assert len(AIR_CONTROL_VALUES) == 3


def test_flip_directions_are_the_eight_joystick_directions_plus_neutral():
    assert FLIP_DIRECTIONS[0] == (0.0, 0.0)
    assert FLIP_LABELS[0] == "neutral"
    for index in range(1, 9):
        x, y = FLIP_DIRECTIONS[index]
        assert abs((x * x + y * y) - 1.0) < 1e-9
    assert FLIP_LABELS[3] == "forward"
    assert FLIP_LABELS[7] == "back"


def test_all_meanings_are_unique_and_cover_the_whole_product():
    assert len(set(ACTION_MEANINGS)) == len(ACTION_MEANINGS)
    expected = set(
        itertools.product(range(3), range(2), range(2), range(9), range(3), range(3))
    )
    assert set(ACTION_MEANINGS) == expected


@pytest.mark.parametrize(
    "meaning,expected",
    [
        ((0, 0, 0, 0, 0, 0), {"move": -1.0, "jump": False, "boost": False}),
        ((2, 1, 1, 3, 1, 2), {"move": 1.0, "jump": True, "boost": True}),
    ],
)
def test_decoding_is_exact(meaning, expected):
    control = ActionV2.to_control(meaning)
    for key, value in expected.items():
        assert control[key] == value
    assert control["flip_dir"] == FLIP_DIRECTIONS[meaning[3]]
    assert control["air_roll"] == (0.0, 1.0, -1.0)[meaning[4]]
    assert control["air_control"] == (0.0, 1.0, -1.0)[meaning[5]]


def test_invalid_actions_are_rejected():
    with pytest.raises(ValueError):
        ActionV2.to_control([3, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError):
        ActionV2.to_control([0, 0, 0, 9, 0, 0])
    with pytest.raises(ValueError):
        ActionV2.to_control([0, 0, 0, 0, 3, 0])
    with pytest.raises(ValueError):
        ActionV2.to_control([0, 0, 0, 0, 0, 0, 0])
    with pytest.raises(ValueError):
        ActionV2.to_control([0, 0, 0, 0, 0, 1.5])


def test_v1_actions_map_into_v2_without_changing_their_meaning():
    for v1 in ActionV1.meanings:
        v2 = ActionV2.from_v1(v1)
        assert v2.shape == (6,)
        control = ActionV2.to_control(v2)
        v1_control = ActionV1.to_control(v1)
        assert control["move"] == v1_control["move"]
        assert control["jump"] == v1_control["jump"]
        assert control["boost"] == v1_control["boost"]
        # V1 had no flip or air channels, so they must stay neutral.
        assert control["flip_dir"] == (0.0, 0.0)
        assert control["air_roll"] == 0.0
        assert control["air_control"] == 0.0


def test_describe_is_consistent_with_the_decoded_control():
    described = ActionV2.describe([2, 1, 0, 8, 2, 1])
    control = ActionV2.to_control([2, 1, 0, 8, 2, 1])
    assert described["drive"] == control["move"]
    assert described["jump_held"] == control["jump"]
    assert described["boost_held"] == control["boost"]
    assert described["flip_local"] == list(control["flip_dir"])
    assert described["air_roll"] == "cw"
    assert described["air_control"] == "nose-up"


def test_environment_uses_the_v2_space_and_the_v2_observation():
    env = ActionV2Env(arena="basic", opponent="none", episode_seconds=2.0)
    obs, info = env.reset(seed=1)
    assert env.action_space.nvec.tolist() == [3, 2, 2, 9, 3, 3]
    assert obs.shape == (OBS_V2_DIM,)
    assert obs.dtype == np.float32
    assert info["action_space"] == "MultiDiscrete([3,2,2,9,3,3])"
    assert info["action_count"] == 972
    assert info["raw_state_schema"] == "gsb.raw_state.v2"
    assert info["observation_dim"] == OBS_V2_DIM


def test_observation_v1_is_still_available_and_unchanged():
    """Observation V1 must keep working next to V2 (regression guard)."""
    from observations.v1 import OBS_DIM, ObservationV1

    assert OBS_DIM == 88
    env = MatchEnv(arena="basic", opponent="none", episode_seconds=2.0)
    obs, _ = env.reset(seed=1)
    assert obs.shape == (88,)
    assert env.observation_space.contains(obs)
    assert ObservationV1().build(env.snapshot()).shape == (88,)


def test_all_972_actions_are_accepted_by_the_environment():
    """Every syntactically valid action must run without error."""
    env = ActionV2Env(arena="basic", opponent="none", episode_seconds=30.0)
    env.reset(seed=17)
    executed = 0
    for action in ACTION_MEANINGS:
        obs, reward, terminated, truncated, info = env.step(list(action))
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)
        assert "shot_events" in info
        executed += 1
        if terminated or truncated:
            env.reset(seed=17)
    assert executed == len(ACTION_MEANINGS) == 972


def test_action_v1_is_still_available_and_unchanged():
    """Action V1 must keep working next to V2 (regression guard)."""
    assert ActionV1.space().nvec.tolist() == [3, 2, 2]
    assert len(ActionV1.meanings) == 12
    control = ActionV1.to_control((2, 1, 1))
    assert control["move"] == 1.0
    assert control["jump"] is True
    assert control["boost"] is True
    assert control["roll"] == 0.0
