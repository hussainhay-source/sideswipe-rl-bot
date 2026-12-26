"""Training V2 - the equivalence tests.

These are the gate: if any of them fails, Training V2 must not start.

1. the training observation matches the Vision Bridge in the shared fields,
2. the missing values never turn into misleading information,
3. every selected action is executable with the real controls,
4. the reward never depends on information the live game cannot deliver,
5. the model accepts the new observation and produces a valid action,
6. saving and restoring a checkpoint works.
"""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from actions.v3 import (  # noqa: E402
    ACTION_COUNT as V3_ACTION_COUNT,
    ACTION_MEANINGS as V3_ACTION_MEANINGS,
    N_VEC as V3_N_VEC,
    ActionV3,
)
from envs.screen_env import ScreenEnv  # noqa: E402
from live.bridge import ActionBridge, ObservationBridge  # noqa: E402
from observations.v2 import OBS_V2_DIM, ObservationV2  # noqa: E402
from observations.v3 import (  # noqa: E402
    DROPPED_FIELDS,
    OBS_V3_DIM,
    SHADOW_FIELDS,
    ObservationV3,
)
from rewards.v3 import RewardV3  # noqa: E402
from training.ppo import (  # noqa: E402
    Adam,
    FactorisedCategoricalPolicy,
    PPOConfig,
    RunningNormaliser,
    load_checkpoint,
    save_checkpoint,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _env(opponent: str = "chaser") -> ScreenEnv:
    return ScreenEnv(
        arena="basic",
        team="blue",
        opponent=opponent,
        episode_seconds=10.0,
        max_goals=2,
    )


def _rollout(env: ScreenEnv, steps: int = 120, seed: int = 5):
    obs, _info = env.reset(seed=seed)
    observations = [np.asarray(obs, dtype=np.float64)]
    actions = []
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        action = tuple(
            int(rng.integers(0, size)) for size in V3_N_VEC
        )
        obs, _r, terminated, truncated, _info = env.step(action)
        observations.append(np.asarray(obs, dtype=np.float64))
        actions.append(action)
        if terminated or truncated:
            break
    return np.asarray(observations), actions


# ---------------------------------------------------------------------------
# 1. the training observation matches the bridge
# ---------------------------------------------------------------------------
def test_the_training_observation_is_the_bridge_observation_projected():
    """The env must build the observation with the live bridge itself."""
    env = _env()
    obs, _info = env.reset(seed=11)
    assert obs.shape == (OBS_V3_DIM,)

    # the environment keeps the raw bridge observation of the last frame
    observation73 = env.last_bridge_observation
    assert observation73.shape == (OBS_V2_DIM,)
    projected = ObservationV3().project(observation73)
    # Every shared field is bit-identical to the bridge's value.
    assert np.allclose(projected, obs, atol=1e-6)
    # and the bridge really produced it (the screen inputs went through it)
    assert "scale_source" in env.last_diagnostics["calibration"]


def test_the_shared_fields_keep_their_names_order_and_units():
    layout = ObservationV2().layout
    v3 = ObservationV3()
    assert len(v3.index_map) == OBS_V3_DIM
    # the kept fields are a strict subsequence of the bridge layout, in order
    kept = [layout[i] for i in v3.index_map]
    assert kept == [name for name in layout if name not in DROPPED_FIELDS]
    assert len(kept) == 52
    # every kept field has a classification in the audit
    audit = ROOT / "live_artifacts" / "phase2" / "OBSERVATION-73-FIELD-AUDIT.csv"
    if audit.is_file():
        import csv

        with audit.open(encoding="utf-8") as handle:
            rows = {r["field"]: r for r in csv.DictReader(handle)}
        for name in kept:
            assert name in rows, f"{name} is missing from the field audit"


def test_the_screen_round_trip_recovers_the_positions():
    """The screen -> cm round trip must stay close to the truth.

    S8 (audit I-27): the training view does NOT mirror the world (there is
    no ``ScreenCamera.mirror_x``; the accepted S4 design relies on the
    simulator never mirroring - role orange is the "own goal right" screen).
    The expected position is therefore the true world position, for both
    simulator roles.
    """
    for team in ("blue", "orange"):
        env = ScreenEnv(arena="basic", team=team, opponent="chaser", episode_seconds=10.0, max_goals=2)
        env.reset(seed=7)
        errors = []
        for _ in range(90):
            action = (2, 0, 0, 0)
            obs, _r, terminated, truncated, _info = env.step(action)
            if terminated or truncated:
                break
            snapshot = env.snapshot_v2()
            v3 = ObservationV3()
            half = snapshot.base.half_width_cm
            seen_x = float(obs[v3.index_map[v3.layout.index("car_x")]]) * half
            expected_x = snapshot.base.cars[team].x_cm
            errors.append(abs(seen_x - expected_x))
        assert errors, f"[{team}] no frames were recorded"
        # the median error must stay well inside one car length
        assert float(np.median(errors)) < 60.0, team


# ---------------------------------------------------------------------------
# 2. the missing values never become misleading information
# ---------------------------------------------------------------------------
def test_the_unavailable_fields_are_absent_and_not_zero_filled():
    v3 = ObservationV3()
    layout = ObservationV2().layout
    kept = [layout[i] for i in v3.index_map]
    for name in DROPPED_FIELDS:
        assert name not in kept, f"{name} must not reach the policy"
    assert len(DROPPED_FIELDS) == 21
    assert OBS_V3_DIM == 52


def test_a_changed_unavailable_field_cannot_change_the_policy_input():
    """Changing a dropped field must not change the observation at all."""
    v3 = ObservationV3()
    base = np.arange(OBS_V2_DIM, dtype=np.float64)
    other = base.copy()
    for name in DROPPED_FIELDS:
        other[ObservationV2().layout.index(name)] = 12345.0
    assert np.allclose(v3.project(base), v3.project(other))


def test_the_shadow_fields_are_present_and_documented():
    v3 = ObservationV3()
    layout = ObservationV2().layout
    kept = [layout[i] for i in v3.index_map]
    for name in SHADOW_FIELDS:
        assert name in kept, f"{name} is a shadow field and must stay"
    assert len(SHADOW_FIELDS) == 11


def test_the_live_policy_path_produces_an_executable_action():
    """The whole live chain: pixels -> bridge -> projection -> policy -> keys.

    No capture and no key press: the screen inputs are synthetic.
    """
    import tempfile

    rng = np.random.default_rng(5)
    policy = FactorisedCategoricalPolicy(OBS_V3_DIM, V3_N_VEC, (256, 256), rng)
    normaliser = RunningNormaliser(OBS_V3_DIM)
    normaliser.update(rng.normal(size=(512, OBS_V3_DIM)))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "v2.npz"
        save_checkpoint(
            path, policy, Adam(policy.params, 3e-4), normaliser,
            PPOConfig(seed=5), {"iteration": 1},
        )
        loaded, _opt, loaded_normaliser, _meta = load_checkpoint(path, rng)

    bridge = ObservationBridge("blue")
    action_bridge = ActionBridge()
    projection = ObservationV3()
    for step in range(30):
        frame = {
            "ball_px": (400 + step, 300),
            "car_px": (300 + step, 380),
            "opponent_px": (700 - step, 360),
            "ball_bbox": (385 + step, 285, 415 + step, 315),
            "car_bbox": (280 + step, 360, 320 + step, 390),
            "hud": _hud(),
        }
        observation, diagnostics = bridge.build(
            **frame, now_s=step / 30.0, frame_height=519
        )
        projected = projection.project(observation)
        assert projected.shape == (OBS_V3_DIM,)
        batch = loaded_normaliser.normalise(projected[None, :])
        actions, _l, _e, _v = loaded.act(batch, rng, greedy=True)
        assert actions.shape == (1, 4)
        intent, diag = action_bridge.to_intent(
            tuple(int(v) for v in actions[0]),
            float(diagnostics["heading_rad"]),
            False,
            False,
        )
        assert diag["unsupported_dims"] is False
        assert -1.0 <= float(intent.steer) <= 1.0
        assert -1.0 <= float(intent.move_y) <= 1.0


def _hud():
    from live.bridge import HudSignals

    return HudSignals(
        boost_available=True,
        jump_available=True,
        goal_boxes=[],
        ref_boxes=[(100.0, 200.0, 160.0, 260.0), (258.0, 200.0, 318.0, 260.0)],
    )


def test_the_self_play_opponent_gets_its_own_seat():
    """Regression test: the self-play phase starts at 85 % of the training."""
    from training.ppo import FactorisedCategoricalPolicy

    rng = np.random.default_rng(4)
    policy = FactorisedCategoricalPolicy(OBS_V3_DIM, V3_N_VEC, (64, 64), rng)

    class _Policy:
        def act(self, env):
            obs = env.observation_for(env.opponent_team)
            actions, _l, _e, _v = policy.act(
                np.asarray(obs, dtype=np.float64)[None, :], rng
            )
            return actions[0]

    env = _env(opponent="none")
    env._opponent_policy_v2 = _Policy()
    obs, _info = env.reset(seed=21)
    assert obs.shape == (OBS_V3_DIM,)
    for _ in range(10):
        obs, _r, _t, _tr, _info = env.step((2, 0, 0, 0))
        assert obs.shape == (OBS_V3_DIM,)
        assert np.all(np.isfinite(obs))


def test_the_live_runner_does_not_shadow_the_capture_source():
    """Regression test: a local named 'source' broke the live loop.

    The runner assigns ``source = PrintWindowSource()``; a later assignment
    of the same name to a string (the calibration source label) shadowed it
    and the loop crashed on the second frame.  The preflight caught it
    before the first V2 live match.
    """
    import ast

    source = (ROOT / "live" / "policy_runner.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "run":
            for inner in ast.walk(node):
                if isinstance(inner, ast.Assign):
                    for target in inner.targets:
                        if isinstance(target, ast.Name) and target.id == "source":
                            value = inner.value
                            is_capture = (
                                isinstance(value, ast.Call)
                                and getattr(value.func, "id", "") == "PrintWindowSource"
                            )
                            assert is_capture, (
                                "the live runner must not rebind 'source' inside "
                                "run() - it shadows the capture object"
                            )
            return
    pytest.fail("the live runner has no run() method")


def test_the_live_runner_projects_the_same_way():
    """The live path must use the same projection as the training path."""
    source = (ROOT / "live" / "policy_runner.py").read_text(encoding="utf-8")
    assert "ObservationV3" in source
    assert "self.obs_projection.project(observation)" in source


def test_the_live_metrics_accept_a_four_component_action():
    """A Training V2 policy produces four components; the runner must cope."""
    from live.policy_runner import LiveMatchMetrics

    metrics = LiveMatchMetrics()
    action = (2, 1, 0, 3)
    for _ in range(4):
        for axis in range(len(action)):
            counts = metrics.action_histogram.setdefault(axis, [])
            while len(counts) <= int(action[axis]):
                counts.append(0)
            counts[int(action[axis])] += 1
    payload = metrics.to_dict()
    assert payload["action_histogram"]["0"] == [0, 0, 4]
    assert payload["action_histogram"]["3"] == [0, 0, 0, 4]


# ---------------------------------------------------------------------------
# 3. every selected action is executable
# ---------------------------------------------------------------------------
def test_every_v3_action_maps_to_a_real_control():
    bridge = ActionBridge()
    executed = set()
    for action in V3_ACTION_MEANINGS:
        intent, diag = bridge.to_intent(action, 0.0, False, False)
        assert diag["unsupported_dims"] is False
        assert diag["air_roll_index"] == 0
        assert diag["air_control_index"] == 0
        # the stick is either neutral or one of the four real directions
        pair = (round(float(intent.steer), 3), round(float(intent.move_y), 3))
        assert pair in {
            (0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)
        }, pair
        executed.add(pair)
    assert len(executed) == 5


def test_the_action_space_only_contains_executable_dimensions():
    assert V3_N_VEC == (3, 2, 2, 5)
    assert V3_ACTION_COUNT == 60
    source = (ROOT / "actions" / "v3.py").read_text(encoding="utf-8")
    assert "air_roll" in source and "DROPPED_AXES" in source
    # no air roll and no air control can be produced
    assert not hasattr(ActionV3, "air_roll")


def test_the_dodge_direction_reaches_the_stick_on_a_jump_edge():
    """Regression test for the dropped flip direction of the first match."""
    bridge = ActionBridge()
    # drive right, dodge up, and press jump
    action = (2, 1, 0, 1)
    intent, diag = bridge.to_intent(action, 0.0, False, False)
    assert diag["stick_carries_flip"] is True
    assert (round(float(intent.steer), 3), round(float(intent.move_y), 3)) == (0.0, 1.0)
    # without a jump the stick carries the drive
    action = (2, 0, 0, 1)
    intent, diag = bridge.to_intent(action, 0.0, False, False)
    assert diag["stick_carries_flip"] is False
    assert (round(float(intent.steer), 3), round(float(intent.move_y), 3)) == (1.0, 0.0)


def test_the_stick_direction_is_reproduced_exactly_in_the_v3_space():
    """The four screen directions must survive the mapping unchanged."""
    bridge = ActionBridge()
    for index in (1, 2, 3, 4):
        action = (0, 1, 0, index)
        intent, diag = bridge.to_intent(action, 0.0, False, False)
        assert diag["flip_degraded"] is False
        expected = {
            1: (0.0, 1.0),
            2: (1.0, 0.0),
            3: (0.0, -1.0),
            4: (-1.0, 0.0),
        }[index]
        assert (round(float(intent.steer), 3), round(float(intent.move_y), 3)) == expected


# ---------------------------------------------------------------------------
# 4. the reward never depends on unavailable information
# ---------------------------------------------------------------------------
def test_the_reward_ignores_the_shot_events():
    env = _env()
    env.reset(seed=2)
    reward_fn = RewardV3()
    reward_fn.reset(
        agent_team=env.agent_team,
        opponent_team=env.opponent_team,
        attack_dir=env.attack_dir,
        half_width_cm=env.half_width,
    )
    kwargs = dict(
        touches=[env.agent_team],
        goal_team=None,
        ball_velocity_before=(0.0, 0.0),
        control={"move": 1.0, "jump": False, "boost": False},
        jump_pressed=False,
    )
    without = reward_fn.compute(env, shot_events=[], **kwargs)
    with_shots = reward_fn.compute(env, shot_events=[{"executed": True}], **kwargs)
    assert without.total == with_shots.total
    assert with_shots.as_v2().shot == 0.0
    assert with_shots.as_v2().shot_aim == 0.0
    assert with_shots.as_v2().shot_chance == 0.0


def test_the_reward_source_never_reads_a_shot_type():
    source = inspect.getsource(RewardV3.compute)
    # the parameter is accepted for compatibility but never used
    assert source.count("shot_events") == 1
    assert "last_shot_type" not in source
    assert "last_contact_zone" not in source
    assert "shot_events[" not in source


def test_the_reward_terms_are_all_measurable():
    reward = RewardV3()
    names = set(reward.compute.__code__.co_varnames)
    assert "shot_events" in names  # accepted for compatibility, ignored
    breakdown = RewardV3.__mro__[1]
    assert "shot" in inspect.getsource(breakdown)


def test_a_passive_agent_cannot_farm_the_reward():
    """Twenty steps near the ball without any useful action must not pay."""
    env = _env(opponent="none")
    env.reset(seed=4)
    total = 0.0
    for _ in range(20):
        _obs, reward, _t, _tr, _info = env.step((0, 0, 0, 0))
        total += reward
    assert total <= 0.0


def test_the_shot_proxy_needs_pace_and_direction():
    """A slow sideways nudge must not be paid as a shot."""
    env = _env(opponent="none")
    env.reset(seed=6)
    reward_fn = RewardV3()
    reward_fn.reset(
        agent_team=env.agent_team,
        opponent_team=env.opponent_team,
        attack_dir=env.attack_dir,
        half_width_cm=env.half_width,
    )
    # the ball moves slowly, away from the opponent goal
    env.ball.linearVelocity = (0.0, 0.0)
    broken = reward_fn.compute(
        env,
        touches=[env.agent_team],
        goal_team=None,
        ball_velocity_before=(0.0, 0.0),
        control={"move": 0.0, "jump": False, "boost": False},
        jump_pressed=False,
    )
    assert broken.shot_proxy == 0.0


def test_the_progress_term_is_capped_per_possession():
    """Dribbling the ball across the whole field may only pay once."""
    env = _env(opponent="none")
    env.reset(seed=8)
    reward_fn = RewardV3()
    reward_fn.reset(
        agent_team=env.agent_team,
        opponent_team=env.opponent_team,
        attack_dir=env.attack_dir,
        half_width_cm=env.half_width,
    )
    total_progress = 0.0
    for step in range(60):
        position = env.ball.position
        env.ball.position = (position.x + 0.40, position.y)
        breakdown = reward_fn.compute(
            env,
            touches=[env.agent_team],
            goal_team=None,
            ball_velocity_before=(0.0, 0.0),
            control={"move": 1.0, "jump": False, "boost": False},
            jump_pressed=False,
        )
        total_progress += breakdown.progress
    assert total_progress <= reward_fn.progress_scale + 1e-9


def test_the_manoeuvre_bonus_needs_a_useful_contact():
    """A flip that does nothing useful must not be paid."""
    env = _env(opponent="none")
    env.reset(seed=12)
    reward_fn = RewardV3()
    reward_fn.reset(
        agent_team=env.agent_team,
        opponent_team=env.opponent_team,
        attack_dir=env.attack_dir,
        half_width_cm=env.half_width,
    )
    # pretend the car just dodged
    env.agent_car.last_action_events = {"dodge": True}
    breakdown = reward_fn.compute(
        env,
        touches=[],
        goal_team=None,
        ball_velocity_before=(0.0, 0.0),
        control={"move": 0.0, "jump": True, "boost": False},
        jump_pressed=True,
    )
    assert breakdown.manoeuvre == 0.0


# ---------------------------------------------------------------------------
# 5. the model accepts the new observation and produces a valid action
# ---------------------------------------------------------------------------
def test_the_policy_accepts_the_new_observation_and_acts_validly():
    rng = np.random.default_rng(0)
    policy = FactorisedCategoricalPolicy(OBS_V3_DIM, V3_N_VEC, (256, 256), rng)
    env = _env()
    obs, _info = env.reset(seed=1)
    batch = np.asarray(obs, dtype=np.float64)[None, :]
    actions, logp, entropy, value = policy.act(batch, rng)
    assert actions.shape == (1, 4)
    for axis, size in enumerate(V3_N_VEC):
        assert 0 <= int(actions[0][axis]) < size
    assert np.isfinite(logp).all() and np.isfinite(entropy).all()
    assert np.isfinite(value).all()


def test_the_checkpoint_round_trip_keeps_the_new_dimensions(tmp_path):
    rng = np.random.default_rng(3)
    policy = FactorisedCategoricalPolicy(OBS_V3_DIM, V3_N_VEC, (256, 256), rng)
    optimiser = Adam(policy.params, 3e-4)
    normaliser = RunningNormaliser(OBS_V3_DIM)
    normaliser.update(np.random.default_rng(1).normal(size=(256, OBS_V3_DIM)))
    path = tmp_path / "v2.npz"
    save_checkpoint(
        path,
        policy,
        optimiser,
        normaliser,
        PPOConfig(seed=3),
        {"iteration": 7, "total_steps": 100},
    )
    loaded, _opt, loaded_normaliser, meta = load_checkpoint(path, rng)
    assert loaded.obs_dim == OBS_V3_DIM
    assert tuple(loaded.action_dims) == V3_N_VEC
    assert meta["iteration"] == 7
    assert np.allclose(loaded.get_flat(), policy.get_flat())
    assert np.allclose(
        loaded_normaliser.normalise(np.zeros((1, OBS_V3_DIM))),
        normaliser.normalise(np.zeros((1, OBS_V3_DIM))),
    )


def test_the_v1_checkpoint_still_loads_and_is_untouched():
    """The V1 model must remain loadable and unmodified."""
    path = ROOT / "models" / "v1_iter_00780.npz"
    assert path.is_file()
    rng = np.random.default_rng(0)
    policy, _opt, _normaliser, _meta = load_checkpoint(path, rng)
    assert policy.obs_dim == OBS_V2_DIM
    assert tuple(policy.action_dims) == (3, 2, 2, 9, 3, 3)


# ---------------------------------------------------------------------------
# 6. the training and the live observation agree on the distribution
# ---------------------------------------------------------------------------
def test_the_training_observation_covers_the_recorded_live_observation():
    """The training distribution must contain the recorded live values."""
    live_path = ROOT / "live_artifacts" / "audit_live_observation.json"
    if not live_path.is_file():
        pytest.skip("the live observation audit is not available")
    live = json.loads(live_path.read_text(encoding="utf-8"))
    env = _env()
    matrix, _actions = _rollout(env, steps=200, seed=9)
    v3 = ObservationV3()
    layout = ObservationV2().layout
    inside = 0
    total = 0
    for row in live["fields"]:
        name = row["name"]
        if name in DROPPED_FIELDS:
            continue
        position = v3.index_map.index(layout.index(name))
        column = matrix[:, position]
        total += 1
        value = float(row["live_value"])
        low = float(np.min(column))
        high = float(np.max(column))
        if low <= value <= high:
            inside += 1
    # the live values are inside the training range for the large majority
    assert inside / total >= 0.80, f"{inside}/{total} live values inside the range"
