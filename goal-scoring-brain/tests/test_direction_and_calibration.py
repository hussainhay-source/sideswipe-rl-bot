"""GSB V2 - direction and calibration tests.

S8 reconciliation (audit I-27): the accepted orientation design (S4,
``live/orientation.py``) separates two things these tests used to mix up:

* the **simulator role** - the ``agent_team`` argument of ``ObservationBridge``
  - decides the field geometry: role "orange" defends +X and attacks -X,
  role "blue" defends -X and attacks +X (the simulator never mirrors);
* the **actual team colour** is recorded only and never reaches the bridge.

The authoritative screen convention is "always defend right": own goal on the
RIGHT (+X), attack -X, simulator role "orange", whatever the colour.  The live
runner uses the orientation-aware gate (``_orientation_safety_gate``); the
legacy gate of a runner without an orientation is blue-only (audit I-02) and
can never send real input.

Tests cover:

1. Blue and Orange with the same pixels
2. Training view matches real game view
3. Goal positions and attack direction are correct per team
4. Camera pan does not move calibrated positions
5. Loss of ref1 or ref2
6. Wrong team detection
7. Safety gate rejects invalid observations
8. No NaN/Inf and no impossible coordinate jumps
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live.bridge import (  # noqa: E402
    ActionBridge,
    HudSignals,
    ObservationBridge,
    hud_from_objects,
)
from live.orientation import (  # noqa: E402
    FieldOrientation,
    OrientationEvidenceLimits,
    OrientationMonitor,
)
from observations.v2 import ObservationV2  # noqa: E402
from observations.v3 import OBS_V3_DIM, ObservationV3  # noqa: E402

#: the authoritative screen convention (S4): always defend right
CONVENTION = "own_goal_right"
SIM_ROLE = FieldOrientation(CONVENTION).sim_role  # "orange"

REF1 = (100.0, 200.0, 160.0, 260.0)
REF2 = (258.0, 200.0, 318.0, 260.0)
LAYOUT = ObservationV2().layout
PROJECTED_LAYOUT = tuple(
    ObservationV2().layout[i] for i in ObservationV3().index_map
)


class _Obj:
    """A minimal stand-in for a YOLO detection."""

    def __init__(self, class_name: str, bbox):
        self.class_name = class_name
        self.bbox = tuple(float(v) for v in bbox)


def _frame(ball_px=(200.0, 300.0), car_px=(140.0, 380.0), opp_px=(260.0, 360.0),
           ref1=REF1, ref2=REF2, with_refs=True):
    objects = [
        _Obj("ball", (ball_px[0] - 40, ball_px[1] - 37, ball_px[0] + 40, ball_px[1] + 37)),
        _Obj("car", (car_px[0] - 35, car_px[1] - 15, car_px[0] + 35, car_px[1] + 15)),
        _Obj("car", (opp_px[0] - 35, opp_px[1] - 15, opp_px[0] + 35, opp_px[1] + 15)),
        _Obj("boost_avail", (820.0, 240.0, 860.0, 280.0)),
        _Obj("jump_avail", (620.0, 360.0, 700.0, 430.0)),
    ]
    if with_refs:
        objects.append(_Obj("ref1", ref1))
        objects.append(_Obj("ref2", ref2))
    return objects


def _build(team: str, objects=None, now_s: float = 1.0):
    objects = _frame() if objects is None else objects
    hud = hud_from_objects(objects)
    bridge = ObservationBridge(team)
    ball = next((o for o in objects if o.class_name == "ball"), None)
    cars = [o for o in objects if o.class_name == "car"]
    observation, diagnostics = bridge.build(
        ball_px=(
            (ball.bbox[0] + ball.bbox[2]) / 2.0,
            (ball.bbox[1] + ball.bbox[3]) / 2.0,
        )
        if ball
        else None,
        car_px=(
            (cars[0].bbox[0] + cars[0].bbox[2]) / 2.0,
            (cars[0].bbox[1] + cars[0].bbox[3]) / 2.0,
        )
        if cars
        else None,
        opponent_px=(
            (cars[1].bbox[0] + cars[1].bbox[2]) / 2.0,
            (cars[1].bbox[1] + cars[1].bbox[3]) / 2.0,
        )
        if len(cars) > 1
        else None,
        ball_bbox=tuple(ball.bbox) if ball else None,
        car_bbox=tuple(cars[0].bbox) if cars else None,
        hud=hud,
        now_s=now_s,
        frame_height=519,
    )
    return bridge, observation, diagnostics


def _confirmed_runner(colour: str = "blue"):
    """A runner whose S4 orientation is configured and CONFIRMED (the live
    gate path).  The evidence setting is a TEST value, not an approved one."""
    from live.policy_runner import LiveMatchRunner

    runner = LiveMatchRunner.__new__(LiveMatchRunner)
    orientation = FieldOrientation(CONVENTION, colour, True)
    monitor = OrientationMonitor(orientation, OrientationEvidenceLimits(kickoff_frames=1, kickoff_window_s=1.0))
    monitor.mark_kickoff(0.0)  # final mission: the operator's kickoff mark
    monitor.begin_frame(0.0)  # S11: evidence belongs to an open kickoff-window frame
    monitor.observe({"calibration_valid": True, "car_cm": [600.0, 0.0], "opponent_cm": [-600.0, 0.0]})
    assert monitor.confirmed
    runner.orientation = orientation
    runner._orientation_monitor = monitor
    return runner


# ---------------------------------------------------------------------------
# 1. Same pixels produce same observation regardless of team color
# ---------------------------------------------------------------------------
def test_same_pixels_same_observation():
    """The colour never reaches the bridge: both colours use the convention's
    simulator role, so the same pixels give the same observation."""
    roles = {colour: FieldOrientation(CONVENTION, colour).sim_role for colour in ("blue", "orange")}
    assert roles == {"blue": SIM_ROLE, "orange": SIM_ROLE} and SIM_ROLE == "orange"
    _, obs_blue, diag_blue = _build(roles["blue"])
    _, obs_orange, diag_orange = _build(roles["orange"])
    assert obs_blue.shape == obs_orange.shape
    differing = [
        name for name, x, y in zip(LAYOUT, obs_blue, obs_orange)
        if abs(float(x) - float(y)) > 1e-6
    ]
    assert not differing, f"fields differ between team colours: {differing}"
    assert diag_blue["agent_team"] == diag_orange["agent_team"] == SIM_ROLE


def test_a_wrong_team_detection_does_not_change_the_observation():
    """A wrong team colour must not mirror the field."""
    _, obs_blue, _ = _build(FieldOrientation(CONVENTION, "blue").sim_role)
    _, obs_orange, _ = _build(FieldOrientation(CONVENTION, "orange").sim_role)
    for name in ("goal_cos", "goal_sin", "own_goal_cos", "own_goal_sin",
                 "attack_dir", "ball_progress", "goal_dist", "own_goal_dist"):
        index = LAYOUT.index(name)
        assert abs(float(obs_blue[index]) - float(obs_orange[index])) < 1e-6, name


# ---------------------------------------------------------------------------
# 2. The training view matches the real game's view
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("team", ["blue", "orange"])
def test_the_training_view_matches_the_game(team):
    """``team`` is the simulator role.  The simulator never mirrors: role
    orange has its own goal on the RIGHT of the car - the live screen
    convention - and role blue on the LEFT, which is why the live runner
    always plays role orange."""
    import dataclasses

    from envs.screen_env import ScreenEnv

    env = ScreenEnv(arena="basic", team=team, opponent="none",
                    episode_seconds=5.0, max_goals=2)
    env.reset(seed=3)
    snapshot = env.snapshot_v2()
    own_goal_x_cm = snapshot.base.goal_centres[team][0]

    class _Snapshot:
        def __init__(self, inner, base):
            self.base = base
            self.mechanics = inner.mechanics
            self.shot = inner.shot

    frame_a = env.projector.project(_Snapshot(snapshot, snapshot.base))
    moved = dataclasses.replace(
        snapshot.base,
        ball=dataclasses.replace(snapshot.base.ball, x_cm=own_goal_x_cm),
    )
    frame_b = env.projector.project(_Snapshot(snapshot, moved))
    car_shift = frame_b.car_px[0] - frame_a.car_px[0]
    goal_px = frame_b.ball_px[0] - car_shift
    if team == SIM_ROLE:  # the live convention: own goal on the RIGHT
        assert goal_px > frame_a.car_px[0], (
            f"[{team}] own goal must be RIGHT of car, got goal x={goal_px:.0f}, "
            f"car x={frame_a.car_px[0]:.0f}"
        )
    else:  # role blue: own goal on the LEFT (no mirroring)
        assert goal_px < frame_a.car_px[0], (
            f"[{team}] own goal must be LEFT of car, got goal x={goal_px:.0f}, "
            f"car x={frame_a.car_px[0]:.0f}"
        )


# ---------------------------------------------------------------------------
# 3. The goal positions and attack direction are correct for each team
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("team", ["blue", "orange"])
def test_the_goal_positions_and_the_attack_direction_are_fixed(team):
    """``team`` is the simulator role: own goal behind / opponent goal ahead
    along the role's attack direction; role orange is the live convention."""
    _bridge, observation, diagnostics = _build(team)
    values = dict(zip(LAYOUT, observation))
    expected_dir = 1.0 if team == "blue" else -1.0
    assert values["attack_dir"] * expected_dir > 0.0, f"[{team}] attack_dir"
    assert values["own_goal_cos"] * expected_dir < 0.0, f"[{team}] own_goal_cos"
    assert values["goal_cos"] * expected_dir > 0.0, f"[{team}] goal_cos"
    assert values["attack_dir"] * values["goal_cos"] > 0.0
    if team == SIM_ROLE:  # own goal RIGHT (+X), opponent goal LEFT (-X), attack -X
        assert values["own_goal_cos"] > 0.0 and values["goal_cos"] < 0.0 and values["attack_dir"] < 0.0


def test_the_calibration_does_not_mirror_the_x_axis():
    bridge, _observation, _diagnostics = _build("orange")
    calibration = bridge.calibration
    assert calibration.scale_cm_per_px > 0.0
    right = calibration.to_cm(calibration.origin_x_px + 100.0, 300.0)[0]
    left = calibration.to_cm(calibration.origin_x_px - 100.0, 300.0)[0]
    assert right > left


# ---------------------------------------------------------------------------
# 4. Camera pan does not move calibrated positions
# ---------------------------------------------------------------------------
def test_a_camera_pan_does_not_move_calibrated_positions():
    bridge, obs_a, _diag_a = _build("orange", objects=_frame())
    _bridge, obs_b, _diag_b = _build("orange", objects=_frame(
        ball_px=(300.0, 300.0), car_px=(240.0, 380.0), opp_px=(360.0, 360.0),
        ref1=(REF1[0] + 100.0, REF1[1], REF1[2] + 100.0, REF1[3]),
        ref2=(REF2[0] + 100.0, REF2[1], REF2[2] + 100.0, REF2[3]),
    ))
    for name in ("ball_x", "car_x", "ball_dist"):
        index = LAYOUT.index(name)
        a = float(obs_a[index])
        b = float(obs_b[index])
        assert abs(a - b) < 0.02, f"{name} moved with camera: {a} -> {b}"


def test_the_origin_follows_the_marker_labelled_ref1():
    bridge, _obs, _diag = _build("orange", objects=_frame())
    origin_before = bridge.calibration.origin_x_px
    # Camera panned so far that ref2's box is to the left of ref1's box
    bridge, _obs, _diag = _build("orange", objects=_frame(
        ref1=(REF1[0] + 400.0, REF1[1], REF1[2] + 400.0, REF1[3]),
        ref2=(REF2[0] - 400.0, REF2[1], REF2[2] - 400.0, REF2[3]),
    ))
    expected = (REF1[0] + 400.0 + REF1[2] + 400.0) / 2.0
    origin = bridge.calibration.origin_x_px
    assert abs(origin - expected) < 1.0, (
        f"origin followed leftmost marker instead of ref1: "
        f"origin {origin:.1f}, ref1 centre {expected:.1f} px"
    )
    assert abs(origin - origin_before) > 100.0, (
        "test did not actually pan camera past marker"
    )


# ---------------------------------------------------------------------------
# 5. Loss of ref1 or ref2
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("missing", ["ref1", "ref2"])
def test_a_missing_marker_stops_calibration(missing):
    objects = _frame()
    objects = [o for o in objects if o.class_name != missing]
    bridge, observation, diagnostics = _build("orange", objects=objects)
    # ref1 is required for origin; ref2 is optional (ref1-only fallback).
    # This is the LEGACY offline SceneCalibration (simulator / no-input runs).
    # The live control path uses the S5 StrictSceneCalibration, where a
    # ref1-only estimate is never valid (tests/test_calibration_state.py).
    if missing == "ref1":
        assert diagnostics["ref_identity_ok"] is False
        assert diagnostics["ref_identity_error"]
        assert diagnostics["calibration_valid"] is False
    else:  # missing == "ref2", ref1 present -> ref1-only fallback keeps calibration
        assert diagnostics["ref_identity_ok"] is True
        assert not diagnostics["ref_identity_error"]
        assert diagnostics["calibration_valid"] is True
        assert diagnostics["ball_cm"] is not None, "coordinates may be produced with ref1-only calibration"


def test_an_ambiguous_marker_is_not_used():
    objects = _frame()
    objects.append(_Obj("ref1", (400.0, 200.0, 460.0, 260.0)))
    bridge, _observation, diagnostics = _build("orange", objects=objects)
    assert diagnostics["ref_identity_ok"] is False
    assert diagnostics["calibration_valid"] is False


def test_the_hud_keeps_marker_identity():
    objects = _frame()
    hud = hud_from_objects(objects)
    assert len(hud.ref1_boxes) == 1
    assert len(hud.ref2_boxes) == 1
    assert hud.ref_identity_confident is True
    assert hud.ref_boxes == hud.ref1_boxes + hud.ref2_boxes


# ---------------------------------------------------------------------------
# 6. Wrong team detection
# ---------------------------------------------------------------------------
def test_an_unknown_team_is_refused_by_the_gate():
    from live.policy_runner import LiveMatchRunner

    runner = LiveMatchRunner.__new__(LiveMatchRunner)
    ok, reason = runner._safety_gate(
        {
            "attack_dir": 1.0,
            "own_goal_cos": -0.9,
            "goal_cos": 0.9,
            "agent_team": "green",
            "opponent_team": "orange",
            "ref_identity_ok": True,
            "calibration_valid": True,
        }
    )
    assert ok is False
    assert reason == "unknown_player_team"


def test_a_mirrored_observation_is_refused_by_the_gate():
    """Own goal ahead of the car along the attack direction (-X) must fail
    the live gate; so must a bridge playing the mirrored role."""
    runner = _confirmed_runner()
    ok, reason = runner._safety_gate(
        {
            "attack_dir": -1.0,
            "own_goal_cos": -0.9,
            "goal_cos": 0.9,
            "agent_team": SIM_ROLE,
            "opponent_team": "blue",
            "ref_identity_ok": True,
            "calibration_valid": True,
        }
    )
    assert ok is False
    assert reason == "own_goal_not_behind_car"
    _bridge, _observation, mirrored_role = _build("blue")
    assert runner._safety_gate(mirrored_role) == (False, "bridge_role_does_not_match_orientation")


# ---------------------------------------------------------------------------
# 7. Refusal to send input when safety gate fails
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("colour", ["blue", "orange"])
def test_a_valid_frame_passes_the_gate(colour):
    runner = _confirmed_runner(colour)
    _bridge, _observation, diagnostics = _build(SIM_ROLE)
    ok, reason = runner._safety_gate(diagnostics)
    assert ok is True, reason


@pytest.mark.parametrize(
    "override, expected",
    [
        ({"own_goal_cos": -1.0}, "own_goal_not_behind_car"),
        ({"goal_cos": 1.0}, "opponent_goal_not_ahead"),
        ({"attack_dir": 1.0}, "attack_direction_does_not_match_orientation"),
        ({"ref_identity_ok": False}, "calibration_markers_unidentified"),
        ({"calibration_valid": False}, "calibration_invalid"),
        ({"agent_team": "orange", "opponent_team": "orange"},
         "player_and_opponent_share_a_team"),
    ],
)
def test_every_gate_failure_is_refused(override, expected):
    """The live gate (role orange, attack -X): every failure is refused
    with its own reason."""
    runner = _confirmed_runner()
    _bridge, _observation, diagnostics = _build(SIM_ROLE)
    assert runner._safety_gate(diagnostics) == (True, "")
    diagnostics.update(override)
    ok, reason = runner._safety_gate(diagnostics)
    assert ok is False
    assert reason == expected


def test_the_gate_stops_control_loop_before_any_key():
    """A real runner (the configured checkpoint, read only; no input) with
    the accepted orientation refuses unidentified markers.  The complete
    loop - no key before the gate passes - is covered with fakes in
    test_orientation.py and test_calibration_state.py."""
    from live.launcher_config import load_config
    from live.policy_runner import LiveMatchConfig, LiveMatchRunner

    orientation = FieldOrientation(CONVENTION, "blue", True)
    runner = LiveMatchRunner(
        checkpoint=Path(load_config().checkpoint_path),  # not the overwritten best_v2.npz (I-29)
        config=LiveMatchConfig(duration_s=1.0),
        live_input=False,
        orientation=orientation,
    )
    assert runner.observation_bridge.agent_team == SIM_ROLE
    runner._orientation_monitor = _confirmed_runner()._orientation_monitor
    ok, reason = runner._safety_gate(
        {
            "attack_dir": -1.0,
            "own_goal_cos": 0.9,
            "goal_cos": -0.9,
            "agent_team": "orange",
            "opponent_team": "blue",
            "ref_identity_ok": False,
            "calibration_valid": False,
        }
    )
    assert ok is False
    assert reason == "calibration_markers_unidentified"


# ---------------------------------------------------------------------------
# 8. No NaN/Inf and no impossible coordinate jumps
# ---------------------------------------------------------------------------
def test_the_observation_has_no_nan_and_no_inf():
    for team in ("blue", "orange"):
        _bridge, observation, _diagnostics = _build(team)
        assert np.all(np.isfinite(observation)), team


def test_the_coordinates_stay_inside_the_arena():
    from live.bridge import _ARENA

    half = float(_ARENA.half_width_cm)
    ceiling = float(_ARENA.ceiling_cm)
    for team in ("blue", "orange"):
        _bridge, _observation, diagnostics = _build(team)
        for key in ("ball_cm", "car_cm", "opponent_cm"):
            value = diagnostics.get(key)
            if value is None:
                continue
            assert abs(value[0]) <= half * 1.2, (team, key, value)
            assert -100.0 <= value[1] <= ceiling * 1.2, (team, key, value)


def test_the_scale_stays_in_plausible_band():
    bridge, _observation, _diagnostics = _build("orange")
    calibration = bridge.calibration
    assert (
        calibration.MIN_SCALE_CM_PER_PX
        <= calibration.scale_cm_per_px
        <= calibration.MAX_SCALE_CM_PER_PX
    )


# ---------------------------------------------------------------------------
# Action space and observation width unchanged
# ---------------------------------------------------------------------------
def test_the_observation_width_is_still_52():
    assert OBS_V3_DIM == 52
    assert len(ObservationV3().index_map) == 52


def test_the_action_space_is_still_60():
    from actions.v3 import ACTION_COUNT, N_VEC

    assert tuple(N_VEC) == (3, 2, 2, 5)
    assert ACTION_COUNT == 60
