"""GSB-GOAL-ENTRY-STOP - the safety gate must not release control while the
player's car is legitimately inside a goal.

Live evidence (run_20261210-101130_live.json): 38 x ``gate:own_goal_not_behind_car``
and 2 x ``gate:opponent_goal_not_ahead``; the trace shows the car at
x = 2363..2379 cm, y ~ 746 cm (inside the elevated S.C. Field own goal) at
t = 54.17 s and then nothing for 6.9 s, and at x = -2374 cm (opponent goal)
at t = 111.95 s.  The goal-direction check compared the car with the goal
CENTRE (x = +-2383.8 cm), so a car deeper in the goal flipped the sign.

Fakes only: no BlueStacks, no game, no real input.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live.bridge import ObservationBridge  # noqa: E402
from live.orientation import (  # noqa: E402
    GOAL_BACK_TOLERANCE_CM,
    FieldOrientation,
    OrientationMonitor,
    car_goal_area_side,
    gate_orientation,
    goal_direction_check,
)
from live.policy_runner import LiveMatchRunner  # noqa: E402
from test_orientation import (  # noqa: E402,F401  (fixtures and helpers)
    EVIDENCE,
    LEFT,
    RIGHT,
    _no_real_backend,
    checkpoint,
    confirmed_monitor,
)

GOAL_FLOOR_Y = 764.0  # measured height of a car standing in the S.C. Field goal


def _geometry(role: str, field: str = "scfield") -> dict:
    return ObservationBridge(role, field=field)._geometry


def _diagnostics(role: str, car_xy, field: str = "scfield") -> dict:
    """Diagnostics as ObservationBridge.build reports them: the goal cosines are
    the x components of the unit vectors from the car to the goal centres
    (observations/v2.py), rounded to 4 places (live/bridge.py)."""
    g = _geometry(role, field)
    other = "blue" if role == "orange" else "orange"
    cx, cy = car_xy

    def cos_to(team):
        gx, gy = g["goal_centres"][team]
        n = math.hypot(gx - cx, gy - cy)
        return 0.0 if n < 1e-9 else round((gx - cx) / n, 4)

    return {
        "agent_team": role, "opponent_team": other,
        "attack_dir": 1.0 if role == "blue" else -1.0,
        "own_goal_cos": cos_to(role), "goal_cos": cos_to(other),
        "car_cm": [float(cx), float(cy)], "calibration_valid": True, "ref_identity_ok": True,
    }


def _own_goal_x(convention: str, depth: float) -> float:
    """x of a point ``depth`` cm behind the goal line inside the OWN goal."""
    sign = 1 if convention == RIGHT else -1
    return sign * (2129.4575 + depth)


# ---------------------------------------------------------------------------
# reproduction: the strict goal-centre check refuses a car inside the goal
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("convention", [RIGHT, LEFT])
def test_reproduction_strict_check_refuses_a_car_deep_in_its_own_goal(convention):
    m = confirmed_monitor(convention)
    o = m.orientation
    d = _diagnostics(o.sim_role, (_own_goal_x(convention, 300.0), GOAL_FLOOR_Y))
    # no geometry = the old behaviour: the live stop
    assert gate_orientation(m, d) == (False, "own_goal_not_behind_car")


@pytest.mark.parametrize("convention", [RIGHT, LEFT])
@pytest.mark.parametrize("depth", [0.0, 150.0, 233.0, 254.3, 254.36, 300.0, 400.0, 508.7,
                                   508.7 + GOAL_BACK_TOLERANCE_CM - 1.0])
def test_car_inside_its_own_goal_keeps_control(convention, depth):
    m = confirmed_monitor(convention)
    o = m.orientation
    d = _diagnostics(o.sim_role, (_own_goal_x(convention, depth), GOAL_FLOOR_Y))
    assert gate_orientation(m, d, _geometry(o.sim_role)) == (True, "")


@pytest.mark.parametrize("convention", [RIGHT, LEFT])
@pytest.mark.parametrize("depth", [0.0, 254.36, 300.0, 508.7])
def test_car_inside_the_opponent_goal_keeps_control(convention, depth):
    m = confirmed_monitor(convention)
    o = m.orientation
    x = -_own_goal_x(convention, depth)
    d = _diagnostics(o.sim_role, (x, GOAL_FLOOR_Y))
    if depth > 254.36:
        assert gate_orientation(m, d)[1] == "opponent_goal_not_ahead"  # the old live stop
    assert gate_orientation(m, d, _geometry(o.sim_role)) == (True, "")


def test_live_trace_positions_of_run_20261210_101130_pass():
    """The positions recorded around the two live stops (own goal on the right,
    simulator role orange), and positions deeper in the goal."""
    m = confirmed_monitor(RIGHT)
    g = _geometry("orange")
    for xy in [(2363.2, 746.4), (2379.1, 745.3), (2400.0, 746.0), (2550.0, 764.0),
               (-2374.1, 655.6), (-2420.0, 700.0)]:
        assert gate_orientation(m, _diagnostics("orange", xy), g) == (True, ""), xy


def test_ball_inside_a_goal_does_not_affect_the_gate():
    m = confirmed_monitor(RIGHT)
    d = _diagnostics("orange", (600.0, 0.0))
    d["ball_cm"] = [2500.0, 1100.0]
    assert gate_orientation(m, d, _geometry("orange")) == (True, "")
    d["ball_cm"] = [-2500.0, 1100.0]
    assert gate_orientation(m, d, _geometry("orange")) == (True, "")


def test_legacy_field_goal_is_handled_too():
    m = confirmed_monitor(RIGHT)
    g = _geometry("orange", "basic_legacy")
    d = _diagnostics("orange", (2600.0, 100.0), "basic_legacy")  # past the legacy centre 2566
    assert gate_orientation(m, d)[1] == "own_goal_not_behind_car"
    assert gate_orientation(m, d, g) == (True, "")


# ---------------------------------------------------------------------------
# the real safety cases still trigger
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("convention", [RIGHT, LEFT])
def test_flipped_goal_directions_on_the_pitch_are_still_refused(convention):
    m = confirmed_monitor(convention)
    o = m.orientation
    g = _geometry(o.sim_role)
    sign = o.defended_sign
    for x in (sign * 600.0, 0.0, -sign * 600.0, sign * 2100.0, -sign * 2100.0):
        d = _diagnostics(o.sim_role, (x, 200.0))
        assert gate_orientation(m, d, g) == (True, "")
        assert gate_orientation(m, dict(d, own_goal_cos=-d["own_goal_cos"]), g)[1] == "own_goal_not_behind_car"
        assert gate_orientation(m, dict(d, goal_cos=-d["goal_cos"]), g)[1] == "opponent_goal_not_ahead"


@pytest.mark.parametrize("convention", [RIGHT, LEFT])
def test_mirrored_bridge_geometry_is_never_excused(convention):
    m = confirmed_monitor(convention)
    o = m.orientation
    g = dict(_geometry(o.sim_role))
    centres = g["goal_centres"]
    g["goal_centres"] = {"blue": centres["orange"], "orange": centres["blue"]}
    d = _diagnostics(o.sim_role, (_own_goal_x(convention, 300.0), GOAL_FLOOR_Y))
    assert car_goal_area_side(d, g, o.defended_sign, o.sim_role) == 0
    assert gate_orientation(m, d, g)[1] == "own_goal_not_behind_car"


@pytest.mark.parametrize("convention", [RIGHT, LEFT])
def test_car_beyond_the_goal_back_plane_is_refused(convention):
    m = confirmed_monitor(convention)
    o = m.orientation
    d = _diagnostics(o.sim_role, (_own_goal_x(convention, 508.7 + GOAL_BACK_TOLERANCE_CM + 50.0), GOAL_FLOOR_Y))
    assert gate_orientation(m, d, _geometry(o.sim_role))[1] == "own_goal_not_behind_car"
    d = _diagnostics(o.sim_role, (-_own_goal_x(convention, 508.7 + GOAL_BACK_TOLERANCE_CM + 50.0), GOAL_FLOOR_Y))
    assert gate_orientation(m, d, _geometry(o.sim_role))[1] == "opponent_goal_not_ahead"


def test_missing_or_bad_car_position_is_not_excused():
    m = confirmed_monitor(RIGHT)
    g = _geometry("orange")
    d = _diagnostics("orange", (2450.0, GOAL_FLOOR_Y))
    for car in (None, [float("nan"), 764.0], [float("inf"), 764.0]):
        assert gate_orientation(m, dict(d, car_cm=car), g)[1] == "own_goal_not_behind_car"
    # non-finite goal cosines are never excused, even in a goal
    assert gate_orientation(m, dict(d, own_goal_cos=float("nan")), g)[1] == "own_goal_not_behind_car"


def test_in_goal_does_not_bypass_the_orientation_or_role_checks():
    m = confirmed_monitor(RIGHT)
    g = _geometry("orange")
    d = _diagnostics("orange", (2450.0, GOAL_FLOOR_Y))
    assert gate_orientation(OrientationMonitor(m.orientation, EVIDENCE), d, g)[1] == "orientation_unverified"
    assert gate_orientation(m, dict(d, agent_team="blue"), g)[1] == "bridge_role_does_not_match_orientation"
    assert gate_orientation(m, dict(d, attack_dir=1.0), g)[1] == "attack_direction_does_not_match_orientation"


def test_goal_direction_check_only_excuses_the_goal_the_car_is_in():
    # orange (attack -1): in the own goal (side +1) only the own-goal check is excused
    assert goal_direction_check(-0.5, -0.9, -1.0, 1) == ""
    assert goal_direction_check(-0.5, 0.9, -1.0, 1) == "opponent_goal_not_ahead"
    assert goal_direction_check(0.5, 0.9, -1.0, -1) == ""  # in the opponent goal: that check excused
    assert goal_direction_check(-0.5, 0.9, -1.0, -1) == "own_goal_not_behind_car"
    assert goal_direction_check(0.5, 0.9, -1.0, 0) == "opponent_goal_not_ahead"
    # blue (attack +1)
    assert goal_direction_check(0.5, 0.9, 1.0, -1) == ""
    assert goal_direction_check(-0.5, -0.9, 1.0, 1) == ""
    assert goal_direction_check(0.5, 0.9, 1.0, 0) == "own_goal_not_behind_car"


# ---------------------------------------------------------------------------
# the runner passes its bridge geometry to the gate
# ---------------------------------------------------------------------------
def test_runner_gate_keeps_control_with_the_car_in_either_goal(checkpoint):
    runner = LiveMatchRunner(checkpoint, orientation=FieldOrientation(RIGHT, "blue", True))
    runner.observation_bridge = ObservationBridge("orange", field="scfield")
    runner._orientation_monitor = confirmed_monitor(RIGHT)
    for xy in [(600.0, 0.0), (2379.1, 745.3), (2450.0, 764.0), (-2420.0, 764.0)]:
        assert runner._safety_gate(_diagnostics("orange", xy)) == (True, ""), xy
    d = _diagnostics("orange", (600.0, 0.0))
    assert runner._safety_gate(dict(d, own_goal_cos=-d["own_goal_cos"])) == (False, "own_goal_not_behind_car")
    inside = _diagnostics("orange", (2450.0, 764.0))
    assert runner._safety_gate(dict(inside, calibration_valid=False)) == (False, "calibration_invalid")


def test_legacy_runner_gate_without_orientation_handles_goals(checkpoint):
    runner = LiveMatchRunner(checkpoint)
    runner.observation_bridge = ObservationBridge("blue", field="scfield")
    assert runner.orientation is None
    for xy in [(600.0, 0.0), (-2450.0, 764.0), (2450.0, 764.0)]:
        assert runner._safety_gate(_diagnostics("blue", xy)) == (True, ""), xy
    d = _diagnostics("blue", (600.0, 0.0))
    assert runner._safety_gate(dict(d, goal_cos=-d["goal_cos"]))[0] is False
    # blue-only signs (I-02): an orange frame never passes the legacy gate
    assert runner._safety_gate(_diagnostics("orange", (2450.0, 764.0)))[0] is False
