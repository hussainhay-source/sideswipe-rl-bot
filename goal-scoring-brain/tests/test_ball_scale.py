"""B (diagnostic only): the ball-based scale model, live/ball_scale.py.

It is NOT wired into the runner, the bridge or the policy: the absolute drawn
diameter and the horizontal origin are unproven (docs/handoff/GSB-BALL-SCALE-B.md).
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))

from live.ball_scale import (  # noqa: E402
    DRAWN_DIAMETER_CANDIDATES_CM, BallScaleEstimator, BallScaleLimits, BallScaleState,
)

RECORDING = ROOT / "live_artifacts" / "launcher_runs" / "run_20261205-181845_test.json"
LIM = BallScaleLimits(min_samples=3, window_s=1.0, max_spread=0.05)  # TEST values only
VP = (974, 548)


def box(cx, cy, d, aspect=1.0):
    w, h = d * aspect, d
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def feed(est, items, dt=0.03):
    return [est.update(t=1.0 + i * dt, viewport=VP, ball_box=b) for i, b in enumerate(items)]


def test_no_limits_never_consistent():
    est = BallScaleEstimator(BallScaleLimits())
    assert set(feed(est, [box(500, 300, 72)] * 50)) == {BallScaleState.MEASURED}
    assert est.scale_cm_per_px is None


def test_consistent_after_k_samples_and_no_cm_without_an_explicit_diameter():
    est = BallScaleEstimator(LIM)
    states = feed(est, [box(500, 300, 72)] * 5)
    assert states[:2] == [BallScaleState.MEASURED] * 2 and states[2] == BallScaleState.CONSISTENT
    assert est.diameter_px == pytest.approx(72) and est.scale_cm_per_px is None


def test_the_cm_scale_needs_an_explicit_drawn_diameter_and_both_candidates_are_listed():
    assert DRAWN_DIAMETER_CANDIDATES_CM == {"goal_geometry_dataset": 258.0, "physics": 300.0}
    est = BallScaleEstimator(LIM, drawn_diameter_cm=258.0)
    feed(est, [box(500, 300, 72)] * 5)
    assert est.scale_cm_per_px == pytest.approx(258.0 / 72)


def test_clipped_and_not_round_boxes_are_never_samples():
    est = BallScaleEstimator(LIM)
    states = feed(est, [box(5, 300, 72), box(500, 300, 72, aspect=1.4)] * 5)
    assert BallScaleState.CONSISTENT not in states and not est.samples
    assert est.sample_rejections == {"clipped": 5, "not_round": 5}


def test_a_wide_spread_is_inconsistent_and_old_samples_go_stale():
    est = BallScaleEstimator(LIM)
    states = feed(est, [box(500, 300, d) for d in (60, 72, 84, 60, 84)])
    assert states[-1] == BallScaleState.INCONSISTENT
    est2 = BallScaleEstimator(LIM)
    feed(est2, [box(500, 300, 72)] * 4)
    assert est2.update(t=10.0, viewport=VP, ball_box=None) == BallScaleState.STALE


def test_a_viewport_change_forgets_and_time_must_increase():
    est = BallScaleEstimator(LIM)
    feed(est, [box(500, 300, 72)] * 4)
    assert est.update(t=5.0, viewport=(1000, 560), ball_box=box(500, 300, 72)) == BallScaleState.MEASURED
    assert est.resets == 1
    assert est.update(t=4.0, viewport=(1000, 560), ball_box=box(500, 300, 72)) == BallScaleState.INCONSISTENT


def test_nothing_on_the_policy_path_imports_the_diagnostic_model():
    for rel in ("live/policy_runner.py", "live/bridge.py", "live/calibration_state.py", "live/launcher.py",
                "live/run_live_match.py", "live/observe_only.py"):
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert "live.ball_scale" not in mods, rel


# ---------------------------------------------------------------------------
# the recording: coverage, and the measured contamination that blocks approval
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def stream():
    if not RECORDING.is_file():
        pytest.skip("the regression recording is not present")
    import ball_scale_replay as bsr

    rows = [r for r in json.loads(RECORDING.read_text(encoding="utf-8"))["metrics"]["extra"]["calibration_inputs"]["rows"]
            if r[1] is not None]
    s, _summary = bsr.accepted_stream(rows)
    return bsr, s


def test_replay_coverage_and_the_static_object_contamination(stream):
    bsr, s = stream
    assert len(s) == 7069 and sum(1 for _t, _v, b in s if b) == 2139   # usable samples after the overlay fix
    g = bsr.replay(s, BallScaleLimits(5, 1.0, 0.05))
    assert g["consistent_fraction"] == pytest.approx(0.3716, abs=1e-4)
    assert g["sample_rejections"] == {"not_round": 558, "clipped": 79}
    # before the overlay fix 968 CONSISTENT frames sat on < 60 px objects; now
    # 331 remain, almost all from the unclassified small objects (limitation)
    assert g["consistent_frames_with_diameter_below_60px"] == 331
