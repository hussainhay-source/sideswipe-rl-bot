"""Per-control-frame numeric trace of live runs (numbers only; fake pipeline)."""

from __future__ import annotations

import live.policy_runner as pr
from test_calibration_pipeline import FakeVerified, _scfield_rig
from test_orientation import checkpoint  # noqa: F401


def _rig(tmp_path, checkpoint, monkeypatch, **kw):
    monkeypatch.setattr(pr, "ScFieldCalibration", FakeVerified)
    return _scfield_rig(tmp_path, checkpoint, **kw)


def test_every_controlled_frame_is_traced_with_world_positions_action_and_keys(tmp_path, checkpoint, monkeypatch):
    r = _rig(tmp_path, checkpoint, monkeypatch, max_frames=6)
    metrics = r.runner.run()
    tr = metrics.extra["live_trace"]
    assert tr["schema"] == "gsb.live_trace.v1" and tr["columns"] == list(pr.LIVE_TRACE_COLUMNS)
    assert len(tr["rows"]) == metrics.control_applies == 6 and not tr["truncated"]
    assert len(tr["obs_rows"]) == 6 and all(o is not None and len(o) == 52 for o in tr["obs_rows"])
    row = dict(zip(tr["columns"], tr["rows"][0]))
    assert row["car_x_cm"] == 1000.0 and row["opp_x_cm"] == -1000.0          # FakeVerified world x
    assert row["ball_x_cm"] is not None and row["new_decision"] == 1
    assert [row[k] for k in ("a_drive", "a_jump", "a_boost", "a_dodge")] == [2, 0, 1, 0]   # the rig's policy
    assert isinstance(row["keys"], str)
    ts = [x[0] for x in tr["rows"]]
    assert ts == sorted(ts)


def test_the_trace_is_bounded(tmp_path, checkpoint, monkeypatch):
    monkeypatch.setattr(pr, "LIVE_TRACE_LIMIT", 3)
    r = _rig(tmp_path, checkpoint, monkeypatch, max_frames=6)
    tr = r.runner.run().extra["live_trace"]
    assert len(tr["rows"]) == 3 and tr["truncated"]


def test_a_held_decision_is_marked_as_not_new(tmp_path, checkpoint, monkeypatch):
    r = _rig(tmp_path, checkpoint, monkeypatch, max_frames=8)
    r.runner.config.decision_hz = 1.0                                         # one decision per second
    tr = r.runner.run().extra["live_trace"]
    flags = [x[13] for x in tr["rows"]]
    assert flags[0] == 1 and sum(flags) < len(flags)
    assert tr["decision_hz"] == 1.0


def test_the_launcher_runs_hold_each_decision_at_10_hz():
    from types import SimpleNamespace

    import live.launcher as L
    from live import approved_values as av

    fake = SimpleNamespace(config=SimpleNamespace(field="scfield"), accept_field_var=None,
                           approved=av.ApprovedValues(path="x"), _log=lambda *a: None)
    assert L.GSBLauncher._live_match_config(fake, test_run=False).decision_hz == L.LIVE_DECISION_HZ == 10.0


def test_floor_probe_profiles_are_numbers_only():
    import numpy as np

    from live.floor_probe import floor_edge_row, row_profiles

    img = np.zeros((548, 974, 3), dtype=np.uint8)
    img[200:, :, 1] = 160          # green floor from row 200 down
    img[200:, :, 2] = 60
    p = row_profiles(img)
    assert set(p) == {"stride", "grass", "luma"} and all(isinstance(v, int) for v in p["grass"])
    assert floor_edge_row(p) == 200.0
    assert row_profiles(None) is None
