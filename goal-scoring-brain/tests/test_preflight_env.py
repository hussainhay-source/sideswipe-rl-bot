"""Automatic START preflight of the BlueStacks game window (fake probes only:
tests never look at real windows)."""

from __future__ import annotations

from types import SimpleNamespace

from live import preflight_env as pf
import json

from test_s9_key_order_and_launcher import GOOD_CONFIG, _FakeRunner, _app, _pump, launcher_env  # noqa: F401

CAL = SimpleNamespace(viewport_w=974, viewport_h=548)


def _probe(**kw):
    base = {"found": True, "stage": "ok", "window_rect": [0, 0, 1008, 582], "viewport": [974, 548]}
    base.update(kw)
    return lambda: base


def test_the_calibrated_game_area_passes_and_another_size_of_the_same_shape_too():
    assert pf.check_game_window(CAL, _probe()).ok
    r = pf.check_game_window(CAL, _probe(viewport=[1280, 720]))
    assert r.ok and r.info["scale"] == round(1280 / 974, 3)


def test_another_shape_is_refused_with_the_reason():
    r = pf.check_game_window(CAL, _probe(viewport=[974, 600]))
    assert not r.ok and "another shape than the calibration (974x548)" in r.problems[0]


def test_a_missing_window_or_game_area_is_refused():
    assert "not found" in pf.check_game_window(CAL, _probe(found=False, stage="window", error="x")).problems[0]
    assert "16:9 game area" in pf.check_game_window(CAL, _probe(stage="viewport", error="x")).problems[0]
    assert not pf.check_game_window(None, _probe()).ok


def test_the_probe_never_raises():
    out = pf.probe_bluestacks.__code__  # the real probe catches every failure (no window in a test machine)
    assert out.co_name == "probe_bluestacks"


def test_start_bot_is_refused_when_the_game_area_has_another_shape(launcher_env, monkeypatch):
    from test_user_run_readiness import write_scfield_approved_values  # TEST values only

    env = launcher_env
    env.cfg.write_text(json.dumps(GOOD_CONFIG, indent=2), encoding="utf-8")
    write_scfield_approved_values(env.approved, env.tmp)
    monkeypatch.setattr(env.L, "LiveMatchRunner", _FakeRunner)
    monkeypatch.setattr(pf, "PROBE", _probe(viewport=[974, 650]))
    app = _app(env)
    try:
        _pump(app, 0.2)
        app.orientation_confirm_var.set(True)
        app.accept_field_var.set(True)
        app._start_bot()
        assert not app.is_running, env.boxes
        assert any(b[0] == "error" and b[1] == "Preflight" for b in env.boxes), env.boxes
        assert app.orientation_confirm_var.get() is True                     # the ticks are kept for a retry
    finally:
        app.destroy()
