from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_real_keyboard_hook(monkeypatch):
    """F9 incident: tests never install a real Windows keyboard hook; key events
    are mocked through ``OperatorKeyEvents.record``."""
    from live import kickoff_input

    def start(self, timeout_s=2.0):
        self.events.listener_state = "test_double"
        return False

    monkeypatch.setattr(kickoff_input.LowLevelKeyboardListener, "start", start)
    monkeypatch.setattr(kickoff_input.LowLevelKeyboardListener, "stop", lambda self, timeout_s=1.0: None)


@pytest.fixture(autouse=True)
def _no_real_window_probe(monkeypatch):
    """Tests never look at real windows: the launcher's START preflight sees a
    BlueStacks game area of the calibrated shape (974x548)."""
    from live import preflight_env

    monkeypatch.setattr(preflight_env, "PROBE", lambda: {"found": True, "stage": "ok", "window_rect": [0, 0, 1008, 582],
                                                         "viewport": [974, 548]})
