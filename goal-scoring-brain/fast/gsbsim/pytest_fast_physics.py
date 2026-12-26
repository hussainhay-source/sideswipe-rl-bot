"""pytest plugin: every ScreenEnv built in the tests runs its physics in C++.

    python -m pytest -p fast.gsbsim.pytest_fast_physics tests/test_skills_school.py ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import envs.screen_env as _se  # noqa: E402
from sim_env import enable_fast_physics  # noqa: E402

_orig_init = _se.ScreenEnv.__init__


def _init(self, *a, **k):
    _orig_init(self, *a, **k)
    enable_fast_physics(self)


_se.ScreenEnv.__init__ = _init
