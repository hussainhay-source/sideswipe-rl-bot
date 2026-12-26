"""scripts/train_league.py with the C++ observation engine (fast/obs_engine.py)
and the PPO update on the GPU (fast/gpu_update.py).

Same arguments, same config, same run directory layout.  The only difference:
every ScreenEnv the trainer (or a worker) builds is switched to the C++
engine, which gives the same observations bit for bit
(fast/check_equivalence.py).  A run started here can be resumed by either
script.

    python scripts/train_league_fast.py --i-understand-this-starts-training --resume training_runs/<run>
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

# at import time, so the spawned workers (which import this file as
# __mp_main__) get the same switch
import training.rollout as _rollout  # noqa: E402
from fast.obs_engine import enable_fast_obs  # noqa: E402

if not getattr(_rollout.build_screen_env, "_gsbfast", False):
    _original = _rollout.build_screen_env

    import os as _os

    _PHYSICS = _os.environ.get("GSB_FAST_PHYSICS") == "1"   # phase 3 (inherited by the workers)
    if _PHYSICS:
        sys.path.insert(0, str(ROOT / "fast" / "gsbsim"))
        from sim_env import enable_fast_physics

    def _build_screen_env_fast(*args, **kwargs):
        env = enable_fast_obs(_original(*args, **kwargs))
        return enable_fast_physics(env) if _PHYSICS else env

    _build_screen_env_fast._gsbfast = True
    _rollout.build_screen_env = _build_screen_env_fast

if __name__ == "__main__":
    import os

    import train_league  # noqa: E402

    # phase 2: the PPO update on the GPU (main process only); GSB_NO_GPU=1 = numpy update
    if os.environ.get("GSB_NO_GPU") != "1":
        from fast.gpu_update import install

        install(train_league)
        print("gsbfast: C++ observation engine + GPU PPO update"
              + (" + C++ physics" if os.environ.get("GSB_FAST_PHYSICS") == "1" else ""), flush=True)
    else:
        print("gsbfast: C++ observation engine (numpy PPO update)", flush=True)
    raise SystemExit(train_league.main())
