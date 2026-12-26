"""Match environments for the Goal Scoring Brain.

* :mod:`envs.match_env` - the V1 match environment (unchanged).
* :mod:`envs.action_v2_env` - the Action V2 match environment with the
  corrected mechanics vehicle and the shot mechanics layer.
"""

from .action_v2_env import ActionV2Env
from .match_env import MatchEnv

__all__ = ["ActionV2Env", "MatchEnv"]
