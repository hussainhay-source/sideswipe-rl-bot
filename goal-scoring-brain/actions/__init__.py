"""Action adapters for the Goal Scoring Brain.

* :mod:`actions.v1` - the original 12-action space (unchanged).
* :mod:`actions.v2` - the 972-combination mechanics space that drives the
  jump / double jump / flip / air roll / air control / boost mechanics.
"""

from .v1 import ActionV1
from .v2 import ActionV2

__all__ = ["ActionV1", "ActionV2"]
