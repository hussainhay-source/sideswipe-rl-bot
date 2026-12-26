"""Brain contract for a future first Chaser.

No Chaser policy is implemented here.  IdleBrain emits a neutral command so the
capture/vision/tracker/state pipeline can be measured without game input.
"""

from __future__ import annotations

from typing import Protocol

from .types import ControlIntent, ScreenGameState


class Brain(Protocol):
    def decide(self, state: ScreenGameState) -> ControlIntent: ...


class IdleBrain:
    def decide(self, state: ScreenGameState) -> ControlIntent:
        return ControlIntent(steer=0.0, move_y=0.0, jump=False, boost=False, timestamp_s=state.timestamp_s)
