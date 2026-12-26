"""The fast human kickoff (2026-12-13), played by a training opponent.

The user's own description of their kickoff, which their live matches show
(live_artifacts/launcher_runs, 2026-12-13 11:17-11:30):

* Boost from the very first moment, the stick toward the ball;
* just before the ball, a very fast double tap of Jump with the stick still
  toward the ball, so the second press is a dodge right away and the car barely
  leaves the ground (a low forward flip into the ball).

The ball is hit at ~0.6 s (near layout) and goes toward the other goal.  The
bot, trained against its own copies and scripted bots that never do this,
lost 6 of 16 goals right after a kickoff.

``KickoffRush`` drives one car through that sequence with the raw game input
(env.raw_control: screen stick, Jump, Boost - the same path as the live keys).
The double tap starts when the car is ``start_cm`` from the ball (x distance;
drawn per kickoff by the drill, 2.5-3.5 m), so it works for the near and the
far layout.  In the simulator: contact at 0.57 s (near), the car rises ~95 cm.
It then boosts a little longer and gives control back.
"""

from __future__ import annotations

from typing import Any, Optional

START_MIN_CM = 250.0
START_MAX_CM = 350.0
#: Jump key per physics step from the start of the double tap (30 Hz):
#: press, release, press (the dodge), hold
DOUBLE_TAP = (True, False, True, True)
AFTER_STEPS = 10      # keep boosting toward the ball after the tap
MAX_STEPS = 75        # 2.5 s: give control back in any case


class KickoffRush:
    """One kickoff rush for ``team`` (call ``control(env)`` every physics step)."""

    def __init__(self, team: str, start_cm: float = 300.0) -> None:
        self.team = team
        self.start_cm = float(start_cm)
        self.k: Optional[int] = None     # steps since the double tap started
        self.steps = 0
        self.done = False

    def control(self, env: Any) -> Optional[dict]:
        """The control for this physics step, or None once the rush is over."""
        if self.done:
            return None
        self.steps += 1
        if self.steps > MAX_STEPS:
            self.done = True
            return None
        car = env.cars[self.team]
        bx = float(env.ball_cm()[0])
        cx = float(car.to_cm()[0])
        sx = 1.0 if bx > cx else -1.0
        if self.k is None and abs(bx - cx) < self.start_cm:
            self.k = 0
        jump = False
        if self.k is not None:
            if self.k >= len(DOUBLE_TAP) + AFTER_STEPS:
                self.done = True
                return None
            jump = self.k < len(DOUBLE_TAP) and DOUBLE_TAP[self.k]
            self.k += 1
        return env.raw_control(sx, 0.0, jump, True, team=self.team, flip_exact=True)


# ----------------------------------------------------------------------
# V9n (2026-12-14): more kickoff styles for the opponent, so the agent does not
# learn one counter to one rush.  Each has the same ``control(env)`` contract.
# ----------------------------------------------------------------------
class KickoffDelayed(KickoffRush):
    """The rush, started after a short idle wait (a different timing)."""

    def __init__(self, team: str, start_cm: float = 300.0, wait_steps: int = 10) -> None:
        super().__init__(team, start_cm)
        self.wait = int(wait_steps)

    def control(self, env: Any) -> Optional[dict]:
        if self.wait > 0:
            self.wait -= 1
            return env.raw_control(0.0, 0.0, False, False, team=self.team, flip_exact=True)
        return super().control(env)


class KickoffFake:
    """The fake kickoff: stay still while the other car commits, then give the
    control back to the opponent policy (which challenges the loose ball)."""

    def __init__(self, team: str, wait_steps: int = 25) -> None:
        self.team = team
        self.wait = int(wait_steps)
        self.done = False

    def control(self, env: Any) -> Optional[dict]:
        if self.done or self.wait <= 0:
            self.done = True
            return None
        self.wait -= 1
        return env.raw_control(0.0, 0.0, False, False, team=self.team, flip_exact=True)


class KickoffJump:
    """Boost at the ball, then ONE jump (no dodge) ``start_cm`` before it, the
    stick held ``air_stick`` in the air: (0, 0) = the pancake (land on / over
    the ball), (0, 1) = the plank (the car turned up to block the ball)."""

    def __init__(self, team: str, start_cm: float = 450.0,
                 air_stick: tuple = (0.0, 0.0), hold_steps: int = 6) -> None:
        self.team = team
        self.start_cm = float(start_cm)
        self.air_stick = (float(air_stick[0]), float(air_stick[1]))
        self.hold = int(hold_steps)
        self.k: Optional[int] = None
        self.steps = 0
        self.done = False

    def control(self, env: Any) -> Optional[dict]:
        if self.done:
            return None
        self.steps += 1
        if self.steps > MAX_STEPS:
            self.done = True
            return None
        car = env.cars[self.team]
        bx = float(env.ball_cm()[0])
        cx = float(car.to_cm()[0])
        sx = 1.0 if bx > cx else -1.0
        if self.k is None:
            if abs(bx - cx) < self.start_cm:
                self.k = 0
            else:
                return env.raw_control(sx, 0.0, False, True, team=self.team, flip_exact=True)
        k = self.k
        self.k += 1
        if k >= self.hold + 20:
            self.done = True
            return None
        jump = k < self.hold            # one held press: a single jump, never a dodge
        ax, ay = self.air_stick
        stick_x = sx if (ax == 0.0 and ay == 0.0) else ax * sx
        return env.raw_control(stick_x, ay, jump, k < self.hold + 6, team=self.team,
                               flip_exact=True)


#: the styles the school_kickoff drill draws from, with their weights
KICKOFF_STYLES = {"rush": 0.4, "delayed": 0.15, "fake": 0.15, "pancake": 0.15, "plank": 0.15}


def make_kickoff(style: str, team: str, rng: Any) -> Any:
    U = lambda lo, hi: float(rng.uniform(lo, hi))  # noqa: E731
    if style == "rush":
        return KickoffRush(team, U(START_MIN_CM, START_MAX_CM))
    if style == "delayed":
        return KickoffDelayed(team, U(START_MIN_CM, START_MAX_CM), int(rng.integers(6, 16)))
    if style == "fake":
        return KickoffFake(team, int(rng.integers(18, 36)))
    if style == "pancake":
        return KickoffJump(team, U(400.0, 550.0), (0.0, 0.0))
    if style == "plank":
        return KickoffJump(team, U(300.0, 450.0), (0.0, 1.0))
    raise ValueError(f"unknown kickoff style {style!r}")
