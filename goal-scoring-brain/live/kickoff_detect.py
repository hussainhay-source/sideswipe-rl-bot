"""Automatic kickoff mark from the S.C. Field kickoff configuration.

The operator's KICKOFF click only asserts "a kickoff is happening now"; the
orientation is then CONFIRMED by the existing evidence (10 consecutive valid
frames, car on the defended half, opponent on the other, inside 3.5 s).  This
detector makes the same assertion from measurements, so the click becomes
optional.  It never confirms anything itself.

Signature of a kickoff countdown (measured: run_20261205-233946, 5 kickoffs;
envs/scfield_arena.py ``KickoffLayout``):
* the ball rests near the field centre: |x| <= ``ball_center_tol_cm``
  (measured -83..-210 cm; the ±side is NOT used - the offset direction depends
  on the orientation, which this detector must not assume);
* the player's car stands at a measured spawn distance from the ball: near
  1,045 cm or far 1,880 cm (± tolerance; measured 900-1,030 and 1,680-1,985);
* both are still (world-x range within ``still_*_cm``) for ``hold_s`` with at
  least ``min_frames`` such frames - before control the bot holds no key, so
  the player's car does not move during the countdown.
The opponent is NOT required (it is often undetected during the countdown).
All positions are horizontal world x from a frame whose S.C. Field calibration
is horizontally valid; nothing else is used.

After a mark it re-arms only when the ball has left the centre (the kickoff is
over) or no candidate was seen for ``rearm_gap_s``.  Pure: no I/O, no input.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Optional

from envs.scfield_arena import KICKOFF


@dataclass(frozen=True)
class KickoffDetectLimits:
    ball_center_tol_cm: float = 250.0
    # the spawn distances as READ by the live calibration with the current approved
    # (single, ~286 cm per diameter) scale; limits_for_calibration rescales them when
    # the corrected x scale is approved.  The simulator's KickoffLayout now holds the
    # corrected geometry (866 / 1733 cm), so it is not used here.
    spawn_distances_cm: tuple[float, ...] = (1045.0, 1880.0)
    spawn_tol_cm: float = 220.0       # measured spread 900-1,030 (near) and 1,680-1,985 (far)
    still_ball_cm: float = 40.0       # max world-x range of the ball over the hold
    still_player_cm: float = 60.0     # max world-x range of the player's car over the hold
    hold_s: float = 0.5
    min_frames: int = 8
    rearm_ball_out_cm: float = 600.0  # the ball left the centre: the kickoff is over
    rearm_gap_s: float = 3.0


def limits_for_calibration(calibration: Any) -> KickoffDetectLimits:
    """The detector's limits in the cm of ``calibration`` (an ``ScFieldCalibration``).

    The limits above were measured in the cm of the goal-landmark scale
    (half_width / half the landmark spacing).  When the per-axis scale of
    GSB-LIVE-CALIBRATION-SCALE.md is approved (``x_cm_per_diam``), every
    horizontal position is that scale / the landmark scale times the old one,
    so every cm limit is multiplied by the same factor: the detector then
    decides exactly as before.  Without it the defaults are returned unchanged.
    """
    params = getattr(calibration, "params", None)
    x_cm = getattr(params, "x_cm_per_diam", None)
    if x_cm is None:
        return KickoffDetectLimits()
    half = 0.5 * (float(params.goal_right_x_diam) - float(params.goal_left_x_diam))
    k = float(x_cm) / (float(calibration.spec.half_width_cm) / half)
    d = KickoffDetectLimits()
    return KickoffDetectLimits(
        ball_center_tol_cm=d.ball_center_tol_cm * k,
        spawn_distances_cm=tuple(s * k for s in d.spawn_distances_cm),
        spawn_tol_cm=d.spawn_tol_cm * k,
        still_ball_cm=d.still_ball_cm * k,
        still_player_cm=d.still_player_cm * k,
        hold_s=d.hold_s, min_frames=d.min_frames,
        rearm_ball_out_cm=d.rearm_ball_out_cm * k,
        rearm_gap_s=d.rearm_gap_s)


@dataclass
class _Sample:
    t: float
    ball_x: float
    player_x: float


class KickoffDetector:
    """Feed every processed frame with ``update``; it returns True once per
    detected kickoff (the moment to open the kickoff-evidence window)."""

    def __init__(self, limits: Optional[KickoffDetectLimits] = None) -> None:
        self.limits = limits or KickoffDetectLimits()
        self._window: deque[_Sample] = deque()
        self._armed = True
        self._last_candidate_t: Optional[float] = None
        self.fires: list[float] = []
        self.candidates = 0
        self.frames = 0

    def _spawn_distance_ok(self, d: float) -> bool:
        return any(abs(d - s) <= self.limits.spawn_tol_cm for s in self.limits.spawn_distances_cm)

    def update(self, t: float, *, horizontal_valid: bool, ball_x: Optional[float],
               player_x: Optional[float]) -> bool:
        lim = self.limits
        self.frames += 1
        t = float(t)
        if not self._armed:
            ball_left = horizontal_valid and ball_x is not None and abs(ball_x) > lim.rearm_ball_out_cm
            stale = self._last_candidate_t is None or t - self._last_candidate_t > lim.rearm_gap_s
            if ball_left or stale:
                self._armed = True
                self._window.clear()
        candidate = (horizontal_valid and ball_x is not None and player_x is not None
                     and abs(ball_x) <= lim.ball_center_tol_cm
                     and self._spawn_distance_ok(abs(player_x - ball_x)))
        if not candidate:
            if self._window and t - self._window[-1].t > lim.hold_s:
                self._window.clear()       # the configuration must hold without long holes
            return False
        self.candidates += 1
        self._last_candidate_t = t
        self._window.append(_Sample(t, float(ball_x), float(player_x)))
        while self._window and t - self._window[0].t > lim.hold_s:
            self._window.popleft()
        if not self._armed:
            return False
        w = self._window
        if len(w) < lim.min_frames or t - w[0].t < lim.hold_s * 0.9:
            return False
        bx = [s.ball_x for s in w]
        px = [s.player_x for s in w]
        if max(bx) - min(bx) > lim.still_ball_cm or max(px) - min(px) > lim.still_player_cm:
            return False
        self._armed = False
        self.fires.append(t)
        return True

    def summary(self) -> dict[str, Any]:
        return {"limits": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self.limits).items()},
                "frames": self.frames, "candidates": self.candidates, "fires": len(self.fires),
                "armed": self._armed}
