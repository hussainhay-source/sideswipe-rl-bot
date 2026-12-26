"""GSB B - a ball-based horizontal scale (DIAGNOSTIC ONLY - not wired into
the runner, the observation or the policy).

Status (docs/handoff/GSB-BALL-SCALE-B.md):
* proven: the live detector's ball box matches the labelled box (median
  ratio 1.005 at the live width); the ball's apparent size follows the
  camera zoom; the sign convention (own car right = +X) matches training.
* NOT proven: the absolute drawn diameter (258 cm from goal-box geometry,
  which mixes depths, vs the 300 cm physics diameter) and the horizontal
  origin (ref1 is 72 px from world x = 0 at kickoff and moves with parallax).
  So this module never produces positions, and its scale in cm exists only
  when a drawn diameter is passed in explicitly.

What it does: per frame, it takes the ball box that the false-ball filter
(live/ball_filter.py, fix A) ACCEPTED, and decides whether the recent ball
sizes are consistent enough to define a scale - with exactly the K / T /
spread semantics of the strict calibration (live/calibration_state.py):
  K       min_samples   good ball samples needed in the window
  T       window_s      maximum sample age (s)
  spread  max_spread    maximum MAD/median of the window's diameters
A good sample is fully inside the viewport (a clipped box is not the ball's
size) and round (a box that is not square is occluded / merged / blurred).
A viewport change forgets everything.  No values have defaults: without all
three the state can never be CONSISTENT (fail closed).
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Optional

#: the two candidate drawn diameters (cm).  Neither is proven for the live
#: view; they are listed here only so that a caller must choose one explicitly.
DRAWN_DIAMETER_CANDIDATES_CM = {
    "goal_geometry_dataset": 258.0,  # 506 labelled wide shots vs game-mesh goal faces (depth-mixed edges)
    "physics": 300.0,                # physics.json ball radius 150 cm (pak BP_Ball)
}


class BallScaleState:
    NO_BALL = "NO_BALL"
    CLIPPED = "CLIPPED"            # the box touches the viewport edge
    NOT_ROUND = "NOT_ROUND"        # occluded / merged / blurred box
    MEASURED = "MEASURED"          # good samples, not (yet) enough or limits missing
    STALE = "STALE"                # all samples older than the window
    INCONSISTENT = "INCONSISTENT"  # spread too wide
    CONSISTENT = "CONSISTENT"      # the only state with a usable relative scale


@dataclass(frozen=True)
class BallScaleLimits:
    min_samples: Optional[int] = None
    window_s: Optional[float] = None
    max_spread: Optional[float] = None
    #: shape / clipping gates (measured: labelled round balls have |w/h - 1| <= 0.15)
    max_aspect_dev: float = 0.15
    edge_margin_px: float = 3.0

    def problems(self) -> list[str]:
        out = []
        k = self.min_samples
        if k is None:
            out.append("min_samples:not_approved")
        elif isinstance(k, bool) or not isinstance(k, int) or k < 1:
            out.append("min_samples:must_be_a_positive_integer")
        for name in ("window_s", "max_spread"):
            v = getattr(self, name)
            if v is None:
                out.append(f"{name}:not_approved")
            elif isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                out.append(f"{name}:must_be_positive")
        return out


@dataclass
class BallScaleEstimator:
    limits: BallScaleLimits
    drawn_diameter_cm: Optional[float] = None  # None = relative consistency only (no cm)
    state: str = BallScaleState.NO_BALL
    reason: str = "no_frame_yet"
    diameter_px: Optional[float] = None
    spread: Optional[float] = None
    viewport: Optional[tuple[int, int]] = None
    samples: list[tuple[float, float]] = field(default_factory=list)  # (t, diameter px)
    resets: int = 0
    sample_rejections: dict = field(default_factory=dict)  # reason -> count (per frame)
    _last_t: Optional[float] = None
    _had_samples: bool = False

    @property
    def consistent(self) -> bool:
        return self.state == BallScaleState.CONSISTENT

    @property
    def scale_cm_per_px(self) -> Optional[float]:
        """Only when CONSISTENT and a drawn diameter was given explicitly."""
        if not self.consistent or self.drawn_diameter_cm is None or not self.diameter_px:
            return None
        return float(self.drawn_diameter_cm) / self.diameter_px

    def update(self, *, t: float, viewport: tuple[int, int], ball_box: Any) -> str:
        viewport = (int(viewport[0]), int(viewport[1]))
        if self.viewport is not None and viewport != self.viewport:
            self.samples.clear()
            self._had_samples = False
            self.resets += 1
        self.viewport = viewport
        t = float(t)
        self.diameter_px = None
        self.spread = None
        if not math.isfinite(t) or (self._last_t is not None and t <= self._last_t):
            return self._set(BallScaleState.INCONSISTENT, "frame_timestamp_not_increasing")
        self._last_t = t
        lim = self.limits
        if lim.window_s is not None:
            self.samples = [(st, d) for st, d in self.samples if t - st <= float(lim.window_s)]
        if ball_box is not None:
            x1, y1, x2, y2 = (float(v) for v in ball_box)
            w, h = x2 - x1, y2 - y1
            m = lim.edge_margin_px
            if not (x1 > m and y1 > m and x2 < viewport[0] - m and y2 < viewport[1] - m):
                self.sample_rejections["clipped"] = self.sample_rejections.get("clipped", 0) + 1
                return self._finish(BallScaleState.CLIPPED, "ball_box_touches_viewport_edge")
            if h <= 0 or abs(w / h - 1.0) > lim.max_aspect_dev:
                self.sample_rejections["not_round"] = self.sample_rejections.get("not_round", 0) + 1
                return self._finish(BallScaleState.NOT_ROUND, "ball_box_not_round")
            self.samples.append((t, 0.5 * (w + h)))
            self._had_samples = True
        elif not self.samples:
            if self._had_samples:
                return self._set(BallScaleState.STALE, "samples_older_than_window")
            return self._set(BallScaleState.NO_BALL, "no_accepted_ball")
        return self._finish(None, "")

    def _finish(self, early_state: Optional[str], early_reason: str) -> str:
        lim = self.limits
        if not self.samples:
            if early_state is not None:
                return self._set(early_state, early_reason)
            return self._set(BallScaleState.STALE, "samples_older_than_window")
        if lim.problems():
            return self._set(BallScaleState.MEASURED, "limits_not_approved")
        if len(self.samples) < int(lim.min_samples):
            return self._set(BallScaleState.MEASURED, f"samples_{len(self.samples)}_of_{lim.min_samples}")
        ds = [d for _t, d in self.samples]
        med = statistics.median(ds)
        spread = statistics.median(abs(d - med) for d in ds) / med
        self.spread = spread
        if spread > float(lim.max_spread):
            return self._set(BallScaleState.INCONSISTENT, f"spread_{spread:.4f}_too_wide")
        self.diameter_px = med
        return self._set(BallScaleState.CONSISTENT, "ball_diameter_window")

    def _set(self, state: str, reason: str) -> str:
        self.state, self.reason = state, reason
        return state

    def summary(self) -> dict[str, Any]:
        return {"state": self.state, "reason": self.reason, "diameter_px": self.diameter_px,
                "spread": self.spread, "samples": len(self.samples), "resets": self.resets,
                "drawn_diameter_cm": self.drawn_diameter_cm, "scale_cm_per_px": self.scale_cm_per_px,
                "diagnostic_only": True}
